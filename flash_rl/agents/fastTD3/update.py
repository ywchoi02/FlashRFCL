from typing import Any, Optional

import torch
from torch.amp.grad_scaler import GradScaler
import torch.nn.functional as F

from flash_rl.agents.utils.network import Network
from flash_rl.buffers import Batch


def add_prefix_to_keys(d: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}/{k}": v for k, v in d.items()}


def update_actor(
    actor: Network,
    critic: Network,
    batch: Batch,
    bc_alpha: float,
    use_cdq: bool,
    use_weight_normalization: bool,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_scaler: Optional[GradScaler],
) -> dict[str, torch.Tensor]:
    """Update actor network.

    Args:
        actor: Actor network.
        critic: Critic network.
        batch: Batch of transitions.
        bc_alpha: BC regularization coefficient.
        use_cdq: Whether to use Clipped Double Q-learning.
        use_weight_normalization: Whether to use weight normalization.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        amp_dtype: The dtype for AMP (BF16 or FP16).
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        actions = actor(batch["actor_observation"]).clone()

        # Disable critic gradients to prevent CUDA graph overwriting
        critic.network.requires_grad_(False)
        qf1, qf2 = critic(batch["observation"], actions)
        qf1_value = critic.apply("get_value", F.softmax(qf1, dim=1))
        qf2_value = critic.apply("get_value", F.softmax(qf2, dim=1))
        if use_cdq:
            qf_value = torch.minimum(qf1_value, qf2_value)
        else:
            qf_value = (qf1_value + qf2_value) / 2.0
        critic.network.requires_grad_(True)

        actor_loss = -qf_value.mean()

        if bc_alpha > 0:
            # https://arxiv.org/abs/2306.02451
            q_abs = torch.abs(qf_value).mean().detach()
            bc_loss = ((actions - batch["action"]) ** 2).mean()
            actor_loss = actor_loss + bc_alpha * q_abs * bc_loss
        
        mean_action = actions.mean()
    
    # Gradient step
    assert actor.optimizer is not None
    actor.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(actor_loss).backward()
        grad_scaler.step(actor.optimizer)
        grad_scaler.update()
    else:
        actor_loss.backward()
        actor.optimizer.step()

    # LR scheduler
    if actor.scheduler is not None:
        actor.scheduler.step()

    # Weight Normalization
    # NOTE: Make sure you finish all computation before this (e.g., computing info values)
    if use_weight_normalization:
        actor.normalize_parameters()

    update_info = {
        "loss": actor_loss,
        "mean_action": mean_action,
    }
    update_info = add_prefix_to_keys(update_info, "actor")

    return update_info


def update_critic(
    actor: Network,
    critic: Network,
    target_critic: Network,
    batch: Batch,
    policy_noise: float,
    noise_clip: float,
    gamma: float,
    disable_bootstrap: bool,
    use_cdq: bool,
    use_weight_normalization: bool,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_scaler: Optional[GradScaler],
) -> dict[str, torch.Tensor]:
    """Update critic network.

    Args:
        actor: Actor network.
        critic: Critic network.
        target_critic: Target critic network.
        batch: Batch of transitions.
        policy_noise: Scale of policy noise.
        noise_clip: Noise clip parameter of the Target Policy Smoothing Regularization.
        gamma: Discount factor.
        disable_bootstrap: Whether to disable bootstrap in the critic learning.
        use_cdq: Whether to use Clipped Double Q-learning.
        use_weight_normalization: Whether to use weight normalization.
        device: Device to use.
        use_amp: Whether to use automatic mixed precision.
        amp_dtype: The dtype for AMP (BF16 or FP16).
        grad_scaler: GradScaler for FP16 AMP.
    """

    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        if disable_bootstrap:
            bootstrap = (~batch["done"]).float()
        else:
            bootstrap = (batch["truncated"].bool() | ~batch["done"]).float()

        clipped_noise = torch.randn_like(batch["action"])
        clipped_noise = clipped_noise.mul(policy_noise).clamp(-noise_clip, noise_clip)
        discount = gamma ** batch["effective_n_steps"]
        
        with torch.no_grad():
            next_state_actions = (actor(batch["actor_next_observation"]) + clipped_noise).clamp(-1.0, 1.0)
            qf1_next_target_projected, qf2_next_target_projected = (
                target_critic.apply(
                    "projection",
                    batch["next_observation"],
                    next_state_actions,
                    batch["reward"],
                    bootstrap,
                    discount,
                )
            )
            qf1_next_target_value = target_critic.apply("get_value", qf1_next_target_projected)
            qf2_next_target_value = target_critic.apply("get_value", qf2_next_target_projected)
            if use_cdq:
                qf_next_target_dist = torch.where(
                    qf1_next_target_value.unsqueeze(1)
                    < qf2_next_target_value.unsqueeze(1),
                    qf1_next_target_projected,
                    qf2_next_target_projected,
                )
                qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
            else:
                qf1_next_target_dist, qf2_next_target_dist = (
                    qf1_next_target_projected,
                    qf2_next_target_projected,
                )
        
        qf1, qf2 = critic(batch["observation"], batch["action"])
        qf1_loss = -torch.sum(
            qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1
        ).mean()
        qf2_loss = -torch.sum(
            qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1
        ).mean()
        qf_loss = qf1_loss + qf2_loss
    
    # Gradient step
    assert critic.optimizer is not None
    critic.optimizer.zero_grad(set_to_none=True)
    if use_amp:
        assert grad_scaler is not None
        grad_scaler.scale(qf_loss).backward()  # type: ignore
        grad_scaler.step(critic.optimizer)
        grad_scaler.update()
    else:
        qf_loss.backward()  # type: ignore
        critic.optimizer.step()

    # LR scheduler
    if critic.scheduler is not None:
        critic.scheduler.step()

    # Weight Normalization
    if use_weight_normalization:
        critic.normalize_parameters()

    update_info = {
        "loss": qf_loss,
        "qf_max": qf1_next_target_value.max().detach(),
        "qf_min": qf1_next_target_value.min().detach(),
    }
    update_info = add_prefix_to_keys(update_info, "critic")

    return update_info


@torch.no_grad()
def update_target_network(
    target_network: Network,
) -> dict[str, torch.Tensor]:
    # Use prepared/compiled EMA function for update
    target_network.ema_update_parameters()
    info: dict[str, torch.Tensor] = {}
    return info