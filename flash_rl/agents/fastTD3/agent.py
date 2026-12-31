import os
from dataclasses import dataclass, replace
from typing import Any, MutableMapping, Optional, cast

import gymnasium as gym
import torch
import torch.optim as optim
from torch.amp.grad_scaler import GradScaler

from flash_rl.agents.base_agent import BaseAgent
from flash_rl.agents.fastTD3.network import (
    FastTD3Actor,
    FastTD3DoubleCritic,
)
from flash_rl.agents.fastTD3.update import (
    update_actor,
    update_critic,
    update_target_network,
)
from flash_rl.agents.utils.network import Network
from flash_rl.agents.utils.reward_normalization import RewardNormalizer
from flash_rl.agents.utils.scheduler import warmup_cosine_decay_scheduler
from flash_rl.buffers.torch_buffer import TorchUniformBuffer
from flash_rl.types import NDArray, Tensor


@dataclass
class FastTD3Config:
    seed: int
    normalize_reward: bool
    normalized_G_max: float

    asymmetric_observation: bool
    device_type: str

    buffer_max_length: int
    buffer_min_length: int
    buffer_device_type: str
    sample_batch_size: int

    learning_rate_init: float
    learning_rate_peak: float
    learning_rate_end: float
    learning_rate_warmup_rate: float
    learning_rate_warmup_step: int
    learning_rate_decay_rate: float
    learning_rate_decay_step: int

    actor_init_scale: float
    actor_hidden_dim: int
    actor_bc_alpha: float
    actor_std_min: float
    actor_std_max: float
    actor_update_period: int
    num_envs: int

    critic_hidden_dim: int
    critic_num_atoms: int
    critic_min_v: float
    critic_max_v: float
    critic_target_update_tau: float

    policy_noise: float
    noise_clip: float
    weight_decay: float
    disable_bootstrap: bool
    use_cdq: bool
    use_layer_norm: bool
    use_weight_normalization: bool

    gamma: float
    n_step: int

    use_compile: bool
    compile_mode: str
    use_amp: bool
    amp_dtype: str

    load_optimizer: bool
    load_reward_normalizer: bool


def _init_fasttd3_networks(
    actor_observation_dim: int,
    critic_observation_dim: int,
    action_dim: int,
    cfg: FastTD3Config,
    device: torch.device,
) -> tuple[Network, Network, Network, Network]:
    # Create learning rate schedule
    warmup_cosine_decay_lr = warmup_cosine_decay_scheduler(
        init_value=cfg.learning_rate_init,
        peak_value=cfg.learning_rate_peak,
        end_value=cfg.learning_rate_end,
        warmup_steps=cfg.learning_rate_warmup_step,
        decay_steps=cfg.learning_rate_decay_step,
    )

    # Initialize actor
    actor_net = FastTD3Actor(
        n_obs=actor_observation_dim,
        n_act=action_dim,
        num_envs=cfg.num_envs,
        init_scale=cfg.actor_init_scale,
        hidden_dim=cfg.actor_hidden_dim,
        std_min=cfg.actor_std_min,
        std_max=cfg.actor_std_max,
        use_layer_norm=cfg.use_layer_norm,
        device=device,
    )

    use_fused = device.type == "cuda" and torch.cuda.is_available()
    actor_optimizer = optim.AdamW(
        actor_net.parameters(), 
        lr=cfg.learning_rate_peak, 
        weight_decay=cfg.weight_decay, 
        fused=use_fused,
    )
    actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        actor_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    actor = Network(
        network=actor_net,
        optimizer=actor_optimizer,
        scheduler=actor_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=cfg.use_weight_normalization,
    )
    # Manually compile `explore` function
    if cfg.use_compile:
        actor.network.explore = torch.compile(actor.network.explore, mode=cfg.compile_mode)  # type: ignore
        
    # Initialize critic
    critic_net = FastTD3DoubleCritic(
        n_obs=critic_observation_dim,
        n_act=action_dim,
        num_atoms=cfg.critic_num_atoms,
        v_min=cfg.critic_min_v,
        v_max=cfg.critic_max_v,
        hidden_dim=cfg.critic_hidden_dim,
        use_layer_norm=cfg.use_layer_norm,
        device=device,
    )

    critic_optimizer = optim.AdamW(
        critic_net.parameters(),
        lr=cfg.learning_rate_peak,
        weight_decay=cfg.weight_decay,
        fused=use_fused,
    )
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
        critic_optimizer,
        lr_lambda=lambda step: warmup_cosine_decay_lr(step) / cfg.learning_rate_peak,
    )
    critic = Network(
        network=critic_net,
        optimizer=critic_optimizer,
        scheduler=critic_scheduler,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=cfg.use_weight_normalization,
    )

    # Initialize target critic (same as critic but no optimizer)
    target_critic_net = FastTD3DoubleCritic(
        n_obs=critic_observation_dim,
        n_act=action_dim,
        num_atoms=cfg.critic_num_atoms,
        v_min=cfg.critic_min_v,
        v_max=cfg.critic_max_v,
        hidden_dim=cfg.critic_hidden_dim,
        use_layer_norm=cfg.use_layer_norm,
        device=device,
    )
    target_critic_net.load_state_dict(critic_net.state_dict())
    target_critic = Network(
        network=target_critic_net,
        optimizer=None,
        scheduler=None,
        compile_network=cfg.use_compile,
        compile_mode=cfg.compile_mode,
        use_weight_normalization=cfg.use_weight_normalization,
        ema_source=critic,  # wire EMA update source
        ema_tau=cfg.critic_target_update_tau,
    )

    # normalize network parameters after initialization
    if cfg.use_weight_normalization:
        actor.normalize_parameters()
        critic.normalize_parameters()
        target_critic.normalize_parameters()

    return actor, critic, target_critic


def _update_networks(
    batch: dict[str, torch.Tensor],
    actor: Network,
    critic: Network,
    target_critic: Network,
    cfg: FastTD3Config,
    do_actor_update: bool,
    device: torch.device,
    grad_scaler: Optional[GradScaler],
) -> dict[str, torch.Tensor]:
    if do_actor_update:
        # Update actor
        actor_info = update_actor(
            actor=actor,
            critic=critic,
            batch=batch,  # type: ignore
            bc_alpha=cfg.actor_bc_alpha,
            use_cdq=cfg.use_cdq,
            use_weight_normalization=cfg.use_weight_normalization,
            device=device,
            use_amp=cfg.use_amp,
            amp_dtype=cfg.amp_dtype,
            grad_scaler=grad_scaler,
        )
    else:
        actor_info = {}

    # Update critic
    critic_info = update_critic(
        actor=actor,  # updated
        critic=critic,
        target_critic=target_critic,
        batch=batch,  # type: ignore
        gamma=cfg.gamma,
        policy_noise=cfg.policy_noise,
        noise_clip=cfg.noise_clip,
        disable_bootstrap=cfg.disable_bootstrap,
        use_cdq=cfg.use_cdq,
        use_weight_normalization=cfg.use_weight_normalization,
        device=device,
        use_amp=cfg.use_amp,
        amp_dtype=cfg.amp_dtype,
        grad_scaler=grad_scaler,
    )

    target_critic_info = update_target_network(
        target_network=target_critic,
    )

    # Merge all info dicts
    update_info = {
        **actor_info,
        **critic_info,
        **target_critic_info,
    }

    return update_info


def _resolve_compile_mode(mode: str) -> str:
    """Resolve 'auto' compile mode based on the installed torch version."""
    if mode != "auto":
        return mode
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) >= (2, 9):
        return "max-autotune"
    return "reduce-overhead"


class FastTD3Agent(BaseAgent[FastTD3Config]):
    def __init__(
        self,
        observation_space: gym.spaces.Space[NDArray],
        action_space: gym.spaces.Space[NDArray],
        env_info: dict[str, Any],
        cfg: FastTD3Config,
    ):
        """
        FastTD3 agent implementation in PyTorch.
        """

        self._critic_observation_dim: int = observation_space.shape[-1]  # type: ignore
        self._action_dim: int = action_space.shape[-1]  # type: ignore
        if cfg.asymmetric_observation:
            self._actor_observation_dim = env_info["actor_observation_size"][-1]
        else:
            self._actor_observation_dim = self._critic_observation_dim

        compile_mode = _resolve_compile_mode(cfg.compile_mode)
        amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
        cfg = replace(cfg, compile_mode=compile_mode, amp_dtype=amp_dtype)

        super().__init__(
            observation_space,
            action_space,
            env_info,
            cfg,
        )
        self._cfg = cfg

        device_type = cfg.device_type
        device_type = (
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._device = torch.device(device_type)

        # Initialize networks
        (
            self._actor,
            self._critic,
            self._target_critic,
        ) = _init_fasttd3_networks(
            actor_observation_dim=self._actor_observation_dim,
            critic_observation_dim=self._critic_observation_dim,
            action_dim=self._action_dim,
            cfg=self._cfg,
            device=self._device,
        )
        self._update_step = 0

        # Grad scaler for FP16 AMP
        self._grad_scaler = GradScaler(device=self._device.type, enabled=self._cfg.use_amp and amp_dtype == torch.float16)

        # Reward normalizer
        self.reward_normalizer = None
        if self._cfg.normalize_reward:
            self.reward_normalizer = RewardNormalizer(
                gamma=self._cfg.gamma,
                G_max=self._cfg.normalized_G_max,
                load_rms=self._cfg.load_reward_normalizer,
                device=self._device,
            )

        # Replay buffer
        self._replay_buffer = TorchUniformBuffer(
            observation_space=observation_space,
            action_space=action_space,
            n_step=self._cfg.n_step,
            gamma=self._cfg.gamma,
            max_length=self._cfg.buffer_max_length,
            min_length=self._cfg.buffer_min_length,
            sample_batch_size=self._cfg.sample_batch_size,
            device_type=self._cfg.buffer_device_type,
        )
    
    def sample_actions(
        self,
        interaction_step: int,
        prev_transition: MutableMapping[str, Tensor],
        training: bool,
    ) -> Tensor:
        observations = prev_transition["next_observation"]
        if self._cfg.asymmetric_observation:
            observations = observations[:, : self._actor_observation_dim]

        observations = torch.as_tensor(observations, dtype=torch.float32).to(self._device)

        with torch.no_grad():
            if training:
                terminateds = torch.as_tensor(prev_transition["terminated"], dtype=torch.bool).to(self._device)
                truncateds = torch.as_tensor(prev_transition["truncated"], dtype=torch.bool).to(self._device)
                actions = self._actor.apply(
                    "explore",
                    obs=observations,
                    dones=terminateds | truncateds
                )
            else:
                actions = self._actor(observations)

        return actions.cpu().numpy()
    
    def process_transition(self, transition: MutableMapping[str, Tensor]) -> None:
        # add to replay buffer
        self._replay_buffer.add(transition)

        # update reward normalizer
        if self._cfg.normalize_reward:
            assert "reward" in transition and self.reward_normalizer is not None
            self.reward_normalizer.update_reward_stats(
                reward=torch.as_tensor(transition["reward"], device=self._device),
                terminated=torch.as_tensor(transition["terminated"], device=self._device),
                truncated=torch.as_tensor(transition["truncated"], device=self._device),
            )

    def can_start_training(self) -> bool:
        return self._replay_buffer.can_sample()
    
    def _construct_batch(self) -> dict[str, torch.Tensor]:
        batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample())
        return batch

    def _update(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        for k, v in batch.items():
            batch[k] = v.to(self._device, non_blocking=True)
        batch["done"] = batch["terminated"].bool() | batch["truncated"].bool()

        if self._cfg.asymmetric_observation:
            batch["actor_observation"] = batch["observation"][:, : self._actor_observation_dim]
            batch["actor_next_observation"] = batch["next_observation"][:, : self._actor_observation_dim]
        else:
            batch["actor_observation"] = batch["observation"]
            batch["actor_next_observation"] = batch["next_observation"]

        if self._cfg.normalize_reward:
            assert self.reward_normalizer is not None
            # batch["unnormalized_reward"] = batch["reward"].clone()
            batch["reward"] = self.reward_normalizer.normalize_rewards(batch["reward"])

        # Update step
        _update_info = _update_networks(
            batch=batch,
            actor=self._actor,
            critic=self._critic,
            target_critic=self._target_critic,
            cfg=self._cfg,
            do_actor_update=(self._update_step % self._cfg.actor_update_period == 0),
            device=self._device,
            grad_scaler=self._grad_scaler,
        )
        self._update_step += 1

        # Convert tensors to floats
        update_info: dict[str, float] = {}
        for key, value in _update_info.items():
            if isinstance(value, torch.Tensor):
                update_info[key] = value.item()
            elif not isinstance(value, dict):
                update_info[key] = float(value)

        return update_info

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self._actor.save(os.path.join(path, "actor.pt"))
        self._critic.save(os.path.join(path, "critic.pt"))
        self._target_critic.save(os.path.join(path, "target_critic.pt"))
        if self.reward_normalizer is not None:
            self.reward_normalizer.save(os.path.join(path, "reward_normalizer.pt"))

        agent_state: dict[str, Any] = {
            "update_step": self._update_step,
            "grad_scaler_state_dict": self._grad_scaler.state_dict(),
        }
        torch.save(agent_state, os.path.join(path, "agent_state.pt"))
        print(f"\033[32m[FastTD3]\033[0m Successfully saved checkpoint {self._update_step} at {path}.")

    def save_replay_buffer(self, path: str) -> None:
        self._replay_buffer.save(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FastTD3]\033[0m Successfully saved replay buffer at {path}.")

    def load(self, path: str) -> None:
        load_optimizer = self._cfg.load_optimizer
        self._actor.load(os.path.join(path, "actor.pt"), load_optimizer=load_optimizer)
        self._critic.load(os.path.join(path, "critic.pt"), load_optimizer=load_optimizer)
        self._target_critic.load(os.path.join(path, "target_critic.pt"), load_optimizer=False)

        # Load agent-level optimizer state
        if load_optimizer:
            agent_state_path = os.path.join(path, "agent_state.pt")
            assert os.path.exists(agent_state_path)
            agent_state = torch.load(agent_state_path, map_location=self._device)
            self._update_step = agent_state["update_step"]
            self._grad_scaler.load_state_dict(agent_state["grad_scaler_state_dict"])

        if self._cfg.load_reward_normalizer:
            assert self.reward_normalizer is not None
            self.reward_normalizer.load(os.path.join(path, "reward_normalizer.pt"))

        print(f"\033[32m[FastTD3]\033[0m Successfully loaded checkpoint from {path}.")
    
    def load_replay_buffer(self, path: str) -> None:
        self._replay_buffer.load(os.path.join(path, "replay_buffer.pt"))
        print(f"\033[32m[FastTD3]\033[0m Successfully loaded replay buffer from {path}.")

    def get_metrics(self) -> dict[str, Any]:
        return {}