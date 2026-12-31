from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch

from flash_rl.envs.callbacks.base import VectorEnvCallback
from flash_rl.envs.utils import Tensor
from flash_rl.envs.vector_env import (
    AutoResetContext,
    BaseVectorEnv,
    ResetContext,
    StepContext,
    recursive_map,
)


def _mean(x: Tensor) -> Tensor:
    if isinstance(x, np.ndarray):
        return x.astype(np.float32).mean()
    elif isinstance(x, torch.Tensor):
        return x.float().mean()
    elif isinstance(x, jax.Array):
        return x.astype("float32").mean()
    else:
        raise TypeError(f"Unsupported array type: {type(x)}")


def _recursive_copy(data: Any) -> Any:
    def _copy_leaf(leaf: Any) -> Any:
        if isinstance(leaf, np.ndarray):
            return leaf.copy()
        elif isinstance(leaf, torch.Tensor):
            return leaf.clone()
        else:
            return leaf
    
    return recursive_map(data, _copy_leaf)


class RecordMetricsCallback(VectorEnvCallback):
    def __init__(
        self,
        env_type: str,
        env_name: str,
    ):
        self.env_type = env_type
        self.env_name = env_name
        self.initialized = False
    
    def _reset_metrics(self, reset_mask: Tensor | None = None) -> None:
        if reset_mask is None:
            reset_mask = self.full_reset_mask

        if isinstance(self.elapsed_steps, np.ndarray):
            self.elapsed_steps = np.where(reset_mask, 0, self.elapsed_steps)
            self.returns = np.where(reset_mask, 0, self.returns)
            self.success_once = np.where(reset_mask, False, self.success_once)
            self.fail_once = np.where(reset_mask, False, self.fail_once)
            self.success_at_end = np.where(reset_mask, False, self.success_once)
        
        elif isinstance(self.elapsed_steps, torch.Tensor):
            self.elapsed_steps.masked_fill_(reset_mask, 0)
            self.returns.masked_fill_(reset_mask, 0)
            self.success_once.masked_fill_(reset_mask, False)
            self.fail_once.masked_fill_(reset_mask, False)
            self.success_at_end = self.success_at_end.masked_fill(reset_mask, False)

        elif isinstance(self.elapsed_steps, jax.Array):
            self.elapsed_steps = jnp.where(reset_mask, 0, self.elapsed_steps)
            self.returns = jnp.where(reset_mask, 0, self.returns)
            self.success_once = jnp.where(reset_mask, False, self.success_once)
            self.fail_once = jnp.where(reset_mask, False, self.fail_once)
            self.success_at_end = jnp.where(reset_mask, False, self.success_at_end)
    
    def before_step(
        self,
        env: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        # init metrics
        if not self.initialized:
            if isinstance(env.env_indices, np.ndarray):
                self.elapsed_steps = np.zeros(env.num_envs, dtype=np.int64)
                self.returns = np.zeros(env.num_envs, dtype=np.float32)
                self.success_once = np.zeros(env.num_envs, dtype=bool)
                self.fail_once = np.zeros(env.num_envs, dtype=bool)
                self.success_at_end = np.zeros(env.num_envs, dtype=bool)
                self.full_reset_mask = np.ones(env.num_envs, dtype=bool)
            
            elif isinstance(env.env_indices, torch.Tensor):
                self.elapsed_steps = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
                self.returns = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
                self.success_once = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                self.fail_once = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                self.success_at_end = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                self.full_reset_mask = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

            elif isinstance(env.env_indices, jax.Array):
                self.elapsed_steps = jnp.zeros(env.num_envs, dtype=jnp.int64, device=env.device)
                self.returns = jnp.zeros(env.num_envs, dtype=jnp.float32, device=env.device)
                self.success_once = jnp.zeros(env.num_envs, dtype=jnp.bool_, device=env.device)
                self.fail_once = jnp.zeros(env.num_envs, dtype=jnp.bool_, device=env.device)
                self.success_at_end = jnp.zeros(env.num_envs, dtype=jnp.bool_, device=env.device)
                self.full_reset_mask = jnp.ones(env.num_envs, dtype=jnp.bool_, device=env.device)
            
            else:
                raise TypeError(f"Unsupported array type: {type(env.env_indices)}")
            
            self.initialized = True
        
        return step_context

    def after_step(
        self,
        env: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        if step_context.infos is None:
            step_context.infos = {}
        
        self.elapsed_steps = self.elapsed_steps + 1
        self.returns = self.returns + step_context.rewards
        if "success" in step_context.infos:
            success = step_context.infos["success"]
        else:
            success = None
        if success is not None:
            self.success_once = self.success_once | success
            self.success_at_end = success
        if "fail" in step_context.infos:
            self.fail_once = self.fail_once | step_context.infos["fail"]

        step_context.infos["episode"] = {
            "return": self.returns,
            "episode_len": self.elapsed_steps,
            "reward": self.returns / self.elapsed_steps,
            "success_once": self.success_once,
            "fail_once": self.fail_once,
        }

        if success is not None:
            step_context.infos["episode"]["success_at_end"] = success
        if "fail" in step_context.infos:
            step_context.infos["episode"]["fail_at_end"] = step_context.infos["fail"]

        step_context.infos["episode"] = _recursive_copy(step_context.infos["episode"])

        return step_context

    def after_reset(
        self,
        env: BaseVectorEnv,
        reset_context: ResetContext,
    ) -> ResetContext:
        if self.initialized and isinstance(reset_context, AutoResetContext):
            reset_context.infos["episode_info"] = {
                "train/avg_return": _mean(self.returns[reset_context.dones]),
                "train/avg_success_once": _mean(self.success_once[reset_context.dones]),
                "train/avg_success_at_end": _mean(self.success_at_end[reset_context.dones]),
                "train/avg_episode_len": _mean(self.elapsed_steps[reset_context.dones]),
            }

        # reset metrics
        if self.initialized:
            reset_mask = (
                reset_context.dones
                if isinstance(reset_context, AutoResetContext)
                else None
            )
            self._reset_metrics(reset_mask)
        
        return reset_context
