# Adapted from ManiSkill (Apache-2.0, see licenses/ManiSkill-LICENSE), with modifications:
# https://github.com/haosulab/ManiSkill/blob/main/mani_skill/vector/wrappers/gymnasium.py

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector.utils import batch_space
from mani_skill.utils import common

from flash_rl.envs.utils import tree_index
from flash_rl.envs.vector_env import (
    AutoResetContext,
    BaseVectorEnv,
    ResetContext,
    StepContext,
    recursive_map,
)

if TYPE_CHECKING:
    from gymnasium.vector import VectorEnv
    from mani_skill.envs.sapien_env import BaseEnv

    from flash_rl.envs.callbacks import VectorEnvCallback
    from flash_rl.types import Tensor


def _recursive_copy(data: Any) -> Any:
    def _copy_leaf(leaf: Any) -> Any:
        if isinstance(leaf, np.ndarray):
            return leaf.copy()
        elif isinstance(leaf, torch.Tensor):
            return leaf.clone()
        else:
            return leaf
    
    return recursive_map(data, _copy_leaf)


class ManiSkillVectorEnv(BaseVectorEnv):
    def __init__(
        self,
        *,
        env: BaseEnv | str,
        num_envs: int | None = None,
        output_type: Literal["numpy", "jax", "torch"] | None = None,
        ignore_terminations: bool = False,
        callbacks: list[VectorEnvCallback] | None = None,
        curriculum_context: CurriculumContext | None = None,
        **kwargs: Any,
    ):
        if isinstance(env, str):
            assert num_envs, "num_envs must be provided."
            env = gym.make(env, num_envs=num_envs, **kwargs)
        else:
            env = env
        
        super().__init__(
            env=env,
            output_type=output_type,
            callbacks=callbacks,
            curriculum_context=curriculum_context,
        )

        self.ignore_terminations = ignore_terminations
        self.spec = self.env.spec

        self.single_action_space = self.env.get_wrapper_attr("single_action_space")
        self.single_observation_space = self.env.get_wrapper_attr("single_observation_space")
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.observation_space = self.env.get_wrapper_attr("observation_space")

        self.metadata = self.env.metadata
        # Hardcoded SAME STEP reset mode for now. Trying to support others with backwards
        # compatibility with gym < 1.0 might be too much of a hassle.
        if hasattr(gym.vector, "AutoresetMode"):
            self.metadata.update(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    @property
    def num_envs(self) -> int:
        return self.base_env.num_envs
    
    @property
    def device(self) -> torch.device:
        return self.base_env.device  # type: ignore
    
    @cached_property
    def env_indices(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device)

    @property
    def base_env(self) -> BaseEnv:
        return self.env.unwrapped

    @property
    def unwrapped(self) -> VectorEnv[Tensor, Tensor, Tensor]:
        return self.base_env  # type: ignore

    @property
    def env_info(self) -> dict[str, Any]:
        return {
            "env_id": self.base_env.spec.id,
            "env_kwargs": self.base_env.spec.kwargs,
            "control_mode": self.base_env.control_mode,
            "sim_backend": self.base_env.backend.sim_backend,
        }

    def _step(self, step_context: StepContext) -> StepContext:
        observations, rewards, _terminations, _truncations, infos = self.env.step(step_context.actions)
    
        def ensure_tensor(x: bool | torch.Tensor) -> torch.Tensor:
            assert isinstance(x, (bool, torch.Tensor))
            if isinstance(x, bool):
                return torch.tensor([x], device=self.device, dtype=torch.bool)
            return x
        
        terminations = ensure_tensor(_terminations)
        truncations = ensure_tensor(_truncations)
        if self.ignore_terminations:
            terminations.fill_(False)

        step_context.observations = observations
        step_context.rewards = rewards
        step_context.terminations = terminations
        step_context.truncations = truncations
        step_context.infos = infos

        return step_context

    def _reset(self, reset_context: ResetContext) -> ResetContext:
        observations, infos = self.env.reset(
            seed=reset_context.seed,
            options=reset_context.options,
        )  # type: ignore

        reset_context.observations = observations
        reset_context.infos = infos

        return reset_context

    def _autoreset(self, reset_context: AutoResetContext) -> AutoResetContext:
        # Gymnasium calls it final observation but it really is just o_{t+1}
        # or the true next observation.
        final_observations = None
        final_infos = {}
        if reset_context.observations is not None:
            final_observations = _recursive_copy(reset_context.observations)
        if reset_context.infos is not None:
            final_infos = _recursive_copy(reset_context.infos)

        # Reset to the provided environment states.
        if reset_context.reset_env_states is not None:
            reset_context.options["reset_to_env_states"] = {
                "env_states": reset_context.reset_env_states,
                "obs": reset_context.reset_observations,
            }
        
        reset_context = self._reset(reset_context)

        # NOTE (stao): Adding masks like below is a bit redundant and not necessary,
        #              but this is to follow the standard Gymnasium API.
        # NOTE (stao): Unlike Gymnasium, the code here does not add masks for every
        #              key in the info object.
        reset_context.infos["final_obs"] = final_observations
        reset_context.infos["final_info"] = final_infos
        reset_context.infos["_final_info"] = reset_context.dones
        reset_context.infos["_final_obs"] = reset_context.dones
        reset_context.infos["_elapsed_steps"] = reset_context.dones

        return reset_context
    
    def get_env_states(self, env_mask: torch.Tensor | None = None) -> dict[str, Any]:
        env_states = self.base_env.get_state_dict()
        if env_mask is not None:
            env_states = tree_index(env_states, env_mask)
        if self.converter is not None:
            env_states = self.converter(env_states)
        return env_states
    
    def get_env_observations(self, env_mask: torch.Tensor | None = None) -> Tensor:
        observations = self.base_env.get_obs()
        if env_mask is not None:
            observations = observations[env_mask]
        if self.converter is not None:
            observations = self.converter(observations)
        return observations
    
    def render(self) -> tuple[Tensor, ...] | None:  # type: ignore
        image = self.base_env.render()
        if self.converter is not None:
            image = self.converter(image)
        return image  # type: ignore

    def close(self, **kwargs: Any) -> None:
        for callback in self.callbacks:
            callback.close()
        self.env.close(**kwargs)  # type: ignore

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        function = getattr(self.env, name)
        return function(*args, **kwargs)


def make_maniskill_env(
    env_name: str,
    num_envs: int,
    width: int = 224,
    height: int = 224,
    env_kwargs: dict = {},
    output_type: Literal["numpy", "jax", "torch"] | None = None,
    callbacks: list[VectorEnvCallback] | None = None,
    curriculum_context: CurriculumContext | None = None,
) -> gym.Env[Array, Array]:
    env = gym.make(
        env_name,
        num_envs=num_envs,
        render_mode="rgb_array",
        human_render_camera_configs={
            "width": width,
            "height": height,
        },
        **env_kwargs,
    )
    env = ManiSkillVectorEnv(
        env=env,
        output_type=output_type,
        ignore_terminations=True,
        callbacks=callbacks,
        curriculum_context=curriculum_context,
    )  # type: ignore
    return env
