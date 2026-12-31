from __future__ import annotations

from typing import TYPE_CHECKING

from flash_rl.envs.callbacks.base import VectorEnvCallback
from flash_rl.envs.utils import to_torch

if TYPE_CHECKING:
    from flash_rl.envs.vector_env import BaseVectorEnv, StepContext

from flash_rl.envs.utils import tree_index, torch_to_jax
import jax.numpy as jnp


class CurriculumCallback(VectorEnvCallback):
    def after_step(
        self,
        env: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        curriculum = env.curriculum_context.curriculum
        dataset = env.curriculum_context.dataset

        (
            step_context.observations,
            step_context.rewards,
            step_context.terminations,
            step_context.truncations,
            step_context.infos,
        ) = curriculum.update_on_step(
            step_context.observations,
            step_context.rewards,
            step_context.terminations,
            step_context.truncations,
            step_context.infos,
        )

        step_context.dones = step_context.terminations | step_context.truncations

        if step_context.dones.any():
            reset_env_indices = to_torch(env.env_indices[step_context.dones])
            reset_data_indices = curriculum.sample(reset_env_indices)
            step_context.reset_env_states, step_context.reset_observations = dataset.sample(
                indices=reset_data_indices,
                replace_mask=step_context.dones,
            )

        return step_context
