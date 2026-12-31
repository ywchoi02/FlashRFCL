from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import torch
from omegaconf import DictConfig

from flash_rl.envs.utils import (
    torch_to_jax,
    tree_index,
    tree_shape,
    tree_to_jax,
    tree_to_torch,
)

if TYPE_CHECKING:
    from mujoco.mjx import Data

    from flash_rl.data.trajectory import TrajectoryDataset


@dataclass
class CurriculumDataset:
    num_envs: int | None = None
    env_states: Any | None = None
    observations: Tensor | None = None
    demo_trajectories: TrajectoryDataset | None = None

    num_states: int = field(init=False)
    num_demos: int = field(init=False)
    num_demo_states: int = field(init=False)

    def __post_init__(self):
        if self.env_states is None and self.demo_trajectories is None:
            raise ValueError("At least one of env_states or demo_trajectories must be provided.")
        
        if self.env_states is None:
            self.num_states = self.demo_trajectories.num_states
        else:
            self.num_states = tree_shape(self.env_states, first_only=True)[0]
        
        if self.demo_trajectories is None:
            self.num_demos = 0
            self.num_demo_states = 0
        else:
            self.num_demos = self.demo_trajectories.num_trajectories
            self.num_demo_states = self.num_demos * self.demo_trajectories.max_num_states  # padded
    
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"num_states={self.num_states}, "
            f"num_demo_states={self.num_demo_states}, "
            f"num_remaining_states={self.num_states - self.num_demo_states})"
        )
    
    def to_device(self, converter: Callable, device: Any) -> None:
        """Recursively move tensor/array attributes to the specified device."""
        for attr, value in vars(self).items():
            setattr(self, attr, converter(value, device=device))


@dataclass
class ManiSkillCurriculumDataset(CurriculumDataset):
    tree_to_device_fn: ClassVar[Callable] = tree_to_torch

    def sample(self, indices: torch.Tensor, replace_mask: torch.Tensor) -> tuple[dict[str, Any], torch.Tensor]:
        return (
            tree_index(self.env_states, indices),
            self.observations[indices],
        )
    
    def to_device(self, device: torch.device) -> None:
        super().to_device(self.tree_to_device_fn, device)


@dataclass
class MuJoCoPlaygroundCurriculumDataset(CurriculumDataset):
    tree_to_device_fn: ClassVar[Callable] = tree_to_jax
    
    @cached_property
    def data_buffer(self):
        assert tree_shape(self.env_states, first_only=True)[0] >= self.num_envs
        return (
            tree_index(self.env_states, slice(self.num_envs)),
            tree_index(self.observations, slice(self.num_envs)),
        )
    
    @cached_property
    def indices_buffer(self):
        return jnp.zeros(self.num_envs, dtype=jnp.int64, device=jax.tree.leaves(self.env_states)[0].device)
    
    @staticmethod
    @jax.jit
    def _sample(
        out_env_states,
        out_observations,
        done,
        indices,
        env_states,
        observations,
    ):
        def _where_done(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
            return jnp.where(
                jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1)),
                x,
                y,
            )

        out_env_states = jax.tree.map(_where_done, tree_index(env_states, indices), out_env_states)
        out_observations = jax.tree.map(_where_done, tree_index(observations, indices), out_observations)
        
        return out_env_states, out_observations

    def sample(self, indices: torch.Tensor, replace_mask: jax.Array) -> tuple[Data, jax.Array]:
        out_env_states, out_observations = self.data_buffer
        indices = self.indices_buffer.at[replace_mask].set(torch_to_jax(indices))
        out_env_states, out_observations = self._sample(
            out_env_states=out_env_states,  # shape: (num_envs, ...)
            out_observations=out_observations,  # shape: (num_envs, ...)
            done=replace_mask,  # shape: (num_envs, ...)
            indices=indices,  # shape: (num_envs, ...)
            env_states=self.env_states,  # shape: (num_states, ...)
            observations=self.observations,  # shape: (num_states, ...)
        )
        return out_env_states, out_observations
    
    def to_device(self, device: jax.Device) -> None:
        super().to_device(self.tree_to_device_fn, device)


def create_curriculum_dataset(
    env_type: str,
    env_fn: Callable[..., VectorEnv[NDArray, NDArray, NDArray]],
    env_config: DictConfig,
    curriculum_config: DictConfig,
) -> CurriculumDataset:
    """Creates a curriculum dataset for the configured simulator and curriculum."""
    if env_type == "maniskill":
        dataset_cls = ManiSkillCurriculumDataset
    elif env_type == "mujoco_playground":
        dataset_cls = MuJoCoPlaygroundCurriculumDataset
    else:
        raise ValueError(f"Unsupported simulator: {env_type!r}.")
    
    if curriculum_config.type == "rlpd":
        from flash_rl.data import rlpd

        return rlpd.create_curriculum_dataset(
            dataset_cls=dataset_cls,
            env_fn=env_fn,
            env_config=env_config,
            curriculum_config=curriculum_config,
        )
    elif curriculum_config.type == "rfcl":
        from flash_rl.data import rfcl

        return rfcl.create_curriculum_dataset(
            dataset_cls=dataset_cls,
            env_fn=env_fn,
            env_config=env_config,
            curriculum_config=curriculum_config,
        )
    else:
        raise ValueError(f"Unsupported curriculum: {curriculum_config.type!r}.")
