from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from omegaconf import DictConfig

from flash_rl.data.rfcl import get_env_states_and_obs
from flash_rl.data.trajectory import load_trajectory_dataset

if TYPE_CHECKING:
    from gymnasium.vector import VectorEnv
    
    from flash_rl.data.factory import CurriculumDataset
    from flash_rl.types import NDArray


def create_curriculum_dataset(
    dataset_cls: type[CurriculumDataset],
    env_fn: Callable[..., VectorEnv[NDArray, NDArray, NDArray]],
    env_config: DictConfig,
    curriculum_config: DictConfig,
) -> CurriculumDataset:
    """Creates an RLPD curriculum dataset from demonstration trajectories."""
    demo_config = curriculum_config.dataset.demo
    demo_trajectories = load_trajectory_dataset(
        dataset_path=demo_config.dataset_path,
        num_trajectories=demo_config.num_demos,
        shuffle=demo_config.shuffle,
        skip_failed=demo_config.skip_failed,
        sparse_rewards=demo_config.sparse_rewards,
        rng=demo_config.seed,
    )

    if not demo_trajectories.has_observations:
        env = env_fn(**env_config)
        _, _ = env.reset(seed=demo_config.seed)  # seed once at initialization
        demo_trajectories.fill_observations(
            lambda env_states: get_env_states_and_obs(env=env, env_states=env_states)[1]
        )
        env.close()

    return dataset_cls(demo_trajectories=demo_trajectories)
