from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from omegaconf import DictConfig

from flash_rl.data.trajectory import load_trajectory_dataset
from flash_rl.envs.utils import (
    tree_cat,
    tree_cdist,
    tree_flatten_dims,
    tree_index,
    tree_reshape,
    tree_shape,
    tree_to_numpy,
)

if TYPE_CHECKING:
    from gymnasium.vector import VectorEnv

    from flash_rl.data.factory import CurriculumDataset
    from flash_rl.data.trajectory import TrajectoryDataset
    from flash_rl.types import NDArray


def create_curriculum_dataset(
    dataset_cls: type[CurriculumDataset],
    env_fn: Callable[..., VectorEnv[NDArray, NDArray, NDArray]],
    env_config: DictConfig,
    curriculum_config: DictConfig,
) -> CurriculumDataset:
    """Creates an RFCL curriculum dataset from demonstration trajectories."""
    # Load TrajectoryDataset.
    demo_config = curriculum_config.dataset.demo
    demo_trajectories = load_trajectory_dataset(
        dataset_path=demo_config.dataset_path,
        num_trajectories=demo_config.num_demos,
        shuffle=demo_config.shuffle,
        skip_failed=demo_config.skip_failed,
        sparse_rewards=demo_config.sparse_rewards,
        rng=demo_config.seed,
    )
    num_demos = demo_trajectories.num_trajectories
    max_num_states = demo_trajectories.max_num_states

    # Create the environment for data collection.
    env = env_fn(**env_config)
    _, _ = env.reset(seed=demo_config.seed)  # seed once at initialization
    
    if not demo_trajectories.has_observations:
        demo_trajectories.fill_observations(
            lambda env_states: get_env_states_and_obs(env=env, env_states=env_states)[1]
        )
    
    all_env_states, all_observations = [], []

    # Reverse Curriculum.
    reverse_env_states, reverse_observations = None, None
    if not curriculum_config.rfcl.forward_only:
        reverse_env_states, reverse_observations = _create_reverse_curriculum_dataset(
            trajectory_dataset=demo_trajectories,
        )

        # Unflatten reverse_env_states to state_dict.
        reverse_env_states, _ = get_env_states_and_obs(
            env=env,
            env_states=tree_flatten_dims(reverse_env_states, end_dim=1),
            replace_env_states=True,
        )
        reverse_env_states = tree_reshape(reverse_env_states, (num_demos, max_num_states, -1))
        reverse_env_states = tree_to_numpy(reverse_env_states)

        all_env_states.append(tree_flatten_dims(reverse_env_states, end_dim=1))
        all_observations.append(tree_flatten_dims(reverse_observations, end_dim=1))

    # Forward Curriculum.
    num_initial_states, bin_sample_counts = 0, None
    if not curriculum_config.rfcl.reverse_only:    
        forward_env_states, forward_observations, bin_sample_counts = _create_forward_curriculum_dataset(
            config=curriculum_config.dataset.initial_states,
            env=env,
            reverse_env_states=reverse_env_states,
            reverse_observations=reverse_observations,
        )
        num_initial_states = tree_shape(forward_env_states, first_only=True)[0]
        all_env_states.append(forward_env_states)
        all_observations.append(forward_observations)

    def _tree_to_device_fn(tree: Any | None) -> Any:
        return (
            dataset_cls.tree_to_device_fn(tree, device=env.device)
            if tree is not None
            else None
        )

    # Concatenate reverse and forward curriculum datasets.
    curriculum_dataset = dataset_cls(
        num_envs=env_config.num_envs,
        env_states=_tree_to_device_fn(tree_cat(all_env_states)),
        observations=_tree_to_device_fn(tree_cat(all_observations)),
        demo_trajectories=demo_trajectories,
    )
    curriculum_dataset.num_initial_states = num_initial_states
    curriculum_dataset.bin_sample_counts = _tree_to_device_fn(bin_sample_counts)

    env.close()

    return curriculum_dataset


def get_env_states_and_obs(
    env: VectorEnv[Tensor, Tensor, Tensor],
    env_states: Any | None = None,
    num_resets: int | None = None,
    replace_env_states: bool = False,
):
    """Get environment states and corresponding observations.

    If ``env_states`` is provided, reset the environment to those states and
    return the resulting observations. Otherwise, reset the environment normally
    and return the resulting states and observations. In the latter case,
    ``num_resets`` specifies the number of states to collect and defaults to
    ``env.num_envs``.
    """
    num_cached = 0
    env_state_chunks = []
    observation_chunks = []
    if env_states is None:
        total = env.num_envs if num_resets is None else num_resets
    else:
        total = tree_shape(env_states, first_only=True)[0]

    while num_cached < total:
        chunk_size = min(total - num_cached, env.num_envs)

        if env_states is None:
            observation_chunk, _ = env.reset()
            env_state_chunk = env.get_env_states()
        else:
            env_state_chunk = tree_index(env_states, slice(num_cached, num_cached + chunk_size))
            observation_chunk, _ = env.reset_to_env_states(
                env_mask=env.env_indices[:chunk_size],
                env_states=env_state_chunk,
            )
            if replace_env_states:
                env_state_chunk = env.get_env_states()
        
        if chunk_size < env.num_envs:
            observation_chunk = tree_index(observation_chunk, slice(chunk_size))
            if env_states is None or replace_env_states:
                env_state_chunk = tree_index(env_state_chunk, slice(chunk_size))

        observation_chunks.append(observation_chunk)
        if env_states is None or replace_env_states:
            env_state_chunks.append(env_state_chunk)
        num_cached += chunk_size

    observations = tree_cat(observation_chunks)
    if env_states is None or replace_env_states:
        env_states = tree_cat(env_state_chunks)
    
    return env_states, observations


def _create_reverse_curriculum_dataset(
    trajectory_dataset: TrajectoryDataset,
) -> tuple[Any, npt.NDArray[np.float32]]:
    """Create a reverse curriculum dataset from the trajectory dataset.

    Returns demonstration environment states and corresponding observations, reconstructing
    observations from environment states when they are not stored in the dataset.
    """
    num_demos = trajectory_dataset.num_trajectories
    trajectory_lengths = np.array(trajectory_dataset.trajectory_lengths)
    stacked_dataset = trajectory_dataset.stack()

    # env_states
    reverse_env_states = stacked_dataset["env_states"]

    # observations
    obs_feature_dim = stacked_dataset["observations"].shape[-1]
    obs_dtype = stacked_dataset["observations"].dtype
    reverse_observations = np.concatenate(
        [
            stacked_dataset["observations"],
            np.zeros((num_demos, 1, obs_feature_dim), dtype=obs_dtype),
        ],
        axis=1,
    )
    reverse_observations[np.arange(num_demos), trajectory_lengths] = trajectory_dataset.final_observations
    
    return reverse_env_states, reverse_observations


def _create_forward_curriculum_dataset(
    config: DictConfig,
    env: VectorEnv[Tensor, Tensor, Tensor],
    reverse_env_states: Any | None = None,
    reverse_observations: npt.NDArray[np.float32] | None = None,
) -> tuple[Any, npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Create a forward curriculum dataset by sampling from the true initial state distribution.

    Optionally enables demo-stratified sampling using the reverse curriculum dataset.
    """
    def _demo_stratified_sampling(
        config: DictConfig,
        env: VectorEnv[Tensor, Tensor, Tensor],
        reverse_env_states: Any,
        num_samples: int,
    ) -> tuple[Any, npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        # Prepare demo initial states and uniformly sample candidate initial states.
        demo_initial_states = tree_index(reverse_env_states, (slice(None), 0))
        cand_initial_states, cand_initial_observations = get_env_states_and_obs(
            env=env,
            num_resets=config.num_candidates,
        )

        def _compute_distance_statistics(
            demo_initial_states: Any,
            cand_initial_states: Any,
        ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
            """Compute normalized distance statistics and quantile thresholds."""
            dists = tree_cdist(
                demo_initial_states,
                cand_initial_states,
                normalization="rms",
            )  # shape: (num_demos, num_candidates)
            mean = np.mean(dists, axis=-1, keepdims=True)
            std = np.std(dists, axis=-1, keepdims=True)
            z = (dists - mean) / std
            quantile_levels = 0.001 * (2 ** np.arange(config.num_quantile_levels))  # [0.001, 0.002, ..., 0.512]
            quantiles = np.quantile(z, quantile_levels, axis=-1).T  # shape: (num_demos, num_quantile_levels)
            return z, quantiles
        
        def _compute_target_counts() -> npt.NDArray[np.int64]:
            """Compute the target number of samples per quantile."""
            p = config.sample_decay_factor
            target_count_weights = (1 - p) * p ** np.arange(config.num_quantile_levels)
            target_count_weights /= target_count_weights.sum()
            target_counts = np.round(target_count_weights * num_samples).astype(np.int64)
            target_counts[-1] += (num_samples - target_counts.sum())
            return target_counts
        
        z, quantiles = _compute_distance_statistics(demo_initial_states, cand_initial_states)
        bucket_indices = np.stack(
            [np.digitize(z_demo, quantile) for z_demo, quantile in zip(z, quantiles)]
        )  # shape: (num_demos, num_candidates)
        target_counts = _compute_target_counts()

        def _sample_candidates() -> npt.NDArray[np.int64]:
            """Sample candidates from each quantile according to target_counts.

            Note:
                Returned indices may contain duplicates, though this is unlikely when
                num_candidates is large.
            """
            quantile_level_mask = (
                bucket_indices[..., None]
                == np.arange(config.num_quantile_levels)[None, None, :]
            )  # shape: (num_demos, num_candidates, num_quantile_levels)
            quantile_level_mask = np.any(quantile_level_mask, axis=0)

            u = np.random.rand(*quantile_level_mask.shape)
            scores = np.where(quantile_level_mask, u, -np.inf)
            max_k = target_counts.max()
            topk_indices = np.argpartition(-scores, max_k - 1, axis=0)[:max_k]  # shape: (max_k, num_quantile_levels)
            keep_mask = np.arange(max_k)[:, None] < target_counts[None, :]
            return topk_indices[keep_mask]

        indices = _sample_candidates()
        return (
            tree_index(cand_initial_states, indices),
            tree_index(cand_initial_observations, indices),
            target_counts,
        )
    
    num_uniform_samples = config.num_samples
    all_env_states, all_observations = [], []
    forward_only = (
        reverse_env_states is None
        or reverse_observations is None
    )
    bin_sample_counts = None

    if not forward_only:
        # demo initial states
        demo_initial_states = tree_index(reverse_env_states, (slice(None), 0))
        demo_initial_observations = tree_index(reverse_observations, (slice(None), 0))
        all_env_states.append(demo_initial_states)
        all_observations.append(demo_initial_observations)
        num_demos = tree_shape(demo_initial_states, first_only=True)[0]
        num_uniform_samples -= num_demos

        # dss sampling of initial states
        if config.use_dss:
            num_dss_samples = config.num_dss_samples or config.num_samples // 2
            num_dss_samples = max(num_dss_samples, config.num_samples // 2)
            num_dss_samples -= num_demos
            dss_initial_states, dss_initial_observations, bin_sample_counts = _demo_stratified_sampling(
                config=config,
                env=env,
                reverse_env_states=reverse_env_states,
                num_samples=num_dss_samples,
            )
            all_env_states.append(dss_initial_states)
            all_observations.append(dss_initial_observations)
            num_uniform_samples -= num_dss_samples
    
    # uniform sampling of initial states
    uniform_initial_states, uniform_initial_observations = get_env_states_and_obs(
        env=env,
        num_resets=num_uniform_samples,
    )
    all_env_states.append(uniform_initial_states)
    all_observations.append(uniform_initial_observations)

    forward_env_states = tree_cat(all_env_states)
    forward_observations = tree_cat(all_observations)
    if bin_sample_counts is not None:
        bin_sample_counts = np.concatenate(
            [bin_sample_counts, np.array((num_uniform_samples,), dtype=np.int64)]
        )
        bin_sample_counts[0] += num_demos

    return forward_env_states, forward_observations, bin_sample_counts
