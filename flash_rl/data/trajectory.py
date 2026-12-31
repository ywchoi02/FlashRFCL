import json
import os
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import h5py
import jax
import numpy as np
import numpy.typing as npt

from flash_rl.envs.utils import (
    tree_cat,
    tree_index,
    tree_pad,
    tree_shape,
    tree_stack,
)
from flash_rl.types import NDArray


@dataclass
class Trajectory:
    seed: int | None
    traj_id: str
    reset_kwargs: dict[str, Any]

    env_states: dict[str, Any]
    actions: npt.NDArray[np.float32]
    terminations: npt.NDArray[np.bool_]
    truncations: npt.NDArray[np.bool_]
    observations: npt.NDArray[np.float32] | None
    rewards: npt.NDArray[np.float32] | None
    successes: npt.NDArray[np.bool_] | None
    fails: npt.NDArray[np.bool_] | None

    def __post_init__(self):
        T = self.num_transitions
        assert tree_shape(self.env_states, first_only=True)[0] == T + 1
        assert len(self.actions) == T
        assert len(self.terminations) == T
        assert len(self.truncations) == T
        assert self.observations is None or len(self.observations) == T + 1
        assert self.rewards is None or len(self.rewards) == T
        assert self.successes is None or len(self.successes) == T
        assert self.fails is None or len(self.fails) == T

    @property
    def has_observations(self) -> bool:
        return self.observations is not None

    @property
    def num_transitions(self) -> int:
        return len(self.actions)

    @property
    def num_states(self) -> int:
        return self.num_transitions + 1
    
    @property
    def final_observation(self) -> npt.NDArray[np.float32] | None:
        return (
            self.observations[self.num_transitions]
            if self.has_observations
            else None
        )
    
    def to_transitions(self) -> dict[str, Any]:
        transitions = {
            "env_states": self.env_states,
            "actions": self.actions,
            "terminations": self.terminations,
            "truncations": self.truncations,
        }
        if self.observations is not None:
            transitions.update(
                observations=self.observations[:-1],
                next_observations=self.observations[1:],
            )
        for key in ("rewards", "successes", "fails"):
            value = getattr(self, key)
            if value is not None:
                transitions[key] = value

        return transitions


@dataclass
class TrajectoryDataset:
    dataset_path: str
    trajectories: dict[str, Trajectory]
    
    @cached_property
    def trajectory_lengths(self) -> list[int]:
        return [
            trajectory.num_transitions
            for trajectory in self.trajectories.values()
        ]

    @cached_property
    def num_transitions(self) -> int:
        return sum(self.trajectory_lengths)

    @cached_property
    def max_num_transitions(self) -> int:
        return max(self.trajectory_lengths)
    
    @property
    def has_observations(self) -> bool:
        return all(
            trajectory.has_observations
            for trajectory in self.trajectories.values()
        )

    @property
    def num_trajectories(self) -> int:
        return len(self.trajectories)

    @property
    def num_states(self) -> int:
        return self.num_transitions + self.num_trajectories

    @property
    def max_num_states(self) -> int:
        return self.max_num_transitions + 1
    
    @property
    def final_observations(self) -> npt.NDArray[np.float32] | None:
        return (
            np.stack([trajectory.final_observation for trajectory in self.trajectories.values()])
            if self.has_observations
            else None
        )
    
    def fill_observations(self, observation_fn: Callable[[Any], npt.NDArray[np.float32]]) -> None:
        """
        Compute missing observations from the stored environment states.

        Args:
            observation_fn: Maps batched environment states to their observations.
        """
        trajectories = list(self.trajectories.values())
        observations = observation_fn(tree_cat([traj.env_states for traj in trajectories]))
        split_indices = np.cumsum([traj.num_states for traj in trajectories])[:-1]
        for traj, obs in zip(trajectories, np.split(observations, split_indices)):
            traj.observations = obs

    def stack(self) -> dict[str, Any]:
        """
        Stacks trajectories along the step dimension with zero-padding.

        Returns:
            A pytree with leaves shaped (num_trajectories, max_size, ...), where
            max_size is max_num_states for env_states and max_num_transitions
            for all other fields.
        """
        transitions = {
            traj_id: trajectory.to_transitions()
            for traj_id, trajectory in self.trajectories.items()
        }

        stacked = {}
        for key in transitions[next(iter(transitions))]:
            trees = [transition[key] for transition in transitions.values()]
            target_size = (
                self.max_num_states
                if key == "env_states"
                else self.max_num_transitions
            )
            padded_trees = [tree_pad(tree, target_size) for tree in trees]
            stacked[key] = tree_stack(padded_trees)

        return stacked


def _load_h5_data(data):
    if "treedef" in data.attrs:
        treedef = pickle.loads(data.attrs["treedef"].tobytes())
        if len(data) != treedef.num_leaves:
            raise ValueError(
                f"Expected {treedef.num_leaves} pytree leaves, but found {len(data)} HDF5 datasets."
            )
        leaves = [
            data[str(i)][:]
            for i in range(treedef.num_leaves)
        ]
        return jax.tree.unflatten(treedef, leaves)

    out = {}
    for k in data.keys():
        if isinstance(data[k], h5py.Dataset):
            out[k] = data[k][:]
        else:
            out[k] = _load_h5_data(data[k])
    return out


def load_trajectory_dataset(
    dataset_path: str,
    num_trajectories: int = -1,
    shuffle: bool = False,
    skip_failed: bool = True,
    sparse_rewards: bool = True,
    rng: np.random.Generator | int | None = None,
) -> TrajectoryDataset:
    """Loads a dataset .h5 file (in the maniskill format) and returns a dataclass holding that data.

    Args:
        dataset_path: Path to the dataset .h5 file.
        num_trajectories: Number of trajectories to load, -1 for all.
        shuffle: Whether to shuffle the trajectories.
        skip_failed: Whether to skip failed trajectories, if the task defines failure.
        sparse_rewards: Whether to use success as the reward instead of the stored rewards.
        rng: RNG used when shuffling demonstration data.
    """
    trajectory_dataset_path = os.path.expanduser(dataset_path)
    trajectory_dataset = h5py.File(trajectory_dataset_path)
    with open(trajectory_dataset_path.replace(".h5", ".json"), "r") as f:
        trajectory_dataset_meta = json.load(f)
    if num_trajectories == -1:
        num_trajectories = len(trajectory_dataset_meta["episodes"])
    if shuffle:
        rng = np.random.default_rng(rng)
        rng.shuffle(trajectory_dataset_meta["episodes"])
    
    # Skip overly long trajectories (> threshold × median length).
    elapsed_steps = []
    for episode in trajectory_dataset_meta["episodes"]:
        if skip_failed and not episode.get("success", True):
            continue
        elapsed_steps.append(episode["elapsed_steps"])
    median_elapsed_steps = np.median(elapsed_steps)
    threshold = 1.2 * median_elapsed_steps  # Heuristic cutoff; may need tuning for small datasets.

    trajectories: dict[str, Trajectory] = {}
    for episode in trajectory_dataset_meta["episodes"]:
        # NOTE (stao): MS3 dataset stores success elsewhere
        # Tasks without success info are treated as successful and not skipped.
        if (
            (skip_failed and not episode.get("success", True))
            or episode["elapsed_steps"] > threshold
        ):
            continue
        
        traj_id = str(episode["episode_id"])
        reset_kwargs = episode.get("reset_kwargs", {})
        if "episode_seed" in episode:
            seed = episode["episode_seed"]
        elif "seed" in reset_kwargs:
            seed = reset_kwargs["seed"]
        else:
            seed = None

        trajectory = trajectory_dataset[f"traj_{traj_id}"]
        
        def _safe_load(key: str) -> NDArray | dict[str, Any] | None:
            value = trajectory.get(key)
            if value is None:
                return
            if isinstance(value, h5py.Dataset):
                return value[:]
            elif isinstance(value, h5py.Group):
                tmp = _load_h5_data(value)
                return tmp or None
            else:
                raise TypeError(f"Unexpected HDF5 object: {type(value)}")
        
        env_states = _safe_load("env_states")
        actions = _safe_load("actions")
        terminations = _safe_load("terminated")
        truncations = _safe_load("truncated")
        observations = _safe_load("obs")
        rewards = _safe_load("rewards")
        successes = _safe_load("success")
        fails = _safe_load("fail")

        if successes is not None and (sparse_rewards or rewards is None):
            rewards = successes.astype(np.float32)

        # lightly truncate trajectory to improve reverse curriculum speed, it is not necessary however
        if successes is not None:
            num_steps_in_success = successes.sum()
            if num_steps_in_success > 50:
                num_states = tree_shape(env_states, first_only=True)[0]
                truncate_idx = num_states - (num_steps_in_success - 50)

                def _safe_tree_index(tree: Any, index: Any) -> Any:
                    return tree_index(tree, index) if tree is not None else None
                
                env_states = _safe_tree_index(env_states, slice(truncate_idx + 1))
                actions = _safe_tree_index(actions, slice(truncate_idx))
                terminations = _safe_tree_index(terminations, slice(truncate_idx))
                truncations = _safe_tree_index(truncations, slice(truncate_idx))
                observations = _safe_tree_index(observations, slice(truncate_idx + 1))
                rewards = _safe_tree_index(rewards, slice(truncate_idx))
                successes = _safe_tree_index(successes, slice(truncate_idx))
                fails = _safe_tree_index(fails, slice(truncate_idx))

        trajectories[traj_id] = Trajectory(
            seed=seed,
            traj_id=traj_id,
            reset_kwargs=reset_kwargs,
            env_states=env_states,
            actions=actions,
            terminations=terminations,
            truncations=truncations,
            observations=observations,
            rewards=rewards,
            successes=successes,
            fails=fails,
        )
        if len(trajectories) >= num_trajectories:
            break

    print(
        f"Loaded dataset at {trajectory_dataset_path}, "
        f"shuffle={shuffle}, "
        f"skip_failed={skip_failed}, "
        f"loaded {len(trajectories)} demos"
    )
    trajectory_dataset.close()
    
    return TrajectoryDataset(dataset_path=trajectory_dataset_path, trajectories=trajectories)
