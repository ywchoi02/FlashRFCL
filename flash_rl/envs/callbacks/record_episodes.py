# Adapted from ManiSkill (Apache-2.0, see licenses/ManiSkill-LICENSE), with modifications:
# https://github.com/haosulab/ManiSkill/blob/main/mani_skill/utils/wrappers/record.py

import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import jax
import numpy as np
import numpy.typing as npt

from flash_rl.envs.callbacks.base import VectorEnvCallback
from flash_rl.envs.io_utils import dump_json
from flash_rl.envs.utils import tree_stack, tree_to_numpy, tree_update
from flash_rl.envs.vector_env import BaseVectorEnv, ResetContext, StepContext


@dataclass
class Step:
    env_states: Any
    observations: npt.NDArray[np.float32]
    actions: npt.NDArray[np.float32]
    rewards: npt.NDArray[np.float32]
    terminations: npt.NDArray[np.bool_]
    truncations: npt.NDArray[np.bool_]

    success: npt.NDArray[np.bool_] | None = None
    fail: npt.NDArray[np.bool_] | None = None

    dones: npt.NDArray[np.bool_] = field(init=False)

    def __post_init__(self):
        for field in (
            "env_states",
            "observations",
            "actions",
            "rewards",
            "terminations",
            "truncations",
            "success",
            "fail",
        ):
            attr = getattr(self, field)
            if attr is not None:
                setattr(self, field, tree_to_numpy(attr))

        self.dones = self.terminations | self.truncations


@dataclass
class TrajectoryBuffer:
    steps: list[Step] = field(default_factory=list)

    episode_start_ptr: npt.NDArray[np.int64] | None = field(default=None, init=False)
    """points to index in steps where current episode started per environment"""

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def store_success(self) -> bool:
        return len(self) > 0 and all(s.success is not None for s in self.steps)

    @property
    def store_fail(self) -> bool:
        return len(self) > 0 and all(s.fail is not None for s in self.steps)

    def reset(self) -> None:
        self.steps.clear()
        self.episode_start_ptr = None

    def add(self, step: Step, env_idx: npt.NDArray[np.int64] | None = None) -> None:
        # Lazy initialization
        if self.episode_start_ptr is None:
            self.episode_start_ptr = np.zeros(len(step.actions), dtype=np.int64)

        if len(self) == 0 or env_idx is None:
            self.steps.append(step)
            return

        last = self.steps[-1]

        for field in (
            "env_states",
            "observations",
            "actions",
            "rewards",
            "terminations",
            "truncations",
            "dones",
        ):
            dst = getattr(last, field)
            src = getattr(step, field)
            setattr(last, field, tree_update(dst, env_idx, src))

        for field in (
            "success",
            "fail",
        ):
            src = getattr(step, field)
            if src is not None and getattr(self, f"store_{field}"):
                dst = getattr(last, field)
                setattr(last, field, tree_update(dst, env_idx, src))

        self.episode_start_ptr[env_idx] = len(self) - 1

    def stack(self) -> Step:
        """
        Stacks list[Step] along time axis (0) to create a single Step
        holding arrays of shape [T, num_envs, ...].
        """
        if len(self) == 0:
            raise ValueError("Cannot stack an empty TrajectoryBuffer.")

        return Step(
            env_states=tree_stack([s.env_states for s in self.steps]),
            observations=tree_stack([s.observations for s in self.steps]),
            actions=tree_stack([s.actions for s in self.steps]),
            rewards=tree_stack([s.rewards for s in self.steps]),
            terminations=tree_stack([s.terminations for s in self.steps]),
            truncations=tree_stack([s.truncations for s in self.steps]),
            success=tree_stack([s.success for s in self.steps]) if self.store_success else None,
            fail=tree_stack([s.fail for s in self.steps]) if self.store_fail else None,
        )

    def trim(self) -> None:
        """Discards flushed steps prior to min_env_ptr and rebases episode pointers."""
        if len(self) == 0 or self.episode_start_ptr is None:
            return

        min_ptr = int(self.episode_start_ptr.min())
        if min_ptr > 0:
            self.steps = self.steps[min_ptr:]
            self.episode_start_ptr -= min_ptr


class RecordEpisodeCallback(VectorEnvCallback):
    """Records completed episodes to an HDF5 file, with metadata in a matching JSON file.

    Args:
        output_dir: Directory where the .h5 and .json files are saved.
        save_observations: Whether to save observations. If False, they are recomputed
            from the env states when the demonstrations are loaded for training.
        source_type: Optional label for how the episodes were generated (e.g., "rl").
        source_desc: Optional description of the source.
    """

    def __init__(
        self,
        output_dir: str,
        save_observations: bool = True,
        source_type: str | None = None,
        source_desc: str | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.save_observations = save_observations
        self._episode_id = -1
        self._trajectory_buffer = TrajectoryBuffer()
        self._warned_missing_success = False

        # Files are opened on the first reset.
        self._h5_file: h5py.File | None = None
        self._json_path: Path | None = None
        self._json_data: dict[str, Any] = {}
        if source_type is not None:
            self._json_data["source_type"] = source_type
        if source_desc is not None:
            self._json_data["source_desc"] = source_desc

    def after_step(
        self,
        envs: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        success = step_context.infos.get("success")
        if success is None and not self._warned_missing_success:
            warnings.warn(
                "infos['success'] is missing, so episodes are saved without success labels "
                "and will be treated as successful when loaded as demonstrations."
            )
            self._warned_missing_success = True

        self._trajectory_buffer.add(
            Step(
                env_states=envs.get_env_states(),
                observations=step_context.observations,
                actions=step_context.actions,
                rewards=step_context.rewards,
                terminations=step_context.terminations,
                truncations=step_context.truncations,
                success=success,
                fail=step_context.infos.get("fail"),
            )
        )

        return step_context

    def before_reset(
        self,
        envs: BaseVectorEnv,
        reset_context: ResetContext,
    ) -> ResetContext:
        options = reset_context.options or {}
        if "env_idx" in options:
            if len(self._trajectory_buffer) > 1:
                self._flush_trajectory(tree_to_numpy(options["env_idx"]))
        else:
            # Full reset: completed episodes were already saved, so the rest are incomplete.
            self._trajectory_buffer.reset()

        return reset_context

    def after_reset(
        self,
        envs: BaseVectorEnv,
        reset_context: ResetContext,
    ) -> ResetContext:
        if self._h5_file is None:
            self._open_files(envs)

        if reset_context.infos.get("reconfigure", False):
            # if we reconfigure, there is the possibility that state dictionary looks different now
            # so trajectory buffer must be wiped
            self._trajectory_buffer.reset()

        num_envs = envs.num_envs
        options = reset_context.options or {}
        self._trajectory_buffer.add(
            Step(
                env_states=envs.get_env_states(),
                observations=reset_context.observations,
                # NOTE: first reward/action etc. are ignored when saving trajectories to disk
                actions=np.zeros(envs.action_space.shape, dtype=np.float32),
                rewards=np.zeros(num_envs, dtype=np.float32),
                terminations=np.ones(num_envs, dtype=bool),
                truncations=np.ones(num_envs, dtype=bool),
                success=np.zeros(num_envs, dtype=bool),
                fail=np.zeros(num_envs, dtype=bool),
            ),
            env_idx=tree_to_numpy(options.get("env_idx", np.arange(num_envs))),
        )

        return reset_context

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None

    def _open_files(self, envs: BaseVectorEnv) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Follows ManiSkill's naming: trajectory.<obs_mode>.<control_mode>.<sim_backend>
        env_info = envs.env_info
        obs_mode = "state" if self.save_observations else "none"
        parts = ["trajectory", obs_mode, env_info.get("control_mode"), env_info.get("sim_backend")]
        name = ".".join(part for part in parts if part)

        # Mode "x" raises an error instead of overwriting existing demonstrations.
        self._h5_file = h5py.File(self.output_dir / f"{name}.h5", "x")
        self._json_path = self.output_dir / f"{name}.json"
        self._json_data["env_info"] = env_info
        self._json_data["episodes"] = []

    def _flush_trajectory(self, env_indices: npt.NDArray[np.int64]) -> None:
        """Saves the current episode of each given environment to disk."""
        trajectories = self._trajectory_buffer.stack()
        end_ptr = len(self._trajectory_buffer)

        for env_idx in env_indices:
            start_ptr = self._trajectory_buffer.episode_start_ptr[env_idx]
            # Advance start pointer for this env to end_ptr
            self._trajectory_buffer.episode_start_ptr[env_idx] = end_ptr

            # Skip episodes without any actions.
            if end_ptr - start_ptr <= 1:
                continue

            self._episode_id += 1
            group = self._h5_file.create_group(f"traj_{self._episode_id}", track_order=True)
            episode_info = {
                "episode_id": self._episode_id,
                "elapsed_steps": end_ptr - start_ptr - 1,
            }

            # Store leaves and treedef to support arbitrary pytrees (e.g., mjx.Data).
            env_states_group = group.create_group("env_states", track_order=True)
            leaves, treedef = jax.tree.flatten(trajectories.env_states)
            for i, leaf in enumerate(leaves):
                # shape: (T + 1, feature_dim)
                env_states_group.create_dataset(str(i), data=leaf[start_ptr:end_ptr, env_idx])
            env_states_group.attrs["treedef"] = np.frombuffer(pickle.dumps(treedef), dtype=np.uint8)

            if self.save_observations:
                # shape: (T + 1, feature_dim)
                group.create_dataset("obs", data=trajectories.observations[start_ptr:end_ptr, env_idx])

            # Slice from start_ptr + 1 to remove the first dummy frame.
            for key, data, dtype in (
                ("actions", trajectories.actions, np.float32),
                ("rewards", trajectories.rewards, np.float32),
                ("terminated", trajectories.terminations, bool),
                ("truncated", trajectories.truncations, bool),
                ("success", trajectories.success, bool),
                ("fail", trajectories.fail, bool),
            ):
                if data is not None:
                    group.create_dataset(key, data=data[start_ptr + 1 : end_ptr, env_idx], dtype=dtype)

            if trajectories.success is not None:
                episode_info["success"] = trajectories.success[end_ptr - 1, env_idx]
            if trajectories.fail is not None:
                episode_info["fail"] = trajectories.fail[end_ptr - 1, env_idx]

            self._json_data["episodes"].append(episode_info)

        dump_json(self._json_path, self._json_data, indent=2)
        self._trajectory_buffer.trim()
