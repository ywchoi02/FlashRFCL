from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch

from flash_rl.buffers.torch_buffer import TorchUniformBuffer

if TYPE_CHECKING:
    from flash_rl.buffers import Batch
    from flash_rl.data import TrajectoryDataset
    from flash_rl.types import NDArray


class DemoReplayBuffer(TorchUniformBuffer):
    def __init__(
        self,        
        observation_space: gym.spaces.Space[NDArray],
        action_space: gym.spaces.Space[NDArray],
        n_step: int,
        gamma: float,
        max_length: int,
        min_length: int,
        sample_batch_size: int,
        device_type: str,
        demo_dataset: TrajectoryDataset,
    ):
        super(DemoReplayBuffer, self).__init__(
            observation_space,
            action_space,
            n_step,
            gamma,
            max_length,
            min_length,
            sample_batch_size,
            device_type,
        )

        for demo_trajectory in demo_dataset.trajectories.values():
            demo_transitions = demo_trajectory.to_transitions()
            for t in range(demo_trajectory.num_transitions):
                self.add(
                    {
                        "observation": self._to_tensor(demo_transitions["observations"][t]).unsqueeze(0),
                        "action": self._to_tensor(demo_transitions["actions"][t]).unsqueeze(0),
                        "reward": self._to_tensor(demo_transitions["rewards"][t]).unsqueeze(0),
                        "terminated": self._to_tensor(demo_transitions["terminations"][t]).unsqueeze(0),
                        "truncated": self._to_tensor(demo_transitions["truncations"][t]).unsqueeze(0),
                        "next_observation": self._to_tensor(demo_transitions["next_observations"][t]).unsqueeze(0),
                    }
                )
            self._flush()
        
    def _store_transition(self, transition: Batch) -> None:
        add_batch_size = len(transition["observation"])
        end_idx = self._current_idx + add_batch_size

        if end_idx <= self._max_length:
            # Contiguous slice — avoids scatter and tensor allocation
            idxs: Any = slice(self._current_idx, end_idx)
        else:
            idxs = (torch.arange(add_batch_size, device=self._device) + self._current_idx) % self._max_length

        self._observations[idxs] = transition["observation"].to(self._observations.dtype)
        self._next_observations[idxs] = transition["next_observation"].to(self._next_observations.dtype)
        self._actions[idxs] = transition["action"].to(self._actions.dtype)
        self._rewards[idxs] = transition["reward"].to(self._rewards.dtype)
        self._terminateds[idxs] = transition["terminated"].to(self._terminateds.dtype)
        self._truncateds[idxs] = transition["truncated"].to(self._truncateds.dtype)
        self._effective_n_steps[idxs] = transition["effective_n_steps"].to(self._effective_n_steps.dtype)

        self._num_in_buffer = min(self._num_in_buffer + add_batch_size, self._max_length)
        self._current_idx = (self._current_idx + add_batch_size) % self._max_length
    
    def _flush(self) -> None:
        n_step_orig = self._n_step

        # pop the transition that was just handled at the end of the loop
        if len(self._n_step_transitions) > 0:
            self._n_step_transitions.popleft()

        # process the remaining (n_step - 1) leftovers
        while len(self._n_step_transitions) > 0:
            self._n_step = len(self._n_step_transitions)
            # add to the buffer
            n_step_prev_transition = self._get_n_step_prev_transition()
            self._store_transition(n_step_prev_transition)
            # pop the one we just finished
            self._n_step_transitions.popleft()

        self._n_step = n_step_orig
