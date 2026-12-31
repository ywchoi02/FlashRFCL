from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar, cast

import torch

from flash_rl.agents.wrappers import BaseAgentWrapper
from flash_rl.buffers import DemoReplayBuffer

if TYPE_CHECKING:
    from flash_rl.agents import BaseAgent
    from flash_rl.buffers import Batch
    from flash_rl.curricula import CurriculumContext

Config = TypeVar("Config")


class RLPDAgentWrapper(BaseAgentWrapper[Config], Generic[Config]):
    def __init__(
        self,
        agent: BaseAgent[Config],
        curriculum_context: CurriculumContext | None,
    ):
        super().__init__(agent)
        self._curriculum_context = curriculum_context
        self._curriculum_config = curriculum_context.config
        self._demo_sample_batch_size = agent.cfg.sample_batch_size // 2
        demo_dataset = curriculum_context.dataset.demo_trajectories
        self._demo_buffer = DemoReplayBuffer(
            observation_space=agent.observation_space,
            action_space=agent.action_space,
            n_step=agent.cfg.n_step,
            gamma=agent.cfg.gamma,
            max_length=demo_dataset.num_transitions,
            min_length=0,
            sample_batch_size=self._demo_sample_batch_size,
            device_type=agent.cfg.device_type,
            demo_dataset=demo_dataset,
        )
        curriculum_context.dataset.demo_trajectories = None  # No longer needed after copying into DemoReplayBuffer.

    def _construct_batch(self) -> Batch:
        sample_batch_size = self.cfg.sample_batch_size - self._demo_sample_batch_size
        demo_idxs = torch.randint(0, len(self._demo_buffer), (self._demo_sample_batch_size,), device=self._device)
        idxs = torch.randint(0, len(self._replay_buffer), (sample_batch_size,), device=self._device)

        demo_batch = cast(dict[str, torch.Tensor], self._demo_buffer.sample(demo_idxs))
        batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample(idxs))

        merged_batch: Batch = {}
        for key in demo_batch:
            merged_batch[key] = torch.cat([demo_batch[key], batch[key]], dim=0)

        return merged_batch
