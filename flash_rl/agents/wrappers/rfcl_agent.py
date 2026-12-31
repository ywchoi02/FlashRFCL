from __future__ import annotations

from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import torch

from flash_rl.agents.wrappers import BaseAgentWrapper
from flash_rl.buffers import DemoReplayBuffer

if TYPE_CHECKING:
    from flash_rl.agents import BaseAgent
    from flash_rl.buffers import Batch
    from flash_rl.curricula import CurriculumContext

Config = TypeVar("Config")


class RFCLAgentWrapper(BaseAgentWrapper[Config], Generic[Config]):
    def __init__(
        self,
        agent: BaseAgent[Config],
        curriculum_context: CurriculumContext,
    ):
        super().__init__(agent)
        self._curriculum_context = curriculum_context
        self._curriculum_config = curriculum_context.config
        if (
            self._curriculum_config.rfcl.forward_only
            or not self._curriculum_config.train_on_demo_actions
        ):
            self._demo_sample_batch_size = 0
            self._update_sampling_ratio = False
        else:
            self._init_demo_batch_size = agent.cfg.sample_batch_size // 2
            self._demo_sample_batch_size = self._init_demo_batch_size
            self._update_sampling_ratio = self._curriculum_config.rfcl.anneal_p_demo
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

        self._reverse_curriculum_steps_logged = False
        self._forward_curriculum_steps_logged = False
    
    def _construct_batch(self) -> Batch:
        if self._demo_sample_batch_size == 0:
            idxs = torch.randint(0, len(self._replay_buffer), (self.cfg.sample_batch_size,), device=self._device)
            train_batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample(idxs))
        else:
            sample_batch_size = self.cfg.sample_batch_size - self._demo_sample_batch_size
            demo_idxs = torch.randint(0, len(self._demo_buffer), (self._demo_sample_batch_size,), device=self._device)
            idxs = torch.randint(0, len(self._replay_buffer), (sample_batch_size,), device=self._device)

            demo_batch = cast(dict[str, torch.Tensor], self._demo_buffer.sample(demo_idxs))
            batch = cast(dict[str, torch.Tensor], self._replay_buffer.sample(idxs))

            train_batch: Batch = {}
            for key in demo_batch:
                train_batch[key] = torch.cat([demo_batch[key], batch[key]], dim=0)

        return train_batch
    
    def _update_demo_sample_batch_size(self) -> None:
        if self._update_sampling_ratio:
            metadata = self._curriculum_context.metadata
            if metadata.reverse_curriculum_done:
                self._demo_sample_batch_size = 0
            else:
                demo_metadata = metadata.demos
                unsolved_proportion = 1 - demo_metadata.solved.float().mean()
                self._demo_sample_batch_size = int(self._init_demo_batch_size * unsolved_proportion)
            self._update_sampling_ratio = self._demo_sample_batch_size > 0
    
    def get_curriculum_status(self, step: int) -> tuple[dict[str, Any], bool]:
        metrics = self.agent.get_metrics()
        early_stop = False
        metadata = self._curriculum_context.metadata

        # Reverse Curriculum Logs
        if (
            not self._curriculum_config.rfcl.forward_only
            and not self._reverse_curriculum_steps_logged
        ):
            demo_metadata = metadata.demos
            start_step_frac = demo_metadata.start_step_frac.detach().cpu()
            metrics.update({
                "hist/reverse_curriculum/start_step_frac_distribution": start_step_frac,
                "reverse_curriculum/mean_start_step_frac": start_step_frac.mean(),
            })
            if metadata.reverse_curriculum_done:
                metrics.update({"reverse_curriculum/stage_1_steps": step})
                self._reverse_curriculum_steps_logged = True
                if self._curriculum_config.rfcl.reverse_only:
                    print("Reverse solved > 0.9 of demos. Stopping stage 1.")
                    early_stop = True
            self._update_demo_sample_batch_size()
        
        # Forward Curriculum Logs
        if (
            not self._curriculum_config.rfcl.reverse_only
            and not self._forward_curriculum_steps_logged
        ):
            initial_state_metadata = metadata.initial_states
            percent_solved = (initial_state_metadata.success_rates >= 0.75).float().mean()
            mean_success_rate = (initial_state_metadata.success_rates[initial_state_metadata.seen_mask]).mean()
            metrics.update({
                "forward_curriculum/percent_solved": percent_solved,
                "forward_curriculum/mean_success_rate": mean_success_rate,
            })
            if metadata.forward_curriculum_done:
                print("Forward solved > 0.95 of cached levels. Stopping stage 2.")
                metrics.update({"forward_curriculum/stage_2_steps": step})
                self._forward_curriculum_steps_logged = True

        return metrics, early_stop
