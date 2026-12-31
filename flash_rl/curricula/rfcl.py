# Adapted from RFCL (MIT, see licenses/RFCL-LICENSE), with modifications:
# https://github.com/StoneT2000/rfcl

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import torch

from flash_rl.buffers.state_stat_buffer import StateStatsBuffer
from flash_rl.curricula.base import Curriculum, CurriculumMetadata
from flash_rl.data import CurriculumDataset
from flash_rl.envs.utils import jax_to_torch, to_numpy, to_torch, torch_to_jax
from flash_rl.types import Tensor


# ============================================================
# CONFIGS
# ============================================================


@dataclass
class ReverseCurriculumConfig:
    """Configuration for reverse curriculum learning.

    Attributes:
        start_step_sampler: Sampling distribution over the start-step support
            defined by the current reverse curriculum stage.
        max_start_step_offset: Maximum non-negative integer offset added to the
            current start step of each demonstration to define the start-step
            support.
        reverse_step_size: Positive integer subtracted from the current start
            step to move the start-step support backward for the next reverse
            curriculum stage.
        demo_horizon_to_max_steps_ratio: Ratio of demonstration trajectory
            length to episode time limit. Larger values result in shorter
            episode time limits.
        pass_threshold: Minimum success rate required at the first start step
            before advancing the reverse curriculum for a demonstration.
    """

    start_step_sampler: Literal["uniform", "geometric"] = "geometric"
    max_start_step_offset: int = 8
    reverse_step_size: int = 4
    demo_horizon_to_max_steps_ratio: float = 3.0
    pass_threshold: float = 0.75


@dataclass
class ForwardCurriculumConfig:
    """Configuration for forward curriculum learning.

    Attributes:
        score_fn: Function used to score seen initial states.
        score_transform: Function mapping state scores to prioritization
            weights.
        score_temperature: Temperature controlling the softness of the
            score-prioritized distribution.
        staleness_transform: Function mapping state staleness to
            prioritization weights.
        staleness_temperature: Temperature controlling the softness of the
            staleness-prioritized distribution.
        staleness_weight: Weight assigned to the staleness-prioritized
            distribution when combining it with the score-prioritized
            distribution.
        replay_schedule: Schedule controlling how replay probability changes
            throughout the curriculum.
        rho: Fraction of initial states that must be seen before replaying
            seen initial states.
        nu: Probability of sampling an unseen initial state when mixing seen
            and unseen states under ``replay_schedule="fixed"``.
        init_seen_only_near_demo: Whether to initially mark only states near
            demonstration initial states as seen.
    """

    score_fn: str = "success_once_score"
    score_transform: Literal["constant", "identity", "rank", "rankmin", "power", "softmax"] = "rankmin"
    score_temperature: float = 0.1
    staleness_transform: Literal["constant", "identity", "rank", "rankmin", "power", "softmax"] = "rankmin"
    staleness_temperature: float = 0.1
    staleness_weight: float = 0.3
    replay_schedule: Literal["fixed", "proportionate", "midpeak_parabolic"] = "midpeak_parabolic"
    rho: float = 0
    nu: float = 0.5
    init_seen_only_near_demo: bool = False


@dataclass
class ReverseForwardCurriculumConfig:
    """Configuration for reverse-forward curriculum learning.

    Attributes:
        reverse_only: Whether to stop training after the reverse curriculum completes.
        forward_only: Whether to skip the reverse curriculum.
        start_forward_early: Whether to start the forward curriculum once the policy
            successfully completes the reverse curriculum for at least one demonstration.
        anneal_p_demo: Whether to anneal the probability of sampling demonstration states 
            as the curriculum progresses.
        reset_to_cached_states_only: Whether to reset only to the originally cached
            initial states during the forward curriculum.
        verbose: Defaults to False. If True, prints additional logs to the terminal.
        device_type: Device type used to cache curriculum metadata.
        reverse: Configuration for the reverse curriculum.
        forward: Configuration for the forward curriculum.
    """

    reverse_only: bool = False
    forward_only: bool = False
    start_forward_early: bool = True
    anneal_p_demo: bool = True
    reset_to_cached_states_only: bool = False
    verbose: bool = False
    device_type: str = "cuda"
    reverse: ReverseCurriculumConfig = field(default_factory=ReverseCurriculumConfig)
    forward: ForwardCurriculumConfig = field(default_factory=ForwardCurriculumConfig)


# ============================================================
# METADATA
# ============================================================


@dataclass
class DemoMetadata:
    """Metadata for demonstrations.

    Attributes:
        start_steps: An integer tensor of shape (num_demos,) containing the
            current curriculum start step for each demonstration.
        success_rates: A tensor of shape (num_demos * max_demo_traj_len,)
            containing the success rate of each demonstration state.
        step_curriculum_mask: A boolean tensor of shape (num_demos,) indicating
            which demonstrations should advance to the next reverse curriculum
            stage.
        start_step_frac: A tensor of shape (num_demos,) containing the
            normalized start step for each demonstration.
        solved: A boolean tensor of shape (num_demos,) indicating whether the
            reverse curriculum has completed for each demonstration.
    """

    start_steps: torch.Tensor
    success_rates: torch.Tensor
    step_curriculum_mask: torch.Tensor
    start_step_frac: torch.Tensor
    solved: torch.Tensor


@dataclass
class InitialStateMetadata:
    """Metadata for initial states.

    Attributes:
        success_rates: A tensor of shape (num_initial_states,) containing the
            success rate for each initial state.
        scores: A tensor of shape (num_initial_states,) containing the score of
            each initial state.
        staleness: A tensor of shape (num_initial_states,) containing the
            staleness of each initial state.
        seen_mask: A boolean tensor of shape (num_initial_states,) indicating
            whether each initial state has been seen.
    """

    success_rates: torch.Tensor
    scores: torch.Tensor
    staleness: torch.Tensor
    seen_mask: torch.Tensor


@dataclass
class EnvMetadata:
    """Metadata for environments.

    Note:
        ``start_steps`` and ``demo_traj_lengths`` are only used for
        environments reset to demonstration states. They are primarily tracked
        to compute the dynamic episode time limit for the reverse curriculum.

    Attributes:
        episode_lengths: An integer tensor of shape (num_envs,) containing the
            current episode length since the last reset for each environment.
        reset_data_indices: An integer tensor of shape (num_envs,) containing
            the indices into the cached reset data used to reset each environment.
        forward_curriculum_mask: A boolean tensor of shape (num_envs,)
            indicating whether each environment is currently assigned to the
            forward curriculum.
        start_steps: An integer tensor of shape (num_envs,) containing the
            curriculum start step within the demonstration trajectory for each
            environment.
        demo_traj_lengths: An integer tensor of shape (num_envs,) containing
            the length of the corresponding demonstration trajectory for each
            environment.
    """
    
    episode_lengths: torch.Tensor
    reset_data_indices: torch.Tensor
    forward_curriculum_mask: torch.Tensor
    start_steps: torch.Tensor
    demo_traj_lengths: torch.Tensor


@dataclass
class ReverseForwardCurriculumMetadata(CurriculumMetadata):
    """Metadata for reverse-forward curriculum learning.

    Attributes:
        reverse_curriculum_done: Whether the reverse curriculum has completed.
        forward_curriculum_done: Whether the forward curriculum has completed.
        demos: Metadata for the demonstrations.
        initial_states: Metadata for the initial states.
        envs: Metadata for the environments.
    """

    reverse_curriculum_done: bool = False
    forward_curriculum_done: bool = False
    demos: DemoMetadata | None = None
    initial_states: InitialStateMetadata | None = None
    envs: EnvMetadata | None = None


# ============================================================
# Curricula
# ============================================================


class ReverseCurriculumStrategy:
    """Implements the reverse curriculum strategy over demonstration states.

    This class maintains the metadata that defines the reverse curriculum for each
    demonstration. It receives aggregated episode statistics indexed by
    demonstration state, updates the curriculum state accordingly, and samples
    indices of demonstration states according to the current curriculum.

    Each demonstration state is identified by a tuple ``(i, j)``, where ``i`` is
    the demonstration index and ``j`` is the start step within that demonstration.

    Attributes:
        num_envs: Number of parallel environments.
        dataset: Dataset containing the demonstrations.
        config: Configuration for reverse curriculum learning.
        device_type: Device type used to cache curriculum metadata.
    """

    def __init__(
        self,
        num_envs: int,
        dataset: CurriculumDataset,
        config: ReverseCurriculumConfig,
        device_type: str,
        verbose: bool,
        start_forward_early: bool = False,
    ):
        self._config = config
        self._device = torch.device(
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._verbose = verbose
        self._start_forward_early = start_forward_early
        
        demo_trajectories = dataset.demo_trajectories
        self._num_demos = demo_trajectories.num_trajectories
        self._demo_traj_lengths = torch.tensor(demo_trajectories.trajectory_lengths, device=self._device)
        self._max_demo_num_states = demo_trajectories.max_num_states
        self._num_demo_states = dataset.num_demo_states
        self.demo_metadata = DemoMetadata(
            start_steps=self._demo_traj_lengths.clone(),
            success_rates=torch.zeros(self._num_demo_states, dtype=torch.float32, device=self._device),
            step_curriculum_mask=torch.zeros(self._num_demos, dtype=torch.bool, device=self._device),
            start_step_frac=torch.ones(self._num_demos, dtype=torch.float32, device=self._device),
            solved=torch.zeros(self._num_demos, dtype=torch.bool, device=self._device),
        )
        self._state_stats_buffer = StateStatsBuffer(
            episode_stats=["episode_count", "success_count"],
            num_states=self._num_demo_states,
            device_type=device_type,
            min_samples=max(3, round(math.log(num_envs, 4))),
        )
        self._demo_indices = torch.arange(self._num_demos, device=self._device)
        self._demo_weights = (
            torch.ones(self._num_demos, dtype=torch.float32, device=self._device)
            if start_forward_early
            else self.demo_metadata.start_step_frac
        )
        self._compute_start_steps()
        self._init_start_step_weights()
    
    def _compute_start_steps(self) -> None:
        """Compute the valid start-step support for the current curriculum stage."""
        start_step_horizon = self._config.max_start_step_offset + 1
        self._start_steps = (
            self.demo_metadata.start_steps.unsqueeze(-1).expand(-1, start_step_horizon)
            + torch.arange(start_step_horizon, device=self._device)
        )  # shape: (num_demos, start_step_horizon)
        self._start_steps = self._start_steps.clamp(
            max=self._demo_traj_lengths.unsqueeze(-1)
        )

    def _init_start_step_weights(self) -> None:
        """Initialize the start-step sampling distribution for each demonstration."""
        num_start_steps = self._start_steps.shape[-1]
        
        if self._config.start_step_sampler == "uniform":
            self._start_step_weights = (
                self._start_steps <= self._demo_traj_lengths.unsqueeze(-1)
            ).float()
        elif self._config.start_step_sampler == "geometric":
            tail_weight = 0.05
            start_step_offsets = torch.arange(num_start_steps, device=self._device)
            # Choose p such that the last start-step offset receives weight tail_weight.
            p = tail_weight ** (1 / num_start_steps)
            self._start_step_weights = torch.pow(p, start_step_offsets + 1).expand(self._num_demos, -1)
        else:
            raise ValueError(f"Unsupported start_step_sampler: {self._config.start_step_sampler!r}.")
    
    def update(
        self,
        episode_count: torch.Tensor,
        success_count: torch.Tensor,
    ) -> None:
        """Update demonstration statistics and advance the reverse curriculum."""
        self._state_stats_buffer.add(
            {
                "episode_count": episode_count.float(),
                "success_count": success_count.float(),
            }
        )
        done_indices = torch.where(episode_count > 0)[0]
        self.demo_metadata.success_rates[done_indices] = (
            self._state_stats_buffer.get_mean(["success_count"], done_indices)["success_count"]
        )

        all_success_rates = self.demo_metadata.success_rates.view(self._num_demos, self._max_demo_num_states)
        current_success_rates = all_success_rates[self._demo_indices, self.demo_metadata.start_steps]
        self.demo_metadata.step_curriculum_mask = (
            (self.demo_metadata.start_steps > 0)
            & (current_success_rates >= self._config.pass_threshold)
        )
        if self.demo_metadata.step_curriculum_mask.any():
            self._step_curriculum()
        
        self.demo_metadata.solved = all_success_rates[:, 0] >= self._config.pass_threshold

    def sample(self, num_samples: int | torch.Tensor) -> torch.Tensor:
        """Sample demonstration indices and start steps from the current curriculum."""
        demo_indices = torch.multinomial(self._demo_weights, num_samples, replacement=True)
        start_step_offsets = torch.multinomial(self._start_step_weights[demo_indices], 1).squeeze()
        start_steps = self._start_steps[demo_indices, start_step_offsets]
        return demo_indices, start_steps
    
    def _step_curriculum(self) -> None:
        """Advance the reverse curriculum for eligible demonstrations."""
        self.demo_metadata.start_steps = torch.where(
            self.demo_metadata.step_curriculum_mask,
            (self.demo_metadata.start_steps - self._config.reverse_step_size).clamp(min=0),
            self.demo_metadata.start_steps
        )
        start_step_frac = self.demo_metadata.start_steps / self._demo_traj_lengths
        self.demo_metadata.start_step_frac = start_step_frac
        if not self._start_forward_early:
            self._demo_weights = start_step_frac.clamp(min=1e-6)
        self._compute_start_steps()

        if self._verbose:
            print(
                f"Demo {torch.nonzero(self.demo_metadata.step_curriculum_mask, as_tuple=True)[0].tolist()} "
                f"stepping back to {self.demo_metadata.start_steps[self.demo_metadata.step_curriculum_mask].tolist()}"
            )
        self.demo_metadata.step_curriculum_mask.fill_(False)


class ForwardCurriculumStrategy:
    """Implements the forward curriculum strategy over initial states.

    This class maintains the metadata that defines the forward curriculum over
    initial states sampled from the environment's true initial-state distribution.
    It receives aggregated episode statistics indexed by initial state, updates the
    curriculum state accordingly, and samples initial-state indices according to the
    current curriculum.

    Attributes:
        num_envs: Number of parallel environments.
        dataset: Dataset containing the initial states.
        config: Configuration for forward curriculum learning.
        device_type: Device type used to cache curriculum metadata.
    """

    def __init__(
        self,
        num_envs: int,
        dataset: CurriculumDataset,
        config: ForwardCurriculumConfig,
        device_type: str,
        verbose: bool,
    ):
        self._config = config
        self._device = torch.device(
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._verbose = verbose
        self._num_demos = dataset.num_demos
        self._num_initial_states = dataset.num_initial_states
        self.initial_state_metadata = InitialStateMetadata(
            success_rates=torch.zeros(self._num_initial_states, dtype=torch.float32, device=self._device),
            scores=2*torch.ones(self._num_initial_states, dtype=torch.float32, device=self._device),
            staleness=torch.zeros(self._num_initial_states, dtype=torch.int64, device=self._device),
            seen_mask=torch.ones(self._num_initial_states, dtype=torch.bool, device=self._device),
        )
        self._state_stats_buffer = StateStatsBuffer(
            episode_stats=["episode_count", "success_count"],
            num_states=self._num_initial_states,
            device_type=device_type,
            min_samples=max(3, round(math.log(num_envs, 4))),
        )
        if config.init_seen_only_near_demo:
            # unseen initial state will be added to seen if the policy achieves nonzero success from it.
            self._bin_sample_counts = dataset.bin_sample_counts
            closest_to_demo_count = self._bin_sample_counts[0]
            self.initial_state_metadata.seen_mask[closest_to_demo_count:] = False
    
    def update(
        self,
        episode_count: torch.Tensor,
        success_count: torch.Tensor,
    ) -> None:
        """Update the forward curriculum using aggregated episode statistics."""
        self._state_stats_buffer.add(
            {
                "episode_count": episode_count.float(),
                "success_count": success_count.float(),
            }
        )
        done_indices = torch.where(episode_count > 0)[0]
        success_rates = self._state_stats_buffer.get_mean(["success_count"], done_indices)["success_count"]
        self.initial_state_metadata.success_rates[done_indices] = success_rates
        self.initial_state_metadata.scores[done_indices] = self._score_fn(success_rates)
        if self._config.staleness_weight > 0:
            self.initial_state_metadata.staleness += episode_count.sum()

        if self._config.init_seen_only_near_demo:
            # Mark levels as seen only if it achieves any success.
            unseen_done = ~self.initial_state_metadata.seen_mask[done_indices]
            tgt_idxs = done_indices[unseen_done]
            self.initial_state_metadata.seen_mask[tgt_idxs] = success_rates[unseen_done] > 0
    
    def _score_fn(self, success_rates: torch.Tensor) -> torch.Tensor:
        """Compute scores from initial-state success rates."""
        if self._config.score_fn == "success_once_score":
            unit_score = torch.ones(len(success_rates), dtype=torch.float, device=success_rates.device)
            score = 3 * unit_score
            score = torch.where(success_rates == 0, 2 * unit_score, score)
            score = torch.where(success_rates >= 0.75, unit_score, score)
        else:
            raise ValueError(f"Unsupported score_fn: {self._config.score_fn!r}.")
        return score

    def sample(self, num_samples: int | torch.Tensor) -> torch.Tensor:
        """Sample initial-state indices according to the current curriculum."""
        num_seen_initial_states = self.initial_state_metadata.seen_mask.sum()
        proportion_seen = num_seen_initial_states / self._num_initial_states
        if self._verbose:
            edge_ct = (self.initial_state_metadata.scores == 3).sum()
            within_ct = (self.initial_state_metadata.scores == 1).sum()
            print(
                f"percent on edge of ability: {edge_ct} - {edge_ct / num_seen_initial_states:.1%}, "
                f"percent solved: {within_ct} - {within_ct / num_seen_initial_states:.1%}"
            )

        if num_seen_initial_states == self._num_initial_states:
            reset_indices = self._sample_seen_initial_states(num_samples)
        else:
            unseen_reset_indices = self._sample_unseen_initial_states(num_samples)
            if proportion_seen <= self._config.rho:
                reset_indices = unseen_reset_indices
            else:
                seen_reset_indices = self._sample_seen_initial_states(num_samples)
                u = torch.rand(num_samples, device=self._device)

                # Select between replaying seen and unseen initial states.
                if self._config.replay_schedule == "fixed":
                    reset_indices = torch.where(
                        u < self._config.nu, unseen_reset_indices, seen_reset_indices
                    )
                elif self._config.replay_schedule == "proportionate":
                    reset_indices = torch.where(
                        u < proportion_seen, seen_reset_indices, unseen_reset_indices
                    )
                elif self._config.replay_schedule == "midpeak_parabolic":
                    p_unseen = 2 * proportion_seen * (1 - proportion_seen)
                    p_demo = max(0, 0.5 - proportion_seen) * (1 - p_unseen)
                    # p_seen = 1.0 - p_demo - p_unseen

                    mask_unseen = u < p_unseen
                    mask_demo = (u >= p_unseen) & (u < p_unseen + p_demo)
                    mask_seen = u >= p_unseen + p_demo

                    reset_indices = torch.empty(num_samples, dtype=torch.int64, device=self._device)
                    reset_indices[mask_unseen] = unseen_reset_indices[mask_unseen]
                    reset_indices[mask_demo] = torch.randint(self._num_demos, (mask_demo.sum(),), dtype=torch.int64, device=self._device)
                    reset_indices[mask_seen] = seen_reset_indices[mask_seen]
                else:
                    raise ValueError(f"Unsupported replay_schedule: {self._config.replay_schedule!r}.")
    
        # Reset staleness for sampled initial states.
        if self._config.staleness_weight > 0:
            self.initial_state_metadata.staleness[reset_indices.unique()] = 0
        
        return reset_indices
    
    def _sample_seen_initial_states(self, num_samples: int | torch.Tensor) -> torch.Tensor:
        """Sample seen initial-state indices using the current sampling distribution."""
        mask = self.initial_state_metadata.seen_mask
        score_weights = torch.zeros(self._num_initial_states, device=self._device)
        score_weights[mask] = self._score_transform(
            self._config.score_transform, self._config.score_temperature, self.initial_state_metadata.scores[mask]
        )
        weights = score_weights
        
        if self._config.staleness_weight > 0:
            staleness_weights = torch.zeros(self._num_initial_states, device=self._device)
            staleness_weights[mask] = self._score_transform(
                self._config.staleness_transform, self._config.staleness_temperature, self.initial_state_metadata.staleness[mask]
            )

            def _normalize(weights: torch.Tensor) -> torch.Tensor:
                z = weights.sum()
                return weights if z == 0 else weights / z

            weights = (
                (1 - self._config.staleness_weight) * _normalize(score_weights)
                + self._config.staleness_weight * _normalize(staleness_weights)
            )
        
        seen_reset_indices = torch.multinomial(weights, num_samples, replacement=True)
        return seen_reset_indices

    def _score_transform(
        self,
        transform: str,
        temperature: float,
        scores: torch.Tensor,
    ) -> torch.Tensor:
        """Transform scores into sampling weights."""
        if transform == "constant":
            # basically equivalent to no curriculum
            weights = torch.ones_like(scores)
        elif transform == "identity":
            # note: not robust to score scale
            return scores
        elif transform == "rank":
            # this did the best in the PLR paper. My intuition here is that the distance between scores does not mean a whole lot and is too noisy.
            # Preferences/rankings work better here then. In addition to being robust to score scale (sort of like median)
            temp = torch.argsort(scores, dim=0, descending=True)
            ranks = torch.empty_like(temp)
            ranks[temp] = torch.arange(len(temp), device=ranks.device) + 1
            weights = 1 / ranks ** (1.0 / temperature)
        elif transform == "rankmin":
            # same as rank but equal ranking for the same scores
            def rankmin(x):
                # rankmin returns equal ranking for same value scores
                u, inv, counts = torch.unique(x, return_inverse=True, return_counts=True)
                csum = torch.zeros_like(counts)
                csum[1:] = counts[:-1].cumsum(dim=0)
                return csum[inv]

            ranks = len(scores) - (rankmin(scores)) + 1
            weights = (1 / ranks) ** (1 / temperature)
        elif transform == "power":
            eps = 0 if self._config.staleness_weight > 0 else 1e-3
            weights = (scores + eps) ** (1.0 / temperature)
        elif transform == "softmax":
            weights = torch.exp(scores / temperature)

        return weights

    def _sample_unseen_initial_states(self, num_samples: int | torch.Tensor) -> torch.Tensor:
        """Sample previously unseen initial-state indices uniformly."""
        mask = ~self.initial_state_metadata.seen_mask
        weights = mask.float()
        unseen_reset_indices = torch.multinomial(weights, num_samples, replacement=True)
        return unseen_reset_indices


def _where(condition: torch.Tensor, dynamic_timeout: torch.Tensor, truncations: Tensor) -> Tensor:
    if isinstance(truncations, torch.Tensor):
        return torch.where(condition, dynamic_timeout, truncations)
    elif isinstance(truncations, np.ndarray):
        return np.where(to_numpy(condition, copy=False), to_numpy(dynamic_timeout, copy=False), truncations)
    elif isinstance(truncations, jax.Array):
        return jnp.where(torch_to_jax(condition), torch_to_jax(dynamic_timeout), truncations)
    else:
        raise TypeError(f"Unsupported tensor type: {type(truncations)!r}")


class ReverseForwardCurriculum(Curriculum):
    """Coordinates reverse-forward curriculum learning for vectorized environments.

    This class serves as the orchestration layer between the vectorized environment
    and the reverse and forward curriculum strategies. It tracks per-environment
    metadata (e.g., episode length, reset data indices, and curriculum assignment),
    converts environment events into per-reset-data statistics, and forwards those
    statistics to the appropriate curriculum strategy.

    Attributes:
        num_envs: Number of parallel environments.
        dataset: Dataset containing demonstrations and initial states used by the
            reverse and forward curricula.
        config: Configuration for reverse-forward curriculum learning.
    """

    def __init__(
        self,
        num_envs: int,
        dataset: CurriculumDataset,
        config: ReverseForwardCurriculumConfig,
    ):
        super().__init__(num_envs, config)
        self._reverse_config = config.reverse
        self._forward_config = config.forward
        self._device = torch.device(
            config.device_type
            if config.device_type.startswith("cuda") and ":" in config.device_type
            else ("cuda:0" if config.device_type.startswith("cuda") else "cpu")
        )

        # Reverse/Forward Curriculum
        self._num_demo_states, self._num_initial_states = 0, 0
        demo_metadata, initial_state_metadata = None, None
        if not self._config.forward_only:
            if dataset.num_demos == 0:
                raise ValueError(
                    "Reverse curriculum requires the dataset to contain at least one demonstration."
                )
            self._reverse = ReverseCurriculumStrategy(
                num_envs=num_envs,
                dataset=dataset,
                config=config.reverse,
                device_type=config.device_type,
                verbose=config.verbose,
                start_forward_early=config.start_forward_early,
            )
            self._max_demo_num_states = self._reverse._max_demo_num_states
            self._num_demo_states = self._reverse._num_demo_states
            demo_metadata = self._reverse.demo_metadata
        if not self._config.reverse_only:
            if dataset.num_initial_states == 0:
                raise ValueError(
                    "Forward curriculum requires the dataset to contain at least one initial state."
                )
            self._forward = ForwardCurriculumStrategy(
                num_envs=num_envs,
                dataset=dataset,
                config=config.forward,
                device_type=config.device_type,
                verbose=config.verbose,
            )
            self._num_initial_states = self._forward._num_initial_states
            initial_state_metadata = self._forward.initial_state_metadata
        
        # Construct Metadata
        self._env_indices = torch.arange(num_envs, device=self._device)  # cache for sample()
        self._metadata = ReverseForwardCurriculumMetadata(
            demos=demo_metadata,
            initial_states=initial_state_metadata,
            envs=EnvMetadata(
                episode_lengths=torch.zeros(num_envs, dtype=torch.int64, device=self._device),
                reset_data_indices=torch.zeros(num_envs, dtype=torch.int64, device=self._device),
                forward_curriculum_mask=torch.zeros(num_envs, dtype=torch.bool, device=self._device),
                # Reverse curriculum metadata
                start_steps=torch.zeros(num_envs, dtype=torch.int64, device=self._device),
                demo_traj_lengths=torch.zeros(num_envs, dtype=torch.int64, device=self._device),
            )
        )
    
    @property
    def metadata(self) -> ReverseForwardCurriculumMetadata:
        return self._metadata

    def update_on_step(
        self,
        observations: Tensor,
        rewards: Tensor,
        terminations: Tensor,
        truncations: Tensor,
        infos: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Update the reverse and forward curricula using the latest environment step."""
        if infos.get("success") is None:
            raise ValueError(
                "RFCL requires a per-environment boolean infos['success'] at every step. "
                "Define a success condition for your task."
            )

        dones = None
        success_once = to_torch(infos["episode"]["success_once"], copy=False)
        self.metadata.envs.episode_lengths += 1

        # Reverse Curriculum
        if not self._config.forward_only and not self.metadata.reverse_curriculum_done:
            reverse_curriculum_mask = ~self.metadata.envs.forward_curriculum_mask

            # Handle per-demo timelimit
            ratio = self._reverse_config.demo_horizon_to_max_steps_ratio
            if ratio > 0:
                dynamic_timelimit = 16 + (self.metadata.envs.demo_traj_lengths - self.metadata.envs.start_steps) // ratio
                dynamic_timeout = self.metadata.envs.episode_lengths >= dynamic_timelimit
                truncations = _where(reverse_curriculum_mask, dynamic_timeout, truncations)

            dones = to_torch(terminations | truncations, copy=False)
            reverse_curriculum_dones = dones & reverse_curriculum_mask
            if reverse_curriculum_dones.any():
                reverse_curriculum_successes = reverse_curriculum_dones & success_once
                dones_reset_indices = self.metadata.envs.reset_data_indices[reverse_curriculum_dones]
                successes_reset_indices = self.metadata.envs.reset_data_indices[reverse_curriculum_successes]
                self._reverse.update(
                    episode_count=torch.bincount(dones_reset_indices, minlength=self._num_demo_states),
                    success_count=torch.bincount(successes_reset_indices, minlength=self._num_demo_states),
                )
                solved_frac = self.metadata.demos.solved.float().mean()
                self.metadata.reverse_curriculum_done = solved_frac > 0.9
        
        # Forward Curriculum
        forward_curriculum_active = self.metadata.envs.forward_curriculum_mask.any()
        if not self._config.reverse_only and forward_curriculum_active:
            dones = to_torch(terminations | truncations, copy=False) if dones is None else dones
            forward_curriculum_dones = dones & self.metadata.envs.forward_curriculum_mask
            if forward_curriculum_dones.any():
                forward_curriculum_successes = forward_curriculum_dones & success_once
                dones_reset_indices = self.metadata.envs.reset_data_indices[forward_curriculum_dones]
                successes_reset_indices = self.metadata.envs.reset_data_indices[forward_curriculum_successes]
            
                def _global_to_local(indices: torch.Tensor) -> torch.Tensor:
                    """Convert global reset-data indices to strategy-local indices."""
                    return indices - self._num_demo_states
                
                self._forward.update(
                    episode_count=torch.bincount(_global_to_local(dones_reset_indices), minlength=self._num_initial_states),
                    success_count=torch.bincount(_global_to_local(successes_reset_indices), minlength=self._num_initial_states),
                )

        return observations, rewards, terminations, truncations, infos

    def sample(self, reset_env_indices: torch.Tensor) -> torch.Tensor:
        """Sample indices into the cached reset data according to the current curriculum."""
        num_env_resets = reset_env_indices.numel()

        # Determine number of reverse/forward resets
        num_reverse_resets = 0
        if not self._config.forward_only:
            if self._config.reverse_only:
                num_reverse_resets = num_env_resets
            else:
                if not self.metadata.reverse_curriculum_done:
                    if self._config.start_forward_early:
                        p_reverse = 1 - self.metadata.demos.solved.float().mean()
                    else:
                        p_reverse = 1 - self.metadata.demos.solved.all().float()
                    num_reverse_resets = int(num_env_resets * p_reverse)
        num_forward_resets = num_env_resets - num_reverse_resets

        # Convert strategy-local samples to global reset-data indices.
        reset_data_indices = torch.empty(num_env_resets, dtype=torch.int64, device=self._device)
        if num_reverse_resets > 0:
            demo_indices, start_steps = self._reverse.sample(num_reverse_resets)
            reset_data_indices[:num_reverse_resets] = (
                demo_indices * self._max_demo_num_states + start_steps
            )
        if num_forward_resets > 0:
            initial_state_indices = self._forward.sample(num_forward_resets)

            def _local_to_global(indices: torch.Tensor) -> torch.Tensor:
                """Convert strategy-local indices to global reset-data indices."""
                return indices + self._num_demo_states
            
            reset_data_indices[num_reverse_resets:] = _local_to_global(initial_state_indices)
        
        # Update environment metadata
        if num_reverse_resets > 0:
            reverse_env_indices = reset_env_indices[:num_reverse_resets]
            self.metadata.envs.start_steps[reverse_env_indices] = start_steps
            self.metadata.envs.demo_traj_lengths[reverse_env_indices] = self._reverse._demo_traj_lengths[demo_indices]
        self.metadata.envs.episode_lengths[reset_env_indices] = 0
        self.metadata.envs.reset_data_indices[reset_env_indices] = reset_data_indices
        self.metadata.envs.forward_curriculum_mask[reset_env_indices] = (
            self._env_indices[:num_env_resets] >= num_reverse_resets
        )

        return reset_data_indices
