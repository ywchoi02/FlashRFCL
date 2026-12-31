from typing import Any

import torch

    
class StateStatsBuffer:
    def __init__(
        self,
        episode_stats: list[str],
        num_states: int,
        device_type: str,
        max_length: int = 5,
        min_samples: int = 5,
        stats_fill_values: list[float] | None = None,
    ):
        assert "episode_count" in episode_stats, 'episode_count must be in episode_stats (e.g. ["episode_count", "success_count"]).'

        self._episode_stats = episode_stats
        self._num_states = num_states
        self._device = torch.device(
            device_type
            if device_type.startswith("cuda") and ":" in device_type
            else ("cuda:0" if device_type.startswith("cuda") else "cpu")
        )
        self._max_length = max_length
        self._min_samples = min_samples
        # may want to initialize to 1.0 if tracking mean of failure rates for ex
        if stats_fill_values is None:
            stats_fill_values = [0] * len(episode_stats)
        self._stats_fill_values = {
            episode_stat: stats_fill_values[i] for i, episode_stat in enumerate(episode_stats)
        }
        self.reset()
    
    @property
    def num_states(self) -> int:
        return self._num_states

    def _to_tensor(self, value: Any) -> torch.Tensor:
        """Convert a value to a tensor on the buffer device (cloned if already a tensor)."""
        if isinstance(value, torch.Tensor):
            return value.detach().to(self._device, copy=True)
        return torch.tensor(value, device=self._device)

    def reset(self) -> None:
        self._ptr = torch.zeros(self._num_states, dtype=torch.int64, device=self._device)
        self._buffer = {}
        for episode_stat in self._episode_stats:
            self._buffer[episode_stat] = torch.full(
                (self._num_states, self._max_length), self._stats_fill_values[episode_stat], dtype=torch.float32, device=self._device
            )

    def add(self, state_stats: dict[str, torch.Tensor]) -> None:
        add_idxs = torch.nonzero(state_stats["episode_count"], as_tuple=True)[0]
        ptr = self._ptr[add_idxs]
        for episode_stat in self._episode_stats:
            self._buffer[episode_stat][add_idxs, ptr] = self._to_tensor(state_stats[episode_stat][add_idxs])
        self._ptr[add_idxs] = (ptr + 1) % self._max_length

    def get_mean(self, episode_stats: list[str], state_idxs: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if state_idxs is None:
            episode_count_history = self._buffer["episode_count"]
        else:
            episode_count_history = self._buffer["episode_count"][state_idxs]
        episode_count = episode_count_history.sum(-1)
        safe_episode_count = episode_count.clamp(min=1)
        
        means = {}
        for episode_stat in episode_stats:
            if state_idxs is None:
                stat = self._buffer[episode_stat]
            else:
                stat = self._buffer[episode_stat][state_idxs]

            stat_value = stat.sum(-1)
            fill_value = self._stats_fill_values[episode_stat]
            num_fill_samples = (self._min_samples - episode_count).clamp(min=0)

            padded_mean = (stat_value + num_fill_samples * fill_value) / self._min_samples
            empirical_mean = stat_value / safe_episode_count            
            means[episode_stat] = torch.where(
                episode_count < self._min_samples, padded_mean, empirical_mean
            ) 

        return means
