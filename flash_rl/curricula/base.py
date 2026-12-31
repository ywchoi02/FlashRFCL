from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import torch

from flash_rl.types import Tensor

Config = TypeVar("Config")


@dataclass
class CurriculumMetadata:
    """Base class for curriculum-specific metadata."""
    ...


class Curriculum(ABC, Generic[Config]):
    """Abstract base class for curricula compatible with the Gymnasium vectorized API."""

    def __init__(
        self,
        num_envs: int, 
        config: Config | None = None,
    ):
        self._num_envs = num_envs
        self._config = config
    
    @property
    def metadata(self) -> CurriculumMetadata | None:
        return None

    @abstractmethod
    def update_on_step(
        self,
        observations: Tensor,
        rewards: Tensor,
        terminations: Tensor,
        truncations: Tensor,
        infos: dict[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Update the curriculum and optionally modify the batched environment transitions."""
        ...
    
    @abstractmethod
    def sample(self, reset_env_indices: torch.Tensor) -> torch.Tensor:
        """Sample indices of cached reset data according to the curriculum.

        Args:
            reset_env_indices: 1-D tensor containing the indices of environments
                that will be reset.

        Returns:
            A 1-D tensor of indices into the cached reset data, with one
            index for each environment in ``reset_env_indices``.
        """
        ...
