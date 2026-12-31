from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from omegaconf import DictConfig

if TYPE_CHECKING:
    from flash_rl.curricula.base import Curriculum, CurriculumMetadata
    from flash_rl.data import CurriculumDataset


@dataclass
class CurriculumContext:
    config: DictConfig
    dataset: CurriculumDataset
    curriculum: Curriculum | None

    @property
    def metadata(self) -> CurriculumMetadata | None:
        return None if self.curriculum is None else self.curriculum.metadata


def create_curriculum(
    num_envs: int,
    curriculum_config: DictConfig,
    dataset: CurriculumDataset,
) -> CurriculumContext:
    """Creates a curriculum from the configured curriculum type."""
    if curriculum_config.type == "rlpd":
        curriculum = None
    elif curriculum_config.type == "rfcl":
        from flash_rl.curricula.rfcl import ReverseForwardCurriculum

        curriculum = ReverseForwardCurriculum(
            num_envs=num_envs,
            dataset=dataset,
            config=curriculum_config.rfcl,
        )
    else:
        raise ValueError(f"Unsupported curriculum: {curriculum_config.type!r}.")
    
    return CurriculumContext(
        config=curriculum_config,
        dataset=dataset,
        curriculum=curriculum,
    )
