from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flash_rl.envs.vector_env import (
        BaseVectorEnv,
        ResetContext,
        StepContext,
    )


class VectorEnvCallback(ABC):
    """Interface for plugins that extend :class:`BaseVectorEnv` behavior.

    Callbacks receive lifecycle events and context objects from the vector
    environment, allowing additional functionality to be composed without
    changing the environment implementation.
    """
    def before_step(
        self,
        envs: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        return step_context

    def after_step(
        self,
        envs: BaseVectorEnv,
        step_context: StepContext,
    ) -> StepContext:
        return step_context

    def before_reset(
        self,
        envs: BaseVectorEnv,
        reset_context: ResetContext,
    ) -> ResetContext:
        return reset_context

    def after_reset(
        self,
        envs: BaseVectorEnv,
        reset_context: ResetContext,
    ) -> ResetContext:
        return reset_context

    def close(self) -> None:
        """Release any resources held by the callback."""
