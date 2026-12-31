from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from gymnasium.vector import VectorEnv

from flash_rl.envs.callbacks.base import VectorEnvCallback
from flash_rl.types import Tensor

if TYPE_CHECKING:
    from flash_rl.curricula import CurriculumContext

Converter = Callable[[Any], Any]


def recursive_map(data: Any, leaf_fn: Callable[[Any], Any]) -> Any:
    if isinstance(data, dict):
        return {k: recursive_map(v, leaf_fn) for k, v in data.items()}
    elif isinstance(data, list):
        return [recursive_map(v, leaf_fn) for v in data]
    elif isinstance(data, tuple):
        return tuple(recursive_map(v, leaf_fn) for v in data)
    else:
        return leaf_fn(data)


def _get_converter(
    output_type: Literal["numpy", "jax", "torch"] | None,
) -> Converter | None:
    if output_type is None:
        return None

    if output_type == "numpy":
        from flash_rl.envs.utils import to_numpy as leaf_fn
    elif output_type == "jax":
        from flash_rl.envs.utils import to_jax as leaf_fn
    elif output_type == "torch":
        from flash_rl.envs.utils import to_torch as leaf_fn
    else:
        raise ValueError(f"Unsupported output_type: {output_type!r}")

    # NOTE: Use recursive mapping here instead of tree_to_* to avoid jax.tree.map()
    # overhead on large trees in this hot path.
    return partial(recursive_map, leaf_fn=leaf_fn)


@dataclass(kw_only=True, slots=True)
class StepContext:
    # input
    actions: Tensor | None = None

    # outputs
    observations: Tensor | None = None
    rewards: Tensor | None = None
    terminations: Tensor | None = None
    truncations: Tensor | None = None
    infos: dict[str, Any] | None = None

    # autoreset
    dones: Tensor | None = None
    reset_env_states: Any | None = None
    reset_observations: Tensor | None = None
    
    def as_tuple(
        self,
        converter: Converter | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        assert self.observations is not None, "Missing observations"
        assert self.rewards is not None, "Missing rewards"
        assert self.terminations is not None, "Missing terminations"
        assert self.truncations is not None, "Missing truncations"
        assert self.infos is not None, "Missing infos"

        if converter is None:
            return (
                self.observations,
                self.rewards,
                self.terminations,
                self.truncations,
                self.infos,
            )
    
        return (
            converter(self.observations),
            converter(self.rewards),
            converter(self.terminations),
            converter(self.truncations),
            converter(self.infos),
        )


@dataclass(kw_only=True, slots=True)
class ResetContext:
    # inputs
    seed: int | None = None
    options: dict[str, Any] | None = None

    # outputs
    observations: Tensor | None = None
    infos: dict[str, Any] | None = None

    def as_tuple(
        self,
        converter: Converter | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        assert self.observations is not None, "Missing observations"
        assert self.infos is not None, "Missing infos"
    
        if converter is None:
            return (
                self.observations,
                self.infos,
            )
    
        return (
            converter(self.observations),
            converter(self.infos),
        )


@dataclass(kw_only=True, slots=True)
class AutoResetContext(ResetContext):
    dones: Tensor | None = None
    reset_env_states: Any | None = None
    reset_observations: Tensor | None = None


ResetContextT = TypeVar("ResetContextT", bound=ResetContext)


class BaseVectorEnv(VectorEnv[Tensor, Tensor, Tensor], ABC):
    """Base class for vectorized environments with callback-based episode handling.

    This class extends Gymnasium's ``VectorEnv`` with support for retrieving and
    resetting to backend-specific environment states. This enables callbacks to
    modify the reset distribution during training (e.g., curriculum learning)
    without coupling curriculum logic to a particular simulator backend.

    Callbacks are introduced in addition to wrappers because wrappers compose
    sequentially, whereas operations such as auto-reset must be intercepted within
    the vector environment lifecycle. This allows callbacks to inspect or modify
    environment state before backend-specific operations are performed while still
    exposing the standard ``VectorEnv`` interface.

    Notes:
        - This class assumes the underlying simulator does not perform automatic
        episode resets internally. Completed environments are reset explicitly
        through ``_autoreset()`` following Gymnasium's SAME_STEP autoreset mode.
        - Subclasses must implement the backend-specific ``_step()``, ``_reset()``,
        ``_autoreset()``, as well as any abstract ``BaseVectorEnv`` and ``VectorEnv``
        interface properties and methods (e.g., ``num_envs``, ``render()``, and
        ``close()``).
        - ``get_env_states()`` and ``get_env_observations()`` may optionally be
        implemented by backends that support environment state manipulation.
    """

    def __init__(
        self,
        *,
        env: Any,
        output_type: Literal["numpy", "jax", "torch"] | None = None,
        callbacks: list[VectorEnvCallback] | None = None,
        curriculum_context: CurriculumContext | None = None,
    ):
        self.env = env
        self.converter = _get_converter(output_type)
        self.callbacks = callbacks or []
        self._curriculum_context = curriculum_context

    @property
    @abstractmethod
    def num_envs(self) -> int:
        """Number of environments."""
        ...

    @property
    @abstractmethod
    def device(self) -> Any:
        """Device on which the environment operates."""
        ...

    @cached_property
    def env_indices(self) -> Tensor:
        """Sequential indices from zero to ``num_envs - 1``."""
        raise NotImplementedError

    @property
    def unwrapped(self) -> Any:
        """Underlying unwrapped environment."""
        raise NotImplementedError

    @property
    def env_info(self) -> dict[str, Any]:
        """Optional environment metadata saved with recorded episodes."""
        return {}
    
    @property
    def curriculum_context(self) -> CurriculumContext | None:
        """Return the curriculum context, if any."""
        return self._curriculum_context

    def step(
        self,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Advance all environments by one step.

        The step lifecycle is:

            before_step callbacks
                ↓
            _step()
                ↓
            after_step callbacks
                ↓
            before_reset callbacks (completed environments only)
                ↓
            _autoreset() (completed environments only)
                ↓
            after_reset callbacks (completed environments only)
                ↓
            convert outputs to output_type (optional)

        A ``StepContext`` is created from ``actions`` and passed through the
        step lifecycle. Callbacks may inspect or modify the context before and
        after stepping. In particular, ``after_step`` callbacks may provide custom 
        reset states that are forwarded to ``_autoreset()``.

        Args:
            actions: Batched actions for all environments.

        Returns:
            A Gymnasium-compatible ``(observations, rewards, terminations,
            truncations, infos)`` tuple.
        """
        step_context = StepContext(actions=actions)
        
        for callback in self.callbacks:
            step_context = callback.before_step(self, step_context)
        
        step_context = self._step(step_context)

        for callback in self.callbacks:
            step_context = callback.after_step(self, step_context)

        if step_context.dones is None:
            step_context.dones = step_context.terminations | step_context.truncations

        if (
            step_context.reset_env_states is not None
            or step_context.dones.any()
        ):
            reset_context = self._run_reset_callbacks(
                reset_context=AutoResetContext(
                    options={"env_idx": self.env_indices[step_context.dones]},
                    observations=step_context.observations,
                    infos=step_context.infos,
                    dones=step_context.dones,
                    reset_env_states=step_context.reset_env_states,
                    reset_observations=step_context.reset_observations,
                ),
                reset_fn=self._autoreset,
            )
            step_context.observations = reset_context.observations
            step_context.infos = reset_context.infos

        return step_context.as_tuple(self.converter)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Reset all environments.

        The reset lifecycle is:

            before_reset callbacks
                ↓
            _reset()
                ↓
            after_reset callbacks
                ↓
            convert outputs to output_type (optional)

        A ``ResetContext`` is created from ``seed`` and ``options`` and passed
        through the reset lifecycle. Callbacks may inspect or modify the context
        before and after the backend reset operation.

        Args:
            seed: The environment reset seed.
            options: Additional backend-specific reset options.

        Returns:
            A Gymnasium-compatible ``(observations, infos)`` tuple.
        """
        reset_context = ResetContext(seed=seed, options=options)

        reset_context = self._run_reset_callbacks(
            reset_context=reset_context,
            reset_fn=self._reset,
        )

        return reset_context.as_tuple(self.converter)
    
    def _run_reset_callbacks(
        self,
        reset_context: ResetContextT,
        reset_fn: Callable[[ResetContextT], ResetContextT],
    ) -> ResetContextT:
        """Run ``before_reset`` callbacks, execute ``reset_fn``, and run ``after_reset`` callbacks.

        Args:
            reset_context: The reset context (e.g., ``ResetContext`` or ``AutoResetContext``)
                to pass through the lifecycle.
            reset_fn: The backend function (e.g., ``self._reset`` or ``self._autoreset``)
                to perform the environment reset.

        Returns:
            The context modified by callbacks and ``reset_fn``.
        """
        for callback in self.callbacks:
            reset_context = callback.before_reset(self, reset_context)

        reset_context = reset_fn(reset_context)

        for callback in self.callbacks:
            reset_context = callback.after_reset(self, reset_context)

        return reset_context
    
    def reset_to_env_states(
        self,
        env_mask: Tensor,
        env_states: Any,
        observations: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Reset selected environments to the provided states.

        This is equivalent to starting a new episode for the selected
        environments. An ``AutoResetContext`` is created from ``env_mask``,
        ``env_states``, and ``observations``, then passed through the reset
        lifecycle. This ensures backend-specific reset logic and episode
        bookkeeping remain consistent with normal automatic resets.

        Args:
            env_mask: Boolean mask of shape (num_envs,) indicating which
                environments to reset.
            env_states: Backend-specific environment states to restore.
            observations: Optional observations corresponding to ``env_states``.
                If omitted, observations may be recomputed.

        Returns:
            A Gymnasium-compatible ``(observations, infos)`` tuple for all
            environments, optionally converted to ``output_type``.
        """
        reset_context = self._run_reset_callbacks(
            reset_context=AutoResetContext(
                options={"env_idx": self.env_indices[env_mask]},
                dones=env_mask,
                reset_env_states=env_states,
                reset_observations=observations,
            ),
            reset_fn=self._autoreset,
        )

        return reset_context.as_tuple(self.converter)
    
    def get_env_states(self, env_mask: Tensor | None = None) -> Any:
        """Return backend-specific states for the requested environments.

        Args:
            env_mask: Optional boolean mask of shape (num_envs,) selecting
                environments to query. If None, all environments are selected.

        Returns:
            Batched backend-specific environment states. The leading batch
            dimension corresponds to the selected environments.
        """
        raise NotImplementedError
    
    def get_env_observations(self, env_mask: Tensor | None = None) -> Tensor:
        """Return observations for the requested environments.

        Args:
            env_mask: Optional boolean mask of shape (num_envs,) selecting
                environments to query. If None, all environments are selected.

        Returns:
            Batched observations for the selected environments. The leading
            batch dimension corresponds to the selected environments.
        """
        raise NotImplementedError

    @abstractmethod
    def _step(self, step_context: StepContext) -> StepContext:
        """Perform a backend-specific environment step.

        Implementations should execute one simulation step using
        ``step_context.actions`` and populate step_context with the resulting
        observations, rewards, terminations, truncations, and infos dictionary.

        The returned context will subsequently be passed to ``after_step``
        callbacks and, if any environments are done, to ``_autoreset()``.

        Returns:
            The populated ``StepContext``.
        """
        ...
    
    @abstractmethod
    def _reset(self, reset_context: ResetContext) -> ResetContext:
        """Perform a backend-specific environment reset.

        Implementations should reset all environments using the provided seed and
        options, then populate reset_context with the resulting observations and 
        infos dictionary.

        Returns:
            The populated ``ResetContext``.
        """
        ...

    @abstractmethod
    def _autoreset(self, reset_context: AutoResetContext) -> AutoResetContext:
        """Reset completed environments.

        Implementations should reset all environments indicated by
        ``reset_context.dones``.

        If ``reset_context.reset_env_states`` (and optionally
        ``reset_context.reset_observations``) is provided, implementations should
        reset completed environments to those states instead of performing the
        default environment reset. This enables callbacks to customize episode
        initialization (e.g., reverse curriculum) without modifying the environment
        stepping logic.

        Implementations are responsible for updating ``reset_context`` with any
        observations and infos associated with the next episode, as well as any
        backend-specific state required to begin it.

        Args:
            reset_context: An ``AutoResetContext`` containing done masks, optional
                override states, and initial observations/infos.

        Returns:
            The updated ``AutoResetContext``.
        """
        ...
    
    @abstractmethod
    def render(self) -> Any:
        """Render the environments."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Close the environments and release resources."""
        ...
