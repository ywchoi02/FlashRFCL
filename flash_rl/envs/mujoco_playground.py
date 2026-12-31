from __future__ import annotations

from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.wrappers.training import EpisodeWrapper, VmapWrapper
from gymnasium.vector.utils import batch_space
from mujoco_playground import registry

from flash_rl.envs.utils import tree_index
from flash_rl.envs.vector_env import (
    AutoResetContext,
    BaseVectorEnv,
    ResetContext,
    StepContext,
)

if TYPE_CHECKING:
    from mujoco.mjx import Data
    from mujoco_playground._src.mjx_env import MjxEnv, State

    from flash_rl.envs.callbacks.base import VectorEnvCallback
    from flash_rl.types import NDArray, Tensor

jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")  # type: ignore
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)  # type: ignore
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)  # type: ignore

MUJOCO_PLAYGROUND_HUMANOID_ENVS = [
    "G1JoystickRoughTerrain",
    "G1JoystickFlatTerrain",
    "T1JoystickRoughTerrain",
    "T1JoystickFlatTerrain",
]


class MujocoPlaygroundEnv(BaseVectorEnv):
    """
    Gymnasium "SyncVectorEnv" implementation for MujocoPlayground environments.

    As all jax-based env does, MujocoPlayground does not internally store the 'state' of the env.

    Args:
        env: The environment created via mujoco_playground.registry.load(), and after wrappers are applied.
        num_envs (int): The number of parallel environments. This is only used if the env argument is a string
        seed (int): Seed for PRNGKey.
        render_height (int): Render resolution. Currently works only when `num_envs=1`.
        render_width (int)
    """

    def __init__(
        self,
        env: MjxEnv,
        num_envs: int = 1,
        seed: int = 0,
        render_height: int = 240,
        render_width: int = 320,
        output_type: Literal["numpy", "jax", "torch"] | None = None,
        callbacks: list[VectorEnvCallback] | None = None,
        curriculum_context: CurriculumContext | None = None,
    ):
        super().__init__(
            env=env,
            output_type=output_type,
            callbacks=callbacks,
            curriculum_context=curriculum_context,
        )

        self._num_envs = num_envs
        self.rng = jax.random.PRNGKey(seed)
        self.render_height = render_height
        self.render_width = render_width
        self.state = None
        self.observation_type = None

        # Get observation/action spaces
        # - Obs range: Unknown (setting to [0, 0] since we only need the shape and dtype)
        # - Action range: [-1, 1] (https://github.com/google-deepmind/mujoco_playground/issues/19)
        if isinstance(self.env.unwrapped.observation_size, dict):
            # Env will treat privileged state as the observation,
            # but will give 'actual' observation size in the info.
            self.asymmetric_obs = True
            self.obs_size = self.env.observation_size["state"]
            priv_obs_size = self.env.observation_size["privileged_state"]
            self.single_observation_space = gym.spaces.Box(low=0.0, high=0.0, shape=priv_obs_size, dtype=np.float32)
            self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        else:
            self.asymmetric_obs = False
            self.obs_size = self.env.observation_size
            self.single_observation_space = gym.spaces.Box(low=0.0, high=0.0, shape=self.obs_size, dtype=np.float32)
            self.observation_space = batch_space(self.single_observation_space, self.num_envs)

        action_size = (self.env.action_size,)
        self.single_action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=action_size, dtype=np.float32)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

        # Metadata (hard-coded to SAME_STEP mode)
        self.metadata = {}
        self.metadata.update(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        
    @property
    def num_envs(self) -> int:
        return self._num_envs
    
    @property
    def device(self) -> jax.Device:
        assert self.state is not None
        return self.state.done.device
    
    @cached_property
    def env_indices(self) -> jnp.ndarray:
        return jnp.arange(self.num_envs, device=self.device)

    @property
    def unwrapped(self) -> MjxEnv:
        return self.env.unwrapped

    @partial(jax.jit, static_argnums=0)
    def _jax_step(self, state: State, action: jnp.ndarray) -> State:
        if "steps" in state.info:
            steps = state.info["steps"]
            steps = jnp.where(state.done, jnp.zeros_like(steps), steps)
            state.info.update(steps=steps)
        state = state.replace(done=jnp.zeros_like(state.done))
        state = self.env.step(state, action)
        return state
    
    def _step(self, step_context: StepContext) -> StepContext:
        self.state = self._jax_step(self.state, step_context.actions)

        observations, rewards, terminations, truncations, infos = self.extract_step_data(self.state)
        step_context.observations = observations
        step_context.rewards = rewards
        step_context.terminations = terminations
        step_context.truncations = truncations
        step_context.infos = infos
        step_context.dones = self.state.done.astype(bool)

        return step_context

    @partial(jax.jit, static_argnums=0)
    def _jax_reset(self, rng: jnp.ndarray) -> State:
        state = self.env.reset(rng)
        state.info["first_data"] = state.data
        state.info["first_obs"] = state.obs
        return state

    def _reset(self, reset_context: ResetContext) -> ResetContext:
        self.rng, reset_rng = jax.random.split(self.rng, 2)
        reset_rngs = jax.random.split(reset_rng, self.num_envs)

        self.state = self._jax_reset(reset_rngs)

        observations, _, _, _, infos = self.extract_step_data(self.state)
        reset_context.observations = observations
        reset_context.infos = infos

        return reset_context
    
    @partial(jax.jit, static_argnums=0)
    def _jax_autoreset(self, state: State) -> State:
        def where_done(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
            done = state.done
            if done.shape:
                done = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1))
            return jnp.where(done, x, y)

        # Save final observation by simple copy
        state.info["final_obs"] = state.obs

        data = jax.tree.map(where_done, state.info["first_data"], state.data)
        obs = jax.tree.map(where_done, state.info["first_obs"], state.obs)
        return state.replace(data=data, obs=obs)

    def _autoreset(self, reset_context: AutoResetContext) -> AutoResetContext:
        if reset_context.reset_env_states is not None:
            # Get observation type.
            if self.observation_type is None:
                reference_obs = self.state.info["first_obs"]
                reset_obs_dim = reset_context.reset_observations.shape[-1]
                if reset_obs_dim == reference_obs["state"].shape[-1]:
                    assert not self.asymmetric_obs
                    self.observation_type = "state"
                else:
                    assert self.asymmetric_obs
                    assert reset_obs_dim == reference_obs["privileged_state"].shape[-1]
                    self.observation_type = "privileged_state"

            # Replace with the data and observations sampled according to the curriculum.
            self.state.info["first_data"] = reset_context.reset_env_states
            self.state.info["first_obs"][self.observation_type] = reset_context.reset_observations

        # Perform autoreset at done environments.
        self.state = self._jax_autoreset(self.state)

        # Update the context with observations and infos from the reset state.
        observations, _, _, _, infos = self.extract_step_data(self.state)
        reset_context.observations = observations
        reset_context.infos = infos

        return reset_context

    def extract_step_data(self, state: State) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        """
        Helper function to extract step data from `state`.
        Note: `state.done` counts both terminated and truncated cases.
        """
        observations = state.obs
        rewards = state.reward
        truncations = state.info["truncation"].astype(bool)
        terminations = jnp.logical_and(state.done, jnp.logical_not(truncations))
        infos = {
            **state.info,
            **state.metrics,
            "actor_observation_size": self.obs_size,
        }

        if self.asymmetric_obs:
            observations = observations["privileged_state"]
            if "final_obs" in infos:
                infos["final_obs"] = infos["final_obs"]["privileged_state"]

        return observations, rewards, terminations, truncations, infos  # type: ignore
    
    def get_env_states(self, env_mask: jnp.ndarray | None = None) -> Data:
        env_states = self.state.data
        if env_mask is not None:
            env_states = tree_index(env_states, env_mask)
        return self.converter(env_states)
    
    def get_env_observations(self, env_mask: jnp.ndarray | None = None) -> Tensor:
        observations = self.state.obs
        if self.asymmetric_obs:
            observations = observations["privileged_state"]
        if env_mask is not None:
            observations = tree_index(observations, env_mask)
        return self.converter(observations)
    
    def render(self) -> Any:
        assert self.num_envs == 1
        is_joystick = self.env.unwrapped.__class__.__name__ == "Joystick"
        img = self.env.render(
            trajectory=self.state,
            height=self.render_height,
            width=self.render_width,
            camera="track" if is_joystick else None,
            scene_option=None,
            modify_scene_fns=None,
        )
        return [img]

    def close(self, **kwargs: Any) -> None:
        for callback in self.callbacks:
            callback.close()


def make_mujoco_playground_env(
    env_name: str,
    seed: int,
    num_envs: int,
    max_episode_steps: int,
    use_domain_randomization: bool,
    use_push_randomization: bool,
    height: int = 240,
    width: int = 320,
    output_type: Literal["numpy", "jax", "torch"] | None = None,
    callbacks: list[VectorEnvCallback] | None = None,
    curriculum_context: CurriculumContext | None = None,
    **kwargs: Any,
) -> MujocoPlaygroundEnv:
    cfg = registry.get_default_config(env_name)
    is_humanoid_task = env_name in MUJOCO_PLAYGROUND_HUMANOID_ENVS

    # Randomizations
    if use_domain_randomization:
        raise NotImplementedError
    if is_humanoid_task and not use_push_randomization:
        cfg.push_config.enable = False
        cfg.push_config.magnitude_range = [0.0, 0.0]

    # Raw env
    env = registry.load(env_name, config=cfg)

    # Wrappers (order following `wrap_for_brax_training`: https://tinyurl.com/3az279ww)
    env = VmapWrapper(env)
    if max_episode_steps is not None:
        env = EpisodeWrapper(env, max_episode_steps, action_repeat=1)

    # MjxEnv-to-Gymnasium wrapper
    vec_env = MujocoPlaygroundEnv(
        env=env,
        num_envs=num_envs,
        seed=seed,
        render_height=height,
        render_width=width,
        output_type=output_type,
        callbacks=callbacks,
        curriculum_context=curriculum_context,
    )

    return vec_env
