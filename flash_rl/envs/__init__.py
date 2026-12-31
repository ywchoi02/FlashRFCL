from gymnasium.vector import VectorEnv
from omegaconf import DictConfig

from flash_rl.curricula import create_curriculum
from flash_rl.data import create_curriculum_dataset
from flash_rl.envs.callbacks import create_callbacks
from flash_rl.types import NDArray


def create_envs(
    env_config: DictConfig,
) -> tuple[
    VectorEnv[NDArray, NDArray, NDArray],
    VectorEnv[NDArray, NDArray, NDArray],
    VectorEnv[NDArray, NDArray, NDArray],
]:
    if env_config.env_type == "maniskill":
        assert env_config.rescale_action is None, "Unused hyperparameter in ManiSkill."
        assert env_config.max_episode_steps is None, "Unused hyperparameter in ManiSkill."
    elif env_config.env_type == "mujoco_playground":
        assert env_config.rescale_action is None, "Unused hyperparameter in Mujoco Playground."
        assert "use_domain_randomization" in env_config
        assert "use_push_randomization" in env_config
    else:
        raise NotImplementedError

    train_env = create_gpu_vec_env(
        env_type=env_config.env_type,
        env_config=env_config.train,
        curriculum_config=env_config.curriculum,
        callback_config=env_config.callbacks,
    )
    eval_env = create_gpu_vec_env(
        env_type=env_config.env_type,
        env_config=env_config.eval,
    )
    record_env = create_gpu_vec_env(
        env_type=env_config.env_type,
        env_config=env_config.record,
    )
    if eval_env is None:
        eval_env = train_env
    if record_env is None:
        record_env = train_env

    return train_env, eval_env, record_env


def create_gpu_vec_env(
    env_type: str,
    env_config: DictConfig,
    curriculum_config: DictConfig | None = None,
    callback_config: DictConfig | None = None,
) -> VectorEnv[NDArray, NDArray, NDArray] | None:
    if env_config.num_envs is None:
        return

    if env_type == "maniskill":
        from flash_rl.envs.maniskill import make_maniskill_env as env_fn
    elif env_type == "mujoco_playground":
        from flash_rl.envs.mujoco_playground import make_mujoco_playground_env as env_fn
    else:
        raise NotImplementedError

    # Curriculum
    curriculum_context = None
    if curriculum_config is not None and curriculum_config.type is not None:
        curriculum_dataset = create_curriculum_dataset(
            env_type=env_type,
            env_fn=env_fn,
            env_config=env_config,
            curriculum_config=curriculum_config,
        )
        curriculum_context = create_curriculum(
            num_envs=env_config.num_envs,
            curriculum_config=curriculum_config,
            dataset=curriculum_dataset,
        )
    
    # Callbacks
    callbacks = None
    if callback_config is not None:
        callbacks = create_callbacks(
            env_type=env_type,
            env_name=env_config.env_name,
            record_episodes=callback_config.record_episodes,
            save_observations=callback_config.save_observations,
            record_metrics=callback_config.record_metrics,
            curriculum_context=curriculum_context,
        )

    return env_fn(
        **env_config,
        callbacks=callbacks,
        curriculum_context=curriculum_context,
    )
