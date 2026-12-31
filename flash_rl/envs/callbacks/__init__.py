from flash_rl.curricula import CurriculumContext
from flash_rl.envs.callbacks.base import VectorEnvCallback


def create_callbacks(
    *,
    env_type: str,
    env_name: str,
    record_episodes: bool = False,
    save_observations: bool = True,
    record_metrics: bool = False,
    curriculum_context: CurriculumContext | None = None,
) -> list[VectorEnvCallback]:
    callbacks: list[VectorEnvCallback] = []

    if record_episodes:
        from flash_rl.envs.callbacks.record_episodes import RecordEpisodeCallback

        callbacks.append(
            RecordEpisodeCallback(
                output_dir=f"demos/{env_name}/rl",
                save_observations=save_observations,
                source_type="rl",
            )
        )
        # Record episodes from the default reset distribution, without the curriculum.
        return callbacks

    if record_metrics:
        from flash_rl.envs.callbacks.record_metrics import RecordMetricsCallback

        callbacks.append(RecordMetricsCallback(env_type=env_type, env_name=env_name))

    if curriculum_context is not None and curriculum_context.curriculum is not None:
        from flash_rl.envs.callbacks.curriculum import CurriculumCallback

        callbacks.append(CurriculumCallback())

    return callbacks
