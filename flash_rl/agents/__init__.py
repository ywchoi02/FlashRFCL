from typing import Any

import gymnasium as gym
from omegaconf import OmegaConf, DictConfig

from flash_rl.agents.base_agent import BaseAgent
from flash_rl.curricula import CurriculumContext
from flash_rl.types import NDArray


def create_agent(
    observation_space: gym.spaces.Space[NDArray],
    action_space: gym.spaces.Space[NDArray],
    env_info: dict[str, Any],
    cfg: DictConfig,
    curriculum_context: CurriculumContext | None = None,
) -> BaseAgent[Any]:
    cfg_dict = OmegaConf.to_container(cfg, throw_on_missing=True, resolve=True)
    if not isinstance(cfg_dict, dict):
        raise ValueError("cfg must be a dictionary")
    cfg_dict = {str(k): v for k, v in cfg_dict.items()}
    agent_type = cfg_dict.pop("agent_type")

    agent: BaseAgent[Any]

    # sanity check
    if agent_type == "random":
        from flash_rl.agents.random_agent import RandomAgent

        agent = RandomAgent(observation_space, action_space, env_info, cfg)
        return agent

    elif agent_type == "flashSAC":
        from flash_rl.agents.flashSAC.agent import (
            FlashSACAgent,
            FlashSACConfig,
        )

        config = FlashSACConfig(**cfg_dict)  # type: ignore
        agent = FlashSACAgent(observation_space, action_space, env_info, config)
    
    elif agent_type == "fastTD3":
        from flash_rl.agents.fastTD3.agent import (
            FastTD3Agent,
            FastTD3Config,
        )

        config = FastTD3Config(**cfg_dict)  # type: ignore
        agent = FastTD3Agent(observation_space, action_space, env_info, config)

    else:
        raise NotImplementedError
    
    agent = _apply_agent_wrappers(
        agent=agent,
        agent_config=cfg,
        curriculum_context=curriculum_context,
    )

    return agent


def _apply_agent_wrappers(
    agent: BaseAgent[Any],
    agent_config: DictConfig,
    curriculum_context: CurriculumContext,
) -> BaseAgent[Any]:
    if curriculum_context is not None:
        curriculum_config = curriculum_context.config
        if curriculum_config.type == "rlpd":
            from flash_rl.agents.wrappers.rlpd_agent import RLPDAgentWrapper

            agent = RLPDAgentWrapper(agent, curriculum_context)
        elif curriculum_config.type == "rfcl":
            from flash_rl.agents.wrappers.rfcl_agent import RFCLAgentWrapper

            agent = RFCLAgentWrapper(agent, curriculum_context)
        else:
            raise ValueError(f"Unsupported curriculum: {curriculum_config.type!r}.")
    
    return agent
