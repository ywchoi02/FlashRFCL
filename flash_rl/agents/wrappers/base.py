from typing import Any, Generic, MutableMapping, TypeVar

from flash_rl.agents.base_agent import BaseAgent
from flash_rl.types import Tensor

Config = TypeVar("Config")


class BaseAgentWrapper(BaseAgent[Config], Generic[Config]):
    def __init__(
        self,
        agent: BaseAgent[Config],
    ):
        super().__init__(
            agent.observation_space, 
            agent.action_space, 
            agent._env_info,
            agent.cfg
        )
        self.agent = agent

    def __getattr__(self, name):
        if name == "agent":
            raise AttributeError
        return getattr(self.agent, name)
    
    def sample_actions(
        self,
        interaction_step: int,
        prev_transition: MutableMapping[str, Tensor],
        training: bool,
    ) -> Tensor:
        return self.agent.sample_actions(
            interaction_step, 
            prev_transition, 
            training,
        )

    def process_transition(self, transition: MutableMapping[str, Tensor]) -> None:
        return self.agent.process_transition(transition)

    def can_start_training(self) -> bool:
        return self.agent.can_start_training()
    
    def _construct_batch(self) -> dict[str, Tensor]:
        return self.agent._construct_batch()

    def _update(self, batch) -> dict[str, Any]:
        return self.agent._update(batch)

    def save(self, path: str) -> None:
        return self.agent.save(path)

    def save_replay_buffer(self, path: str) -> None:
        return self.agent.save_replay_buffer(path)

    def load(self, path: str) -> None:
        return self.agent.load(path)

    def load_replay_buffer(self, path: str) -> None:
        return self.agent.load_replay_buffer(path)

    def get_metrics(self) -> dict[str, Any]:
        return self.agent.get_metrics()
