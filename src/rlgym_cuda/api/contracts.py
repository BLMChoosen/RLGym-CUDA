"""Batched GPU modular contracts mirroring RLGym v2's ``rlgym.api.config``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, List, Optional

import torch

from .typing import (
    ActionSpaceType,
    ActionType,
    AgentID,
    EngineActionType,
    ObsSpaceType,
    ObsType,
    RewardType,
    StateType,
)


class ObsBuilder(Generic[AgentID, ObsType, StateType, ObsSpaceType], ABC):
    """Builds batched GPU observations ``[N, C, obs_dim]`` from :class:`BatchedState`."""

    @abstractmethod
    def get_obs_space(self, agent: AgentID = 0) -> ObsSpaceType:  # type: ignore[assignment]
        """Return the observation space descriptor for ``agent``."""
        raise NotImplementedError

    def reset(
        self,
        initial_state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset any per-arena observation state (optionally masked by ``env_mask``)."""

    @abstractmethod
    def build_obs(self, state: StateType, shared_info: Dict[str, Any]) -> ObsType:
        """Build vectorized observations on GPU for all arenas and cars."""
        raise NotImplementedError


class ActionParser(Generic[AgentID, ActionType, EngineActionType, StateType, ActionSpaceType], ABC):
    """Parses policy actions into ``[N * C, 8]`` ``float32`` engine controls on GPU."""

    @abstractmethod
    def get_action_space(self, agent: AgentID = 0) -> ActionSpaceType:  # type: ignore[assignment]
        """Return the action space descriptor for ``agent``."""
        raise NotImplementedError

    def reset(
        self,
        initial_state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset any per-arena action parser state (optionally masked by ``env_mask``)."""

    @abstractmethod
    def parse_actions(
        self,
        actions: ActionType,
        state: StateType,
        shared_info: Dict[str, Any],
    ) -> EngineActionType:
        """Convert agent actions into engine control tensors ``[N * C, 8]`` on GPU."""
        raise NotImplementedError


class RewardFunction(Generic[AgentID, StateType, RewardType], ABC):
    """Computes batched GPU rewards ``[N, C]`` ``float32`` from :class:`BatchedState`."""

    def reset(
        self,
        initial_state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset any stateful reward buffers (optionally masked by ``env_mask``)."""

    @abstractmethod
    def get_rewards(
        self,
        state: StateType,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> RewardType:
        """Compute per-arena, per-car rewards ``[N, C]`` on GPU."""
        raise NotImplementedError


class DoneCondition(Generic[AgentID, StateType], ABC):
    """Evaluates per-arena termination or truncation flags ``[N]`` ``bool`` on GPU."""

    def reset(
        self,
        initial_state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset any stateful counters (optionally masked by ``env_mask``)."""

    @abstractmethod
    def is_done(self, state: StateType, shared_info: Dict[str, Any]) -> torch.Tensor:
        """Return ``[N]`` ``torch.bool`` tensor on GPU indicating finished arenas."""
        raise NotImplementedError


class StateMutator(Generic[StateType], ABC):
    """Mutates initial physics state on GPU during reset or masked reset."""

    requires_custom_reset: bool = True

    @abstractmethod
    def apply(
        self,
        engine: Any,
        state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Apply state mutations via ``engine.set_*_state`` (optionally for ``env_mask``)."""
        raise NotImplementedError


class SharedInfoProvider(Generic[AgentID, StateType], ABC):
    """Manages shared cross-component buffers/metadata across ``step`` and ``reset``."""

    @abstractmethod
    def create(self, shared_info: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize or reset the ``shared_info`` dictionary before state creation."""
        raise NotImplementedError

    @abstractmethod
    def set_state(
        self,
        initial_state: StateType,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Update ``shared_info`` after full or masked state initialization."""
        raise NotImplementedError

    @abstractmethod
    def step(self, state: StateType, shared_info: Dict[str, Any]) -> Dict[str, Any]:
        """Update ``shared_info`` after each simulation step."""
        raise NotImplementedError


class TransitionEngine(Generic[AgentID, StateType, EngineActionType], ABC):
    """Abstract batched GPU physics transition engine."""

    @property
    @abstractmethod
    def num_envs(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def cars_per_env(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def total_cars(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def agents(self) -> List[AgentID]:
        raise NotImplementedError

    @property
    @abstractmethod
    def state(self) -> StateType:
        raise NotImplementedError

    @property
    @abstractmethod
    def device(self) -> torch.device:
        raise NotImplementedError

    @property
    @abstractmethod
    def tick_skip(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def step(self, actions: EngineActionType, shared_info: Dict[str, Any]) -> StateType:
        raise NotImplementedError

    @abstractmethod
    def reset(self, shared_info: Dict[str, Any]) -> StateType:
        raise NotImplementedError

    @abstractmethod
    def reset_masked(self, env_mask: torch.Tensor, shared_info: Dict[str, Any]) -> StateType:
        raise NotImplementedError

    @abstractmethod
    def set_ball_state(
        self,
        state: Any,
        env_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_car_state(
        self,
        state: Any,
        car_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_pad_state(
        self,
        pad_is_active: Optional[Any] = None,
        pad_cooldown: Optional[Any] = None,
        env_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class Renderer(Generic[StateType], ABC):
    """Optional renderer for visualizing a batched state."""

    @abstractmethod
    def render(self, state: StateType, shared_info: Dict[str, Any]) -> Any:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


__all__ = [
    "ActionParser",
    "DoneCondition",
    "ObsBuilder",
    "Renderer",
    "RewardFunction",
    "SharedInfoProvider",
    "StateMutator",
    "TransitionEngine",
]
