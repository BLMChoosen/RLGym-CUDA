"""Generic typing variables and GPU tensor type aliases for RLGym-CUDA."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Union

import torch
from rlgym.api.typing import (
    ActionSpaceType,
    ActionType,
    AgentID,
    EngineActionType,
    ObsSpaceType,
    ObsType,
    RewardType,
    StateType,
)

Tensor = torch.Tensor
SpaceType = Union[Tuple[str, Tuple[int, ...]], Tuple[str, int]]
SharedInfo = Dict[str, Any]

__all__ = [
    "ActionSpaceType",
    "ActionType",
    "AgentID",
    "EngineActionType",
    "ObsSpaceType",
    "ObsType",
    "RewardType",
    "SharedInfo",
    "SpaceType",
    "StateType",
    "Tensor",
]
