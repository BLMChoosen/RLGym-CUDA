"""Goal-scored done condition on GPU."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..api.contracts import DoneCondition
from ..api.state import BatchedState


class GoalCondition(DoneCondition[Any, BatchedState]):
    """Marks arenas done when a goal has been scored."""

    def is_done(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        return state.is_goal.to(dtype=torch.bool)


__all__ = ["GoalCondition"]
