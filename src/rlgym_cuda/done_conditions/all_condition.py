"""Logical-AND composite done condition on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from ..api.contracts import DoneCondition
from ..api.state import BatchedState


class AllCondition(DoneCondition[Any, BatchedState]):
    """Marks arenas done when all child ``DoneCondition``s are satisfied."""

    def __init__(self, *conditions: DoneCondition[Any, BatchedState]) -> None:
        self.conditions: Tuple[DoneCondition[Any, BatchedState], ...] = tuple(conditions)

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset all child done conditions (optionally masked by ``env_mask``)."""
        for condition in self.conditions:
            condition.reset(initial_state, shared_info, env_mask=env_mask)

    def is_done(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        """Return ``bool[N]`` on ``state.device`` indicating arenas where all children are done."""
        if len(self.conditions) == 0:
            return torch.zeros((state.num_envs,), dtype=torch.bool, device=state.device)

        done = self.conditions[0].is_done(state, shared_info).to(dtype=torch.bool)
        for condition in self.conditions[1:]:
            done = done & condition.is_done(state, shared_info).to(dtype=torch.bool)
        return done


__all__ = ["AllCondition"]
