"""Goal reward function on GPU."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState


class GoalReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Gives ``+1.0`` to the scoring team, ``-1.0`` to the conceding team, ``0.0`` otherwise."""

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        scored = state.is_goal.to(dtype=torch.bool).unsqueeze(1)
        same_team = state.team_ids == state.scoring_team.unsqueeze(1)
        ones = torch.ones_like(same_team, dtype=torch.float32)
        neg_ones = -ones
        zeros = torch.zeros_like(ones)
        return torch.where(scored, torch.where(same_team, ones, neg_ones), zeros)


__all__ = ["GoalReward"]
