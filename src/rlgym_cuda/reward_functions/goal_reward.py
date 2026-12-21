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
        same_team = state.team_ids == state.scoring_team.unsqueeze(1)
        rew = torch.where(same_team, 1.0, -1.0)
        return rew.masked_fill_((state.is_goal == 0).unsqueeze(1), 0.0)


__all__ = ["GoalReward"]
