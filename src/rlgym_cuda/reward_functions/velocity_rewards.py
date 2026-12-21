"""Velocity-based reward functions on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState
from ..common_values import (
    BALL_MAX_SPEED,
    BLUE_GOAL_BACK,
    BLUE_TEAM,
    CAR_MAX_SPEED,
    ORANGE_GOAL_BACK,
)


class VelocityBallToGoalReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards ball velocity projected onto the vector toward the target goal."""

    def __init__(
        self,
        own_goal: bool = False,
        max_speed: float = BALL_MAX_SPEED,
    ) -> None:
        if max_speed <= 0.0:
            raise ValueError(f"max_speed must be > 0, got {max_speed}.")
        self.own_goal = bool(own_goal)
        self.max_speed = float(max_speed)
        self._cached_device: Optional[torch.device] = None
        self._blue_goal: Optional[torch.Tensor] = None
        self._orange_goal: Optional[torch.Tensor] = None

    def _get_goals(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cached_device != device or self._blue_goal is None or self._orange_goal is None:
            self._blue_goal = torch.tensor(BLUE_GOAL_BACK, dtype=torch.float32, device=device)
            self._orange_goal = torch.tensor(ORANGE_GOAL_BACK, dtype=torch.float32, device=device)
            self._cached_device = device
        return self._blue_goal, self._orange_goal

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        blue_goal, orange_goal = self._get_goals(state.device)
        is_blue = (state.team_ids == BLUE_TEAM).unsqueeze(-1)
        if self.own_goal:
            target_goal = torch.where(is_blue, blue_goal, orange_goal)
        else:
            target_goal = torch.where(is_blue, orange_goal, blue_goal)

        diff = target_goal - state.ball_pos.unsqueeze(1)
        dir_to_goal = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        proj_vel = (state.ball_vel.unsqueeze(1) * dir_to_goal).sum(dim=-1)
        return proj_vel / self.max_speed


class VelocityPlayerToBallReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards car velocity projected onto the vector toward the ball."""

    def __init__(self, max_speed: float = CAR_MAX_SPEED) -> None:
        if max_speed <= 0.0:
            raise ValueError(f"max_speed must be > 0, got {max_speed}.")
        self.max_speed = float(max_speed)

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        diff = state.ball_pos.unsqueeze(1) - state.car_pos
        dir_to_ball = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        proj_vel = (state.car_vel * dir_to_ball).sum(dim=-1)
        return proj_vel / self.max_speed


__all__ = ["VelocityBallToGoalReward", "VelocityPlayerToBallReward"]
