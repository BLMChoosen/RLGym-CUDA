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
        self._inv_max_speed: float = 1.0 / self.max_speed
        self._cached_device: Optional[torch.device] = None
        self._cached_cars_per_env: int = -1
        self._cached_num_envs: int = -1
        self._cached_team_ids: Optional[torch.Tensor] = None
        self._cached_team_ids_version: int = -1
        self._blue_goal: Optional[torch.Tensor] = None
        self._orange_goal: Optional[torch.Tensor] = None
        self._target_goal: Optional[torch.Tensor] = None

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if env_mask is None:
            self._target_goal = None
            self._cached_team_ids = None
            self._cached_team_ids_version = -1
            self._get_target_goal(initial_state)

    def _get_target_goal(self, state: BatchedState) -> torch.Tensor:
        team_ids = state.team_ids
        team_version = int(team_ids._version)
        if (
            self._target_goal is not None
            and self._cached_team_ids is team_ids
            and self._cached_team_ids_version == team_version
        ):
            return self._target_goal

        device = state.device
        if self._cached_device != device or self._blue_goal is None or self._orange_goal is None:
            self._blue_goal = torch.tensor(BLUE_GOAL_BACK, dtype=torch.float32, device=device)
            self._orange_goal = torch.tensor(ORANGE_GOAL_BACK, dtype=torch.float32, device=device)

        is_blue = (team_ids == BLUE_TEAM).unsqueeze(-1)
        if self.own_goal:
            target = torch.where(is_blue, self._blue_goal, self._orange_goal)
        else:
            target = torch.where(is_blue, self._orange_goal, self._blue_goal)

        if state.num_envs > 1 and torch.equal(target, target[0:1].expand_as(target)):
            target = target[0:1].contiguous()

        self._target_goal = target
        self._cached_device = device
        self._cached_cars_per_env = state.cars_per_env
        self._cached_num_envs = state.num_envs
        self._cached_team_ids = team_ids
        self._cached_team_ids_version = team_version
        return target

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        target_goal = self._get_target_goal(state)
        diff = target_goal - state.ball_pos.unsqueeze(1)
        dist_sq = (diff * diff).sum(dim=-1).clamp_min_(1e-16)
        proj_vel = (state.ball_vel.unsqueeze(1) * diff).sum(dim=-1)
        return proj_vel.mul_(torch.rsqrt(dist_sq)).mul_(self._inv_max_speed)


class VelocityPlayerToBallReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards car velocity projected onto the vector toward the ball."""

    def __init__(self, max_speed: float = CAR_MAX_SPEED) -> None:
        if max_speed <= 0.0:
            raise ValueError(f"max_speed must be > 0, got {max_speed}.")
        self.max_speed = float(max_speed)
        self._inv_max_speed: float = 1.0 / self.max_speed

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        diff = state.ball_pos.unsqueeze(1) - state.car_pos
        dist_sq = (diff * diff).sum(dim=-1).clamp_min_(1e-16)
        proj_vel = (state.car_vel * diff).sum(dim=-1)
        return proj_vel.mul_(torch.rsqrt(dist_sq)).mul_(self._inv_max_speed)


__all__ = ["VelocityBallToGoalReward", "VelocityPlayerToBallReward"]
