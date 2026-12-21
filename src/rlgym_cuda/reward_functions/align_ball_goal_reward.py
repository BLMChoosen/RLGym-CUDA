"""Ball-goal alignment reward function on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState
from ..common_values import BLUE_GOAL_BACK, BLUE_TEAM, ORANGE_GOAL_BACK


class AlignBallGoalReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards alignment between car-to-ball, ball-to-target-goal, and own-goal-to-car."""

    def __init__(self, defense: float = 1.0, offense: float = 1.0) -> None:
        self.defense = float(defense)
        self.offense = float(offense)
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
        denom = self.defense + self.offense
        if denom == 0.0:
            return torch.zeros(
                (state.num_envs, state.cars_per_env),
                dtype=torch.float32,
                device=state.device,
            )

        blue_goal, orange_goal = self._get_goals(state.device)
        is_blue = (state.team_ids == BLUE_TEAM).unsqueeze(-1)
        target_goal = torch.where(is_blue, orange_goal, blue_goal)
        own_goal = torch.where(is_blue, blue_goal, orange_goal)

        ball_pos = state.ball_pos.unsqueeze(1)
        car_pos = state.car_pos

        car_to_ball_raw = ball_pos - car_pos
        car_to_ball = car_to_ball_raw / car_to_ball_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        ball_to_target_raw = target_goal - ball_pos
        ball_to_target = ball_to_target_raw / ball_to_target_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        own_to_car_raw = car_pos - own_goal
        own_to_car = own_to_car_raw / own_to_car_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        offense_align = (car_to_ball * ball_to_target).sum(dim=-1)
        defense_align = (own_to_car * car_to_ball).sum(dim=-1)

        return (self.defense * defense_align + self.offense * offense_align) / denom


__all__ = ["AlignBallGoalReward"]
