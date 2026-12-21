"""Event-based reward function using exact per-step event deltas on GPU."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState


class EventReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Weighted sum of per-step game events (touches, shots, saves, goals, assists).

    Uses ``state.delta_*`` counters so multi-tick ``tick_skip > 1`` rollouts
    capture every event across all 120 Hz physics substeps.
    """

    def __init__(
        self,
        touch: float = 0.0,
        shot: float = 0.0,
        save: float = 0.0,
        goal: float = 0.0,
        assist: float = 0.0,
    ) -> None:
        self.touch = float(touch)
        self.shot = float(shot)
        self.save = float(save)
        self.goal = float(goal)
        self.assist = float(assist)

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        reward = torch.zeros(
            (state.num_envs, state.cars_per_env),
            dtype=torch.float32,
            device=state.device,
        )
        if self.touch != 0.0:
            reward = reward + self.touch * state.delta_touches.to(dtype=torch.float32)
        if self.shot != 0.0:
            reward = reward + self.shot * state.delta_shots.to(dtype=torch.float32)
        if self.save != 0.0:
            reward = reward + self.save * state.delta_saves.to(dtype=torch.float32)
        if self.goal != 0.0:
            reward = reward + self.goal * state.delta_goals.to(dtype=torch.float32)
        if self.assist != 0.0:
            reward = reward + self.assist * state.delta_assists.to(dtype=torch.float32)
        return reward


__all__ = ["EventReward"]
