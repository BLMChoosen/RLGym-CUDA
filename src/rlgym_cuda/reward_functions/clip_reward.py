"""Reward-clamping wrapper for batched GPU reward functions."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState


class ClipReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Clamps a child ``RewardFunction`` output into ``[min_reward, max_reward]`` on GPU."""

    def __init__(
        self,
        reward_fn: RewardFunction[Any, BatchedState, torch.Tensor],
        min_reward: float = -1.0,
        max_reward: float = 1.0,
    ) -> None:
        if (
            isinstance(min_reward, bool)
            or isinstance(max_reward, bool)
            or not isinstance(min_reward, (int, float))
            or not isinstance(max_reward, (int, float))
            or math.isnan(min_reward)
            or math.isnan(max_reward)
            or min_reward > max_reward
        ):
            raise ValueError(
                f"Invalid clip range: min_reward={min_reward!r}, max_reward={max_reward!r}."
            )
        self.reward_fn = reward_fn
        self.min_reward: float = float(min_reward)
        self.max_reward: float = float(max_reward)

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Forward reset (including optional ``env_mask``) to the wrapped reward function."""
        self.reward_fn.reset(initial_state, shared_info, env_mask=env_mask)

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Compute clamped per-car rewards ``float32[N, C]`` on ``state.device``."""
        rewards = self.reward_fn.get_rewards(state, is_terminated, is_truncated, shared_info)
        return rewards.to(dtype=torch.float32).clamp(min=self.min_reward, max=self.max_reward)


__all__ = ["ClipReward"]
