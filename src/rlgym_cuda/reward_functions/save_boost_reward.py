"""Boost conservation reward function on GPU."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState
from ..common_values import BOOST_MAX


class SaveBoostReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards cars for conserving boost as ``(boost / BOOST_MAX) ** exponent``."""

    def __init__(self, exponent: float = 0.5) -> None:
        if (
            isinstance(exponent, bool)
            or not isinstance(exponent, (int, float))
            or not math.isfinite(exponent)
            or exponent <= 0.0
        ):
            raise ValueError(f"exponent must be a finite number > 0, got {exponent!r}.")
        self.exponent: float = float(exponent)

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Compute per-car boost conservation rewards ``float32[N, C]`` on ``state.device``."""
        norm_boost = (state.boost.to(dtype=torch.float32) / BOOST_MAX).clamp(0.0, 1.0)
        if self.exponent == 0.5:
            return torch.sqrt(norm_boost)
        if self.exponent == 1.0:
            return norm_boost
        return torch.pow(norm_boost, self.exponent)


__all__ = ["SaveBoostReward"]
