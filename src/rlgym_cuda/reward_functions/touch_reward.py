"""Ball-touch reward function on GPU."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState


class TouchReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Gives ``1.0`` for each car that touched the ball during the step, else ``0.0``.

    Uses ``state.delta_touches > 0`` so touches occurring on intermediate
    120 Hz substeps when ``tick_skip > 1`` are never missed.
    """

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        return (state.delta_touches > 0).to(dtype=torch.float32)


__all__ = ["TouchReward"]
