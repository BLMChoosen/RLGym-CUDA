"""Face-ball orientation reward function on GPU."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState


class FaceBallReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards cars by the dot product between their forward vector and direction to ball."""

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Compute per-car orientation rewards ``float32[N, C]`` in ``[-1.0, 1.0]``."""
        w, x, y, z = state.car_quat.unbind(dim=-1)
        forward = torch.stack(
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + w * z),
                2.0 * (x * z - w * y),
            ),
            dim=-1,
        )
        diff = state.ball_pos.unsqueeze(1) - state.car_pos
        dir_to_ball = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (forward * dir_to_ball).sum(dim=-1)


__all__ = ["FaceBallReward"]
