"""No-touch timeout done condition on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..api.contracts import DoneCondition
from ..api.state import BatchedState
from ..common_values import TICKS_PER_SECOND


class NoTouchTimeoutCondition(DoneCondition[Any, BatchedState]):
    """Marks arenas done when no car has touched the ball for ``timeout_seconds``."""

    def __init__(self, timeout_seconds: float) -> None:
        if timeout_seconds < 0.0:
            raise ValueError(f"timeout_seconds must be >= 0, got {timeout_seconds}.")
        self.timeout_seconds = float(timeout_seconds)
        self.max_ticks = int(round(self.timeout_seconds * TICKS_PER_SECOND))
        self._last_touch_tick: Optional[torch.Tensor] = None

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        ticks = initial_state.tick_count.to(dtype=torch.int64)
        if env_mask is None or self._last_touch_tick is None:
            self._last_touch_tick = ticks
        else:
            self._last_touch_tick = torch.where(
                env_mask.to(dtype=torch.bool),
                ticks,
                self._last_touch_tick,
            )

    def is_done(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        if self._last_touch_tick is None:
            raise RuntimeError("NoTouchTimeoutCondition.reset() must be called before is_done().")

        any_touch = (state.delta_touches > 0).any(dim=1)
        cur_tick = state.tick_count.to(dtype=torch.int64)
        self._last_touch_tick = torch.where(any_touch, cur_tick, self._last_touch_tick)
        return (~any_touch) & ((cur_tick - self._last_touch_tick) >= self.max_ticks)


__all__ = ["NoTouchTimeoutCondition"]
