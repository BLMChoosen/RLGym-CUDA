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
        self._scratch_ticks: Optional[torch.Tensor] = None
        self._elapsed_ticks: Optional[torch.Tensor] = None

    def _ensure_buffers(self, tick_count: torch.Tensor) -> None:
        if (
            self._last_touch_tick is None
            or self._scratch_ticks is None
            or self._elapsed_ticks is None
            or self._last_touch_tick.shape != tick_count.shape
            or self._last_touch_tick.device != tick_count.device
        ):
            self._last_touch_tick = torch.empty_like(tick_count, dtype=torch.int64)
            self._scratch_ticks = torch.empty_like(tick_count, dtype=torch.int64)
            self._elapsed_ticks = torch.empty_like(tick_count, dtype=torch.int64)

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        tick_count = initial_state.tick_count
        if (
            env_mask is None
            or self._last_touch_tick is None
            or self._last_touch_tick.shape != tick_count.shape
            or self._last_touch_tick.device != tick_count.device
        ):
            self._ensure_buffers(tick_count)
            assert self._last_touch_tick is not None
            self._last_touch_tick.copy_(tick_count)
        else:
            assert self._scratch_ticks is not None
            self._scratch_ticks.copy_(tick_count)
            mask_bool = env_mask if env_mask.dtype == torch.bool else env_mask.to(dtype=torch.bool)
            torch.where(
                mask_bool,
                self._scratch_ticks,
                self._last_touch_tick,
                out=self._last_touch_tick,
            )

    def is_done(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        if (
            self._last_touch_tick is None
            or self._scratch_ticks is None
            or self._elapsed_ticks is None
        ):
            raise RuntimeError("NoTouchTimeoutCondition.reset() must be called before is_done().")

        any_touch = (state.delta_touches > 0).any(dim=1)
        self._scratch_ticks.copy_(state.tick_count)
        torch.where(any_touch, self._scratch_ticks, self._last_touch_tick, out=self._last_touch_tick)
        torch.sub(self._scratch_ticks, self._last_touch_tick, out=self._elapsed_ticks)
        return (~any_touch) & (self._elapsed_ticks >= self.max_ticks)


__all__ = ["NoTouchTimeoutCondition"]
