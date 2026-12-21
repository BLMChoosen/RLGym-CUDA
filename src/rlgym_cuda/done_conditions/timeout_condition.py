"""Episode timeout done condition on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..api.contracts import DoneCondition
from ..api.state import BatchedState
from ..common_values import TICKS_PER_SECOND


class TimeoutCondition(DoneCondition[Any, BatchedState]):
    """Marks arenas done after ``timeout_seconds`` of simulation time."""

    def __init__(self, timeout_seconds: float) -> None:
        if timeout_seconds < 0.0:
            raise ValueError(f"timeout_seconds must be >= 0, got {timeout_seconds}.")
        self.timeout_seconds = float(timeout_seconds)
        self.max_ticks = int(round(self.timeout_seconds * TICKS_PER_SECOND))
        self._initial_tick: Optional[torch.Tensor] = None

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        ticks = initial_state.tick_count.to(dtype=torch.int64)
        if env_mask is None or self._initial_tick is None:
            self._initial_tick = ticks
        else:
            self._initial_tick = torch.where(
                env_mask.to(dtype=torch.bool),
                ticks,
                self._initial_tick,
            )

    def is_done(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        if self._initial_tick is None:
            raise RuntimeError("TimeoutCondition.reset() must be called before is_done().")
        elapsed_ticks = state.tick_count.to(dtype=torch.int64) - self._initial_tick
        return elapsed_ticks >= self.max_ticks


__all__ = ["TimeoutCondition"]
