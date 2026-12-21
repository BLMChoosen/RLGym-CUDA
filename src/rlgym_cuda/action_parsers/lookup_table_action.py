"""Batched GPU 90-action discrete lookup table parser matching RLGym v2."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from ..api.contracts import ActionParser
from ..api.state import BatchedState

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def make_lookup_table(
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Build the canonical 90x8 RLGym discrete action lookup table.

    Column order matches ``RocketSimBatchedEnv``:
    ``[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]``.
    """
    actions: List[List[float]] = []

    # Ground (24 actions)
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append(
                        [
                            float(throttle or boost),
                            float(steer),
                            0.0,
                            float(steer),
                            0.0,
                            0.0,
                            float(boost),
                            float(handbrake),
                        ]
                    )

    # Aerial (66 actions)
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == 0 and roll == 0 and jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append(
                            [
                                float(boost),
                                float(yaw),
                                float(pitch),
                                float(yaw),
                                float(roll),
                                float(jump),
                                float(boost),
                                float(int(handbrake)),
                            ]
                        )

    target_device = torch.device(device) if device is not None else None
    return torch.tensor(actions, dtype=torch.float32, device=target_device)


class LookupTableAction(
    ActionParser[int, torch.Tensor, torch.Tensor, BatchedState, Tuple[str, int]]
):
    """Canonical 90-action discrete parser backed by a cached CUDA lookup table."""

    def __init__(self, device: Union[str, torch.device] = "cuda:0") -> None:
        req_device = torch.device(device)
        if req_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for LookupTableAction, but no CUDA device is available.")
        if req_device.type == "cuda" and req_device.index is None:
            req_device = torch.device("cuda", torch.cuda.current_device())
        self.device = req_device
        self._lookup_table: torch.Tensor = make_lookup_table(device=self.device)

    @staticmethod
    def make_lookup_table(
        device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """Build the canonical ``float32[90, 8]`` RLGym action lookup table."""
        return make_lookup_table(device=device)

    def get_action_space(self, agent: int = 0) -> Tuple[str, int]:
        """Return ``("discrete", 90)``."""
        return ("discrete", int(self._lookup_table.shape[0]))

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Ensure the cached lookup table resides on ``initial_state.device``."""
        if self._lookup_table.device != initial_state.device:
            self._lookup_table = self._lookup_table.to(device=initial_state.device)
            self.device = initial_state.device

    def parse_actions(
        self,
        actions: torch.Tensor,
        state: BatchedState,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Map integer action indices ``[N, C]``, ``[N, C, 1]``, ``[N * C]``, or ``[N * C, 1]`` to ``[N * C, 8]``."""
        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}.")
        if actions.device != state.device:
            raise ValueError(f"actions must be on {state.device}, got {actions.device}.")
        if actions.dtype not in _INTEGER_DTYPES:
            raise ValueError(
                f"LookupTableAction expects integer action indices, got dtype {actions.dtype}."
            )

        n = state.num_envs
        c = state.cars_per_env
        expected_total = n * c
        if actions.shape not in ((n, c), (n, c, 1), (expected_total,), (expected_total, 1)):
            raise ValueError(
                f"actions must have shape ({n}, {c}), ({n}, {c}, 1), ({expected_total},), "
                f"or ({expected_total}, 1), got {tuple(actions.shape)}."
            )

        if self._lookup_table.device != state.device:
            self._lookup_table = self._lookup_table.to(device=state.device)
            self.device = state.device

        indices = actions.reshape(expected_total).to(dtype=torch.long)
        return self._lookup_table[indices].contiguous()


__all__ = ["LookupTableAction", "make_lookup_table"]
