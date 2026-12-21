"""Batched GPU continuous action parser for RLGym-CUDA."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Union

import torch

from ..api.contracts import ActionParser
from ..api.state import BatchedState
from ..common_values import NUM_ACTIONS


class ContinuousAction(
    ActionParser[int, torch.Tensor, torch.Tensor, BatchedState, Tuple[str, int]]
):
    """Continuous 8-axis action parser operating zero-copy on CUDA tensors.

    Parses ``[N, C, 8]`` or ``[N * C, 8]`` tensors into contiguous ``[N * C, 8]``
    ``float32`` engine controls ordered as:
    ``[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]``.

    Axes ``0:5`` are clamped to ``[-1.0, 1.0]`` and axes ``5:8`` are binarized
    to ``{0.0, 1.0}`` via ``x > binary_threshold``.
    """

    def __init__(
        self,
        binary_threshold: float = 0.0,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        self.binary_threshold = float(binary_threshold)
        self.device = torch.device(device)

    def get_action_space(self, agent: int = 0) -> Tuple[str, int]:
        """Return ``("continuous", 8)``."""
        return ("continuous", NUM_ACTIONS)

    def parse_actions(
        self,
        actions: torch.Tensor,
        state: BatchedState,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Clamp continuous axes and binarize button axes on ``state.device``."""
        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}.")
        if actions.device != state.device:
            raise ValueError(f"actions must be on {state.device}, got {actions.device}.")

        expected_total = state.num_envs * state.cars_per_env
        if actions.shape == (state.num_envs, state.cars_per_env, NUM_ACTIONS):
            flat = actions.reshape(expected_total, NUM_ACTIONS)
        elif actions.shape == (expected_total, NUM_ACTIONS):
            flat = actions
        else:
            raise ValueError(
                f"actions must have shape ({state.num_envs}, {state.cars_per_env}, {NUM_ACTIONS}) "
                f"or ({expected_total}, {NUM_ACTIONS}), got {tuple(actions.shape)}."
            )

        flat_f32 = flat.to(dtype=torch.float32)
        continuous = flat_f32[:, :5].clamp(-1.0, 1.0)
        binary = (flat_f32[:, 5:] > self.binary_threshold).to(dtype=torch.float32)
        return torch.cat((continuous, binary), dim=-1).contiguous()


__all__ = ["ContinuousAction"]
