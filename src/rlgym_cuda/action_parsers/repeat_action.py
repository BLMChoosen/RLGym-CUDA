"""Action-repeat wrapper for batched GPU action parsers."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from ..api.contracts import ActionParser
from ..api.state import BatchedState
from ..common_values import NUM_ACTIONS


class RepeatAction(ActionParser[int, Any, torch.Tensor, BatchedState, Any]):
    """Stateful GPU wrapper holding each arena's parsed action for ``repeats`` steps.

    Caches the parsed ``float32[N, C, 8]`` engine action buffer and per-arena
    countdown ``int64[N]`` on ``state.device`` so repeated steps incur zero
    host-device synchronization or per-arena Python loops.
    """

    def __init__(
        self,
        parser: ActionParser[int, Any, torch.Tensor, BatchedState, Any],
        repeats: int = 8,
    ) -> None:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a positive integer >= 1, got {repeats!r}.")
        self.parser = parser
        self.repeats: int = repeats
        self._cached_actions: Optional[torch.Tensor] = None
        self._remaining_repeats: Optional[torch.Tensor] = None
        self._repeats_reset_val: Optional[torch.Tensor] = None

    def get_action_space(self, agent: int = 0) -> Any:
        """Delegate action-space discovery to the wrapped parser."""
        return self.parser.get_action_space(agent)

    def _ensure_buffers(self, num_envs: int, cars_per_env: int, device: torch.device) -> None:
        expected_action_shape = (num_envs, cars_per_env, NUM_ACTIONS)
        expected_repeat_shape = (num_envs,)
        if (
            self._cached_actions is None
            or self._remaining_repeats is None
            or self._repeats_reset_val is None
            or self._cached_actions.shape != expected_action_shape
            or self._cached_actions.device != device
            or self._remaining_repeats.shape != expected_repeat_shape
            or self._remaining_repeats.device != device
            or self._repeats_reset_val.device != device
        ):
            self._cached_actions = torch.zeros(
                expected_action_shape, dtype=torch.float32, device=device
            )
            self._remaining_repeats = torch.zeros(
                expected_repeat_shape, dtype=torch.int64, device=device
            )
            self._repeats_reset_val = torch.tensor(
                self.repeats - 1, dtype=torch.int64, device=device
            )

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Forward reset to the wrapped parser and clear repeat countdowns.

        When ``env_mask`` is provided (``bool[N]`` on ``initial_state.device``),
        only masked arenas reset their repeat countdown; active arenas continue
        holding their remaining repeats.
        """
        self.parser.reset(initial_state, shared_info, env_mask=env_mask)

        if env_mask is not None:
            if not isinstance(env_mask, torch.Tensor):
                raise TypeError(
                    f"env_mask must be a torch.Tensor, got {type(env_mask).__name__}."
                )
            if env_mask.device != initial_state.device:
                raise ValueError(
                    f"env_mask must be on {initial_state.device}, got {env_mask.device}."
                )
            if env_mask.shape != (initial_state.num_envs,):
                raise ValueError(
                    f"env_mask must have shape ({initial_state.num_envs},), "
                    f"got {tuple(env_mask.shape)}."
                )

        n = initial_state.num_envs
        c = initial_state.cars_per_env
        device = initial_state.device

        needs_alloc = (
            self._cached_actions is None
            or self._remaining_repeats is None
            or self._repeats_reset_val is None
            or self._cached_actions.shape != (n, c, NUM_ACTIONS)
            or self._cached_actions.device != device
            or self._remaining_repeats.shape != (n,)
            or self._remaining_repeats.device != device
            or self._repeats_reset_val.device != device
        )

        if needs_alloc:
            self._ensure_buffers(n, c, device)
            return

        assert self._cached_actions is not None
        assert self._remaining_repeats is not None

        if env_mask is None:
            self._cached_actions.zero_()
            self._remaining_repeats.zero_()
        else:
            mask_bool = env_mask.to(dtype=torch.bool)
            self._remaining_repeats.masked_fill_(mask_bool, 0)

    def parse_actions(
        self,
        actions: Any,
        state: BatchedState,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Parse and hold engine controls ``[N * C, 8]`` for ``repeats`` steps per arena."""
        if self.repeats == 1:
            return self.parser.parse_actions(actions, state, shared_info)

        n = state.num_envs
        c = state.cars_per_env
        device = state.device
        self._ensure_buffers(n, c, device)

        assert self._cached_actions is not None
        assert self._remaining_repeats is not None
        assert self._repeats_reset_val is not None

        parsed = (
            self.parser.parse_actions(actions, state, shared_info)
            .to(dtype=torch.float32)
            .reshape(n, c, NUM_ACTIONS)
        )
        refresh_mask = self._remaining_repeats <= 0
        torch.where(
            refresh_mask.view(n, 1, 1),
            parsed,
            self._cached_actions,
            out=self._cached_actions,
        )
        torch.where(
            refresh_mask,
            self._repeats_reset_val,
            self._remaining_repeats - 1,
            out=self._remaining_repeats,
        )
        return self._cached_actions.reshape(n * c, NUM_ACTIONS)


__all__ = ["RepeatAction"]
