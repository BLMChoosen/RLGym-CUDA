"""Demolition transition reward function on GPU."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState
from ..common_values import BLUE_TEAM, ORANGE_TEAM


class DemoReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Rewards opposing-team demolitions and penalizes demoed victims on transition.

    Detects ``0 -> 1`` transitions in ``state.is_demoed`` on ``state.device`` so
    sustained demo states across multiple steps only emit reward/penalty once.
    """

    def __init__(
        self,
        demo_reward: float = 1.0,
        demoed_penalty: float = 1.0,
    ) -> None:
        if (
            isinstance(demo_reward, bool)
            or not isinstance(demo_reward, (int, float))
            or not math.isfinite(demo_reward)
        ):
            raise ValueError(f"demo_reward must be finite, got {demo_reward!r}.")
        if (
            isinstance(demoed_penalty, bool)
            or not isinstance(demoed_penalty, (int, float))
            or not math.isfinite(demoed_penalty)
        ):
            raise ValueError(f"demoed_penalty must be finite, got {demoed_penalty!r}.")
        self.demo_reward: float = float(demo_reward)
        self.demoed_penalty: float = float(demoed_penalty)
        self._prev_is_demoed: Optional[torch.Tensor] = None

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Reset previous demo state buffer (optionally only for ``env_mask`` arenas)."""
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

        cur = initial_state.is_demoed.to(dtype=torch.bool)
        if env_mask is None or self._prev_is_demoed is None:
            self._prev_is_demoed = cur.clone()
            return

        if cur.shape != self._prev_is_demoed.shape:
            raise ValueError(
                f"State shape mismatch in DemoReward.reset(): expected "
                f"{tuple(self._prev_is_demoed.shape)}, got {tuple(cur.shape)}."
            )
        if cur.device != self._prev_is_demoed.device:
            raise ValueError(
                f"State device mismatch in DemoReward.reset(): expected "
                f"{self._prev_is_demoed.device}, got {cur.device}."
            )

        torch.where(
            env_mask.to(dtype=torch.bool).unsqueeze(1),
            cur,
            self._prev_is_demoed,
            out=self._prev_is_demoed,
        )

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        """Compute per-car demolition rewards ``float32[N, C]`` on ``state.device``."""
        if self._prev_is_demoed is None:
            raise RuntimeError("DemoReward.reset() must be called before get_rewards().")
        if state.is_demoed.shape != self._prev_is_demoed.shape:
            raise ValueError(
                f"State shape mismatch in DemoReward.get_rewards(): expected "
                f"{tuple(self._prev_is_demoed.shape)}, got {tuple(state.is_demoed.shape)}."
            )
        if state.device != self._prev_is_demoed.device:
            raise ValueError(
                f"State device mismatch in DemoReward.get_rewards(): expected "
                f"{self._prev_is_demoed.device}, got {state.device}."
            )

        cur = state.is_demoed.to(dtype=torch.bool)
        newly_demoed = (~self._prev_is_demoed) & cur
        self._prev_is_demoed.copy_(cur)

        is_blue_victim = newly_demoed & (state.team_ids == BLUE_TEAM)
        is_orange_victim = newly_demoed & (state.team_ids == ORANGE_TEAM)
        blue_demos = is_blue_victim.sum(dim=1, keepdim=True, dtype=torch.float32)
        orange_demos = is_orange_victim.sum(dim=1, keepdim=True, dtype=torch.float32)
        opp_demos = torch.where(state.team_ids == BLUE_TEAM, orange_demos, blue_demos)

        return (
            self.demo_reward * opp_demos
            - self.demoed_penalty * newly_demoed.to(dtype=torch.float32)
        )


__all__ = ["DemoReward"]
