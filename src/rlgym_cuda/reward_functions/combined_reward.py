"""Batched GPU reward functions for ``rlgym-cuda``."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Union

import torch

from ..api.contracts import RewardFunction
from ..api.state import BatchedState

RewardSpec = Union[
    RewardFunction[Any, BatchedState, torch.Tensor],
    Tuple[RewardFunction[Any, BatchedState, torch.Tensor], float],
]


class CombinedReward(RewardFunction[Any, BatchedState, torch.Tensor]):
    """Computes a weighted sum of multiple batched GPU reward functions."""

    def __init__(self, *rewards_and_weights: RewardSpec) -> None:
        reward_fns: list[RewardFunction[Any, BatchedState, torch.Tensor]] = []
        weights: list[float] = []

        for item in rewards_and_weights:
            if isinstance(item, tuple):
                if len(item) != 2:
                    raise ValueError(
                        f"Tuple entries must be (reward_fn, weight), got length {len(item)}."
                    )
                reward_fn, weight = item
                reward_fns.append(reward_fn)
                weights.append(float(weight))
            else:
                reward_fns.append(item)
                weights.append(1.0)

        self.reward_fns: Tuple[RewardFunction[Any, BatchedState, torch.Tensor], ...] = tuple(
            reward_fns
        )
        self.weights: Tuple[float, ...] = tuple(weights)
        self._active_rewards: Tuple[
            Tuple[RewardFunction[Any, BatchedState, torch.Tensor], float], ...
        ] = tuple((fn, w) for fn, w in zip(self.reward_fns, self.weights) if w != 0.0)

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: torch.Tensor | None = None,
    ) -> None:
        for reward_fn in self.reward_fns:
            reward_fn.reset(initial_state, shared_info, env_mask=env_mask)

    def get_rewards(
        self,
        state: BatchedState,
        is_terminated: torch.Tensor,
        is_truncated: torch.Tensor,
        shared_info: Dict[str, Any],
    ) -> torch.Tensor:
        num_active = len(self._active_rewards)
        if num_active == 0:
            return torch.zeros(
                (state.num_envs, state.cars_per_env),
                dtype=torch.float32,
                device=state.device,
            )

        first_fn, first_w = self._active_rewards[0]
        r0 = first_fn.get_rewards(state, is_terminated, is_truncated, shared_info)
        if r0.dtype != torch.float32:
            r0 = r0.to(dtype=torch.float32)

        if num_active == 1:
            return r0 if first_w == 1.0 else r0 * first_w

        total = r0.clone() if first_w == 1.0 else r0 * first_w
        for reward_fn, weight in self._active_rewards[1:]:
            r = reward_fn.get_rewards(state, is_terminated, is_truncated, shared_info)
            if r.dtype != torch.float32:
                r = r.to(dtype=torch.float32)
            if weight == 1.0:
                total.add_(r)
            else:
                total.add_(r, alpha=weight)
        return total


__all__ = ["CombinedReward"]
