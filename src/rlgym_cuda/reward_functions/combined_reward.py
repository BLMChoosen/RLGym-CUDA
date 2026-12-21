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
        total = torch.zeros(
            (state.num_envs, state.cars_per_env),
            dtype=torch.float32,
            device=state.device,
        )
        for reward_fn, weight in zip(self.reward_fns, self.weights):
            if weight == 0.0:
                continue
            r = reward_fn.get_rewards(state, is_terminated, is_truncated, shared_info)
            total = total + r.to(dtype=torch.float32) * weight
        return total


__all__ = ["CombinedReward"]
