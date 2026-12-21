"""Kickoff state mutator on GPU."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from ..api.contracts import StateMutator
from ..api.state import BatchedState
from ..common_values import BALL_RESTING_HEIGHT, BOOST_SPAWN

# Exact Soccar kickoff spawns from RocketSim/src/cuda/sim_context.cu:
# [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z]
_BLUE_KICKOFF_SPAWNS: Tuple[Tuple[float, ...], ...] = (
    (-2048.0, -2560.0, 17.0, 0.9238795, 0.0, 0.0, 0.3826834),
    (2048.0, -2560.0, 17.0, 0.3826834, 0.0, 0.0, 0.9238795),
    (-256.0, -3840.0, 17.0, 0.7071068, 0.0, 0.0, 0.7071068),
    (256.0, -3840.0, 17.0, 0.7071068, 0.0, 0.0, 0.7071068),
    (0.0, -4608.0, 17.0, 0.7071068, 0.0, 0.0, 0.7071068),
)

_ORANGE_KICKOFF_SPAWNS: Tuple[Tuple[float, ...], ...] = (
    (2048.0, 2560.0, 17.0, 0.3826834, 0.0, 0.0, -0.9238795),
    (-2048.0, 2560.0, 17.0, 0.9238795, 0.0, 0.0, -0.3826834),
    (256.0, 3840.0, 17.0, 0.7071068, 0.0, 0.0, -0.7071068),
    (-256.0, 3840.0, 17.0, 0.7071068, 0.0, 0.0, -0.7071068),
    (0.0, 4608.0, 17.0, 0.7071068, 0.0, 0.0, -0.7071068),
)


class KickoffMutator(StateMutator[BatchedState]):
    """Resets arenas to standard Soccar kickoff formations.

    When ``randomize_positions=False``, ``requires_custom_reset`` is ``False`` so
    ``RLGymCudaEnv`` uses ``RocketSimBatchedEnv.reset()`` / ``reset_masked()``
    directly with zero extra kernel launches or host sync.

    When ``randomize_positions=True``, ``requires_custom_reset`` is ``True`` and
    :meth:`apply` randomly permutes the 5 kickoff slots per arena on GPU so
    teammates never spawn on the same slot.
    """

    def __init__(self, randomize_positions: bool = False) -> None:
        self.randomize_positions = bool(randomize_positions)
        self.requires_custom_reset = self.randomize_positions

        self._cached_device: Optional[torch.device] = None
        self._cached_cars_per_env: int = -1
        self._blue_spawns: Optional[torch.Tensor] = None
        self._orange_spawns: Optional[torch.Tensor] = None
        self._ball_template: Optional[torch.Tensor] = None
        self._team_car_idx_row: Optional[torch.Tensor] = None
        self._is_blue_row: Optional[torch.Tensor] = None
        self._car_offsets: Optional[torch.Tensor] = None

    def _ensure_cache(self, device: torch.device, cars_per_env: int) -> None:
        if (
            self._cached_device == device
            and self._cached_cars_per_env == cars_per_env
            and self._blue_spawns is not None
        ):
            return

        self._blue_spawns = torch.tensor(_BLUE_KICKOFF_SPAWNS, dtype=torch.float32, device=device)
        self._orange_spawns = torch.tensor(_ORANGE_KICKOFF_SPAWNS, dtype=torch.float32, device=device)
        self._ball_template = torch.tensor(
            [[0.0, 0.0, BALL_RESTING_HEIGHT, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=device,
        )

        if cars_per_env > 1:
            idx = torch.arange(cars_per_env, device=device, dtype=torch.int64)
            self._team_car_idx_row = (idx // 2) % 5
            self._is_blue_row = (idx % 2) == 0
        else:
            self._team_car_idx_row = torch.zeros((1,), device=device, dtype=torch.int64)
            self._is_blue_row = torch.ones((1,), device=device, dtype=torch.bool)

        self._car_offsets = torch.arange(cars_per_env, device=device, dtype=torch.int32)
        self._cached_device = device
        self._cached_cars_per_env = cars_per_env

    def apply(
        self,
        engine: Any,
        state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        device = state.device
        cars_per_env = state.cars_per_env
        self._ensure_cache(device, cars_per_env)

        assert self._blue_spawns is not None
        assert self._orange_spawns is not None
        assert self._ball_template is not None
        assert self._team_car_idx_row is not None
        assert self._is_blue_row is not None
        assert self._car_offsets is not None

        if env_mask is not None:
            env_indices = torch.nonzero(env_mask.to(dtype=torch.bool), as_tuple=False).squeeze(-1).to(
                dtype=torch.int32
            )
            num_targets = int(env_indices.numel())
            if num_targets == 0:
                return
            car_indices: Optional[torch.Tensor] = (
                env_indices.unsqueeze(1) * cars_per_env + self._car_offsets.unsqueeze(0)
            ).reshape(-1)
        else:
            env_indices = None
            car_indices = None
            num_targets = state.num_envs

        if self.randomize_positions:
            perm = torch.rand((num_targets, 5), device=device).argsort(dim=-1)
            slots = perm[:, self._team_car_idx_row]  # [M, C]
        else:
            slots = self._team_car_idx_row.unsqueeze(0).expand(num_targets, cars_per_env)

        blue_selected = self._blue_spawns[slots]  # [M, C, 7]
        orange_selected = self._orange_spawns[slots]  # [M, C, 7]
        pos_quat = torch.where(self._is_blue_row.view(1, cars_per_env, 1), blue_selected, orange_selected)

        car_states = torch.zeros((num_targets, cars_per_env, 14), dtype=torch.float32, device=device)
        car_states[..., 0:3] = pos_quat[..., 0:3]
        car_states[..., 6:10] = pos_quat[..., 3:7]
        car_states[..., 13] = BOOST_SPAWN

        ball_states = self._ball_template.expand(num_targets, 13).contiguous()

        engine.set_ball_state(ball_states, env_start=0, indices=env_indices)
        engine.set_car_state(car_states.reshape(num_targets * cars_per_env, 14), car_start=0, indices=car_indices)


__all__ = ["KickoffMutator"]
