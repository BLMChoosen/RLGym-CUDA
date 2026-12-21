"""Random GPU state mutator within safe Soccar arena bounds."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import torch

from ..api.contracts import StateMutator
from ..api.state import BatchedState
from ..common_values import (
    BALL_MAX_ANG_VEL,
    BALL_MAX_SPEED,
    BALL_RESTING_HEIGHT,
    BOOST_MAX,
    CAR_MAX_ANG_VEL,
    CAR_MAX_SPEED,
    CAR_RESTING_Z,
)


def _validate_range(name: str, bounds: Tuple[float, float]) -> Tuple[float, float]:
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo > hi:
        raise ValueError(f"{name} lower bound {lo} must be <= upper bound {hi}.")
    return (lo, hi)


def _sample_uniform(
    shape: Tuple[int, ...],
    low: float,
    high: float,
    device: torch.device,
) -> torch.Tensor:
    if low == high:
        return torch.full(shape, low, dtype=torch.float32, device=device)
    return torch.rand(shape, dtype=torch.float32, device=device) * (high - low) + low


def _sample_l2_bounded_vectors(
    shape: Tuple[int, ...],
    max_norm: float,
    device: torch.device,
) -> torch.Tensor:
    if max_norm <= 0.0:
        return torch.zeros((*shape, 3), dtype=torch.float32, device=device)
    dirs = torch.randn((*shape, 3), dtype=torch.float32, device=device)
    dir_norms = dirs.norm(dim=-1, keepdim=True)
    unit_dirs = torch.where(
        dir_norms < 1e-8,
        torch.zeros_like(dirs),
        dirs / dir_norms.clamp_min(1e-8),
    )
    speeds = torch.rand((*shape, 1), dtype=torch.float32, device=device) * max_norm
    vecs = unit_dirs * speeds
    # Guard against float32 rounding pushing ||v||_2 slightly above max_norm
    vec_norms = vecs.norm(dim=-1, keepdim=True)
    safe_limit = max_norm * (1.0 - 1e-6)
    return torch.where(
        vec_norms > max_norm,
        vecs * (safe_limit / vec_norms.clamp_min(1e-8)),
        vecs,
    )


def _sample_unit_quaternions(shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    q = torch.randn((*shape, 4), dtype=torch.float32, device=device)
    norms = q.norm(dim=-1, keepdim=True)
    identity = torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=torch.float32, device=device)
    return torch.where(norms < 1e-8, identity, q / norms.clamp_min(1e-8))


class RandomStateMutator(StateMutator[BatchedState]):
    """Randomizes ball and car poses, velocities, angular velocities, and boost on GPU."""

    requires_custom_reset: bool = True

    def __init__(
        self,
        ball_x_range: Tuple[float, float] = (-3500.0, 3500.0),
        ball_y_range: Tuple[float, float] = (-4500.0, 4500.0),
        ball_z_range: Tuple[float, float] = (BALL_RESTING_HEIGHT, 1800.0),
        max_ball_speed: float = BALL_MAX_SPEED,
        max_ball_ang_vel: float = BALL_MAX_ANG_VEL,
        car_x_range: Tuple[float, float] = (-3500.0, 3500.0),
        car_y_range: Tuple[float, float] = (-4500.0, 4500.0),
        car_z_range: Tuple[float, float] = (CAR_RESTING_Z, 1600.0),
        max_car_speed: float = CAR_MAX_SPEED,
        max_car_ang_vel: float = CAR_MAX_ANG_VEL,
        boost_range: Tuple[float, float] = (0.0, BOOST_MAX),
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.ball_x_range = _validate_range("ball_x_range", ball_x_range)
        self.ball_y_range = _validate_range("ball_y_range", ball_y_range)
        self.ball_z_range = _validate_range("ball_z_range", ball_z_range)
        self.car_x_range = _validate_range("car_x_range", car_x_range)
        self.car_y_range = _validate_range("car_y_range", car_y_range)
        self.car_z_range = _validate_range("car_z_range", car_z_range)
        self.boost_range = _validate_range("boost_range", boost_range)

        if self.boost_range[0] < 0.0 or self.boost_range[1] > BOOST_MAX:
            raise ValueError(f"boost_range must stay within [0.0, {BOOST_MAX}], got {self.boost_range}.")
        if not (0.0 <= max_ball_speed <= BALL_MAX_SPEED):
            raise ValueError(f"max_ball_speed must be in [0.0, {BALL_MAX_SPEED}], got {max_ball_speed}.")
        if not (0.0 <= max_ball_ang_vel <= BALL_MAX_ANG_VEL):
            raise ValueError(f"max_ball_ang_vel must be in [0.0, {BALL_MAX_ANG_VEL}], got {max_ball_ang_vel}.")
        if not (0.0 <= max_car_speed <= CAR_MAX_SPEED):
            raise ValueError(f"max_car_speed must be in [0.0, {CAR_MAX_SPEED}], got {max_car_speed}.")
        if not (0.0 <= max_car_ang_vel <= CAR_MAX_ANG_VEL):
            raise ValueError(f"max_car_ang_vel must be in [0.0, {CAR_MAX_ANG_VEL}], got {max_car_ang_vel}.")

        self.max_ball_speed = float(max_ball_speed)
        self.max_ball_ang_vel = float(max_ball_ang_vel)
        self.max_car_speed = float(max_car_speed)
        self.max_car_ang_vel = float(max_car_ang_vel)
        self.device: Optional[torch.device] = torch.device(device) if device is not None else None

        self._cached_device: Optional[torch.device] = None
        self._cached_cars_per_env: int = -1
        self._car_offsets: Optional[torch.Tensor] = None

    def _ensure_car_offsets(self, device: torch.device, cars_per_env: int) -> torch.Tensor:
        if (
            self._cached_device != device
            or self._cached_cars_per_env != cars_per_env
            or self._car_offsets is None
        ):
            self._car_offsets = torch.arange(cars_per_env, device=device, dtype=torch.int32)
            self._cached_device = device
            self._cached_cars_per_env = cars_per_env
        return self._car_offsets

    def apply(
        self,
        engine: Any,
        state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        device = state.device
        if self.device is not None:
            if self.device.type != device.type or (
                self.device.index is not None and self.device.index != device.index
            ):
                raise ValueError(
                    f"RandomStateMutator configured for {self.device}, got state on {device}."
                )
        cars_per_env = state.cars_per_env

        if env_mask is not None:
            env_indices = torch.nonzero(env_mask.to(dtype=torch.bool), as_tuple=False).squeeze(-1).to(
                dtype=torch.int32
            )
            num_targets = int(env_indices.numel())
            if num_targets == 0:
                return
            car_offsets = self._ensure_car_offsets(device, cars_per_env)
            car_indices: Optional[torch.Tensor] = (
                env_indices.unsqueeze(1) * cars_per_env + car_offsets.unsqueeze(0)
            ).reshape(-1)
        else:
            env_indices = None
            car_indices = None
            num_targets = state.num_envs

        ball_states = torch.empty((num_targets, 13), dtype=torch.float32, device=device)
        ball_states[:, 0] = _sample_uniform((num_targets,), *self.ball_x_range, device)
        ball_states[:, 1] = _sample_uniform((num_targets,), *self.ball_y_range, device)
        ball_states[:, 2] = _sample_uniform((num_targets,), *self.ball_z_range, device)
        ball_states[:, 3:6] = _sample_l2_bounded_vectors((num_targets,), self.max_ball_speed, device)
        ball_states[:, 6:10] = _sample_unit_quaternions((num_targets,), device)
        ball_states[:, 10:13] = _sample_l2_bounded_vectors((num_targets,), self.max_ball_ang_vel, device)

        num_cars = num_targets * cars_per_env
        car_states = torch.empty((num_cars, 14), dtype=torch.float32, device=device)
        car_states[:, 0] = _sample_uniform((num_cars,), *self.car_x_range, device)
        car_states[:, 1] = _sample_uniform((num_cars,), *self.car_y_range, device)
        car_states[:, 2] = _sample_uniform((num_cars,), *self.car_z_range, device)
        car_states[:, 3:6] = _sample_l2_bounded_vectors((num_cars,), self.max_car_speed, device)
        car_states[:, 6:10] = _sample_unit_quaternions((num_cars,), device)
        car_states[:, 10:13] = _sample_l2_bounded_vectors((num_cars,), self.max_car_ang_vel, device)
        car_states[:, 13] = _sample_uniform((num_cars,), *self.boost_range, device)

        engine.set_ball_state(ball_states, env_start=0, indices=env_indices)
        engine.set_car_state(car_states, car_start=0, indices=car_indices)


__all__ = ["RandomStateMutator"]
