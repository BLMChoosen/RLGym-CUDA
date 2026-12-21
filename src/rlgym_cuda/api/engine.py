"""Zero-copy GPU transition engine wrapping ``RocketSimBatchedEnv``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import torch
from rocketsim_cuda import RocketSimBatchedEnv

from ..common_values import NUM_ACTIONS
from .contracts import TransitionEngine
from .state import BatchedState


def _resolve_cuda_device(device: Union[str, torch.device]) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for BatchedTransitionEngine, but no CUDA device is available.")
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"BatchedTransitionEngine requires a CUDA device, got {dev!r}.")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


class BatchedTransitionEngine(TransitionEngine[int, BatchedState, torch.Tensor]):
    """Batched GPU physics engine backed by :class:`rocketsim_cuda.RocketSimBatchedEnv`."""

    def __init__(
        self,
        num_envs: int,
        cars_per_env: int = 1,
        team_size: int = 1,
        tick_skip: int = 8,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
        if not (1 <= cars_per_env <= 8):
            raise ValueError(f"cars_per_env must be in [1, 8], got {cars_per_env}.")
        if team_size < 1:
            raise ValueError(f"team_size must be >= 1, got {team_size}.")
        if tick_skip < 1:
            raise ValueError(f"tick_skip must be >= 1, got {tick_skip}.")

        self._num_envs = int(num_envs)
        self._cars_per_env = int(cars_per_env)
        self._team_size = int(team_size)
        self._tick_skip = int(tick_skip)
        self._total_cars = self._num_envs * self._cars_per_env
        self._agents: List[int] = list(range(self._cars_per_env))
        self._device = _resolve_cuda_device(device)

        self._sim_env: Optional[RocketSimBatchedEnv] = RocketSimBatchedEnv(
            num_envs=self._num_envs,
            cars_per_env=self._cars_per_env,
            team_size=self._team_size,
            tick_skip=self._tick_skip,
            use_torch=True,
        )

        car_obs = self._sim_env.get_car_observations()
        if not isinstance(car_obs, torch.Tensor) or not car_obs.is_cuda:
            self._sim_env.close()
            self._sim_env = None
            raise RuntimeError("RocketSimBatchedEnv did not return CUDA torch.Tensor views.")
        if car_obs.device != self._device:
            self._sim_env.close()
            self._sim_env = None
            raise ValueError(
                f"Device mismatch: requested {self._device}, but RocketSimBatchedEnv allocated on {car_obs.device}."
            )

        info = self._sim_env.get_info()
        self._state = BatchedState.from_views(
            num_envs=self._num_envs,
            cars_per_env=self._cars_per_env,
            device=self._device,
            car_obs=car_obs,
            info=info,
        )
        self._mask_u8_buf = torch.empty((self._num_envs,), dtype=torch.uint8, device=self._device)

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def cars_per_env(self) -> int:
        return self._cars_per_env

    @property
    def total_cars(self) -> int:
        return self._total_cars

    @property
    def agents(self) -> List[int]:
        return self._agents

    @property
    def state(self) -> BatchedState:
        return self._state

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tick_skip(self) -> int:
        return self._tick_skip

    @property
    def sim_env(self) -> Optional[RocketSimBatchedEnv]:
        return self._sim_env

    def _require_open(self) -> RocketSimBatchedEnv:
        if self._sim_env is None:
            raise RuntimeError("BatchedTransitionEngine is closed.")
        return self._sim_env

    def step(self, actions: torch.Tensor, shared_info: Dict[str, Any]) -> BatchedState:
        """Advance all arenas by ``tick_skip`` 120 Hz substeps using GPU actions."""
        sim_env = self._require_open()
        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}.")
        if actions.device != self._device:
            raise ValueError(f"actions must be on {self._device}, got {actions.device}.")
        if actions.shape != (self._total_cars, NUM_ACTIONS):
            raise ValueError(
                f"actions must have shape ({self._total_cars}, {NUM_ACTIONS}), got {tuple(actions.shape)}."
            )

        actions_f32 = (
            actions
            if actions.dtype == torch.float32 and actions.is_contiguous()
            else actions.to(dtype=torch.float32).contiguous()
        )
        self._state.snapshot_totals()
        sim = getattr(sim_env, "sim", None)
        if type(sim_env) is RocketSimBatchedEnv and sim is not None:
            for _ in range(self._tick_skip):
                sim.step_actions(actions_f32)
            self._state.update_deltas()
        else:
            car_obs, _, _, _, info = sim_env.step(actions_f32)
            self._state.refresh(car_obs, info, compute_deltas=True)
        return self._state

    def reset(self, shared_info: Dict[str, Any]) -> BatchedState:
        """Reset all arenas to default kickoff state and clear step-delta counters."""
        sim_env = self._require_open()
        car_obs, info = sim_env.reset(return_info=True)
        self._state.refresh(car_obs, info, compute_deltas=False)
        self._state.reset_deltas(env_mask=None)
        return self._state

    def reset_masked(self, env_mask: torch.Tensor, shared_info: Dict[str, Any]) -> BatchedState:
        """Selectively reset arenas where ``env_mask`` is truthy without host sync."""
        sim_env = self._require_open()
        if not isinstance(env_mask, torch.Tensor):
            raise TypeError(f"env_mask must be a torch.Tensor, got {type(env_mask).__name__}.")
        if env_mask.device != self._device:
            raise ValueError(f"env_mask must be on {self._device}, got {env_mask.device}.")
        if env_mask.shape != (self._num_envs,):
            raise ValueError(f"env_mask must have shape ({self._num_envs},), got {tuple(env_mask.shape)}.")

        if env_mask.dtype == torch.uint8 and env_mask.is_contiguous():
            mask_u8 = env_mask
        else:
            self._mask_u8_buf.copy_(env_mask)
            mask_u8 = self._mask_u8_buf
        mask_bool = env_mask if env_mask.dtype == torch.bool else env_mask.to(dtype=torch.bool)

        sim = getattr(sim_env, "sim", None)
        if type(sim_env) is RocketSimBatchedEnv and sim is not None:
            sim.reset_masked(mask_u8)
        else:
            car_obs = sim_env.reset_masked(mask_u8)
            info = sim_env.get_info()
            self._state.refresh(car_obs, info, compute_deltas=False)
        self._state.reset_deltas(env_mask=mask_bool)
        return self._state

    def set_ball_state(
        self,
        state: Any,
        env_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        """Set ball state directly in GPU VRAM."""
        sim_env = self._require_open()
        if isinstance(state, torch.Tensor):
            if state.device != self._device:
                raise ValueError(f"ball state must be on {self._device}, got {state.device}.")
            state = state.to(dtype=torch.float32).contiguous()
        if isinstance(indices, torch.Tensor):
            if indices.device != self._device:
                raise ValueError(f"indices must be on {self._device}, got {indices.device}.")
            indices = indices.to(dtype=torch.int32).contiguous()
        sim_env.set_ball_state(state, env_start=env_start, indices=indices)

    def set_car_state(
        self,
        state: Any,
        car_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        """Set car state directly in GPU VRAM."""
        sim_env = self._require_open()
        if isinstance(state, torch.Tensor):
            if state.device != self._device:
                raise ValueError(f"car state must be on {self._device}, got {state.device}.")
            state = state.to(dtype=torch.float32).contiguous()
        if isinstance(indices, torch.Tensor):
            if indices.device != self._device:
                raise ValueError(f"indices must be on {self._device}, got {indices.device}.")
            indices = indices.to(dtype=torch.int32).contiguous()
        sim_env.set_car_state(state, car_start=car_start, indices=indices)

    def set_pad_state(
        self,
        pad_is_active: Optional[Any] = None,
        pad_cooldown: Optional[Any] = None,
        env_start: int = 0,
        indices: Optional[Any] = None,
    ) -> None:
        """Set boost-pad states directly in GPU VRAM."""
        sim_env = self._require_open()
        if isinstance(pad_is_active, torch.Tensor):
            if pad_is_active.device != self._device:
                raise ValueError(f"pad_is_active must be on {self._device}, got {pad_is_active.device}.")
            pad_is_active = pad_is_active.to(dtype=torch.uint8).contiguous()
        if isinstance(pad_cooldown, torch.Tensor):
            if pad_cooldown.device != self._device:
                raise ValueError(f"pad_cooldown must be on {self._device}, got {pad_cooldown.device}.")
            pad_cooldown = pad_cooldown.to(dtype=torch.float32).contiguous()
        if isinstance(indices, torch.Tensor):
            if indices.device != self._device:
                raise ValueError(f"indices must be on {self._device}, got {indices.device}.")
            indices = indices.to(dtype=torch.int32).contiguous()
        sim_env.set_pad_state(
            pad_is_active=pad_is_active,
            pad_cooldown=pad_cooldown,
            env_start=env_start,
            indices=indices,
        )

    def close(self) -> None:
        """Release underlying ``RocketSimBatchedEnv`` simulator resources."""
        if self._sim_env is not None:
            self._sim_env.close()
            self._sim_env = None


__all__ = ["BatchedTransitionEngine"]
