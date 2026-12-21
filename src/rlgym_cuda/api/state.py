"""Zero-copy batched GPU state container over RocketSimBatchedEnv VRAM views."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

_EVENT_NAMES = ("touches", "shots", "saves", "goals", "assists")


@dataclass
class BatchedState:
    """Zero-copy CUDA state container holding DLPack views and pre-allocated step deltas.

    All tensors live on ``device`` (default ``cuda:0``). Calling :meth:`refresh`
    updates the DLPack view references in place without allocating new buffers.
    """

    num_envs: int
    cars_per_env: int
    device: torch.device

    car_obs: torch.Tensor
    ball_obs: torch.Tensor

    boost: torch.Tensor
    on_ground: torch.Tensor
    has_flipped: torch.Tensor
    has_flip: torch.Tensor
    is_demoed: torch.Tensor
    demo_respawn_timer: torch.Tensor
    is_supersonic: torch.Tensor
    ball_touched: torch.Tensor
    ball_hit_is_valid: torch.Tensor

    pad_is_active: torch.Tensor
    pad_cooldown: torch.Tensor

    is_goal: torch.Tensor
    scoring_team: torch.Tensor
    is_out_of_bounds: torch.Tensor
    tick_count: torch.Tensor

    step_touches: torch.Tensor
    step_shots: torch.Tensor
    step_saves: torch.Tensor
    step_goals: torch.Tensor
    step_assists: torch.Tensor

    total_touches: torch.Tensor
    total_shots: torch.Tensor
    total_saves: torch.Tensor
    total_goals: torch.Tensor
    total_assists: torch.Tensor

    delta_touches: torch.Tensor
    delta_shots: torch.Tensor
    delta_saves: torch.Tensor
    delta_goals: torch.Tensor
    delta_assists: torch.Tensor

    team_ids: torch.Tensor

    _prev_total_touches: Optional[torch.Tensor] = field(default=None, repr=False)
    _prev_total_shots: Optional[torch.Tensor] = field(default=None, repr=False)
    _prev_total_saves: Optional[torch.Tensor] = field(default=None, repr=False)
    _prev_total_goals: Optional[torch.Tensor] = field(default=None, repr=False)
    _prev_total_assists: Optional[torch.Tensor] = field(default=None, repr=False)

    _scratch_total_touches: Optional[torch.Tensor] = field(default=None, repr=False)
    _scratch_total_shots: Optional[torch.Tensor] = field(default=None, repr=False)
    _scratch_total_saves: Optional[torch.Tensor] = field(default=None, repr=False)
    _scratch_total_goals: Optional[torch.Tensor] = field(default=None, repr=False)
    _scratch_total_assists: Optional[torch.Tensor] = field(default=None, repr=False)

    _prev_totals: Optional[torch.Tensor] = field(default=None, repr=False)
    _scratch_totals: Optional[torch.Tensor] = field(default=None, repr=False)
    _deltas_buf: Optional[torch.Tensor] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        shape = (self.num_envs, self.cars_per_env)
        if self._prev_totals is None and all(
            getattr(self, f"_prev_total_{name}") is None for name in _EVENT_NAMES
        ):
            self._prev_totals = torch.empty((5, *shape), dtype=torch.int64, device=self.device)
            self._copy_totals_into(self._prev_totals)
            for idx, name in enumerate(_EVENT_NAMES):
                setattr(self, f"_prev_total_{name}", self._prev_totals[idx])
        else:
            for name in _EVENT_NAMES:
                prev_attr = f"_prev_total_{name}"
                if getattr(self, prev_attr) is None:
                    buf = torch.empty(shape, dtype=torch.int64, device=self.device)
                    buf.copy_(getattr(self, f"total_{name}"))
                    setattr(self, prev_attr, buf)

        if self._scratch_totals is None and all(
            getattr(self, f"_scratch_total_{name}") is None for name in _EVENT_NAMES
        ):
            self._scratch_totals = torch.empty((5, *shape), dtype=torch.int64, device=self.device)
            for idx, name in enumerate(_EVENT_NAMES):
                setattr(self, f"_scratch_total_{name}", self._scratch_totals[idx])
        else:
            for name in _EVENT_NAMES:
                scratch_attr = f"_scratch_total_{name}"
                if getattr(self, scratch_attr) is None:
                    setattr(self, scratch_attr, torch.empty(shape, dtype=torch.int64, device=self.device))

    @classmethod
    def from_views(
        cls,
        num_envs: int,
        cars_per_env: int,
        device: torch.device,
        car_obs: torch.Tensor,
        info: Dict[str, Any],
    ) -> "BatchedState":
        """Construct a :class:`BatchedState` from initial ``RocketSimBatchedEnv`` views."""
        team_row = (torch.arange(cars_per_env, device=device, dtype=torch.uint8) % 2)
        team_ids = team_row.unsqueeze(0).expand(num_envs, cars_per_env).contiguous()

        deltas_buf = torch.zeros((5, num_envs, cars_per_env), dtype=torch.int64, device=device)

        return cls(
            num_envs=num_envs,
            cars_per_env=cars_per_env,
            device=device,
            car_obs=car_obs,
            ball_obs=info["ball"],
            boost=info["boost"],
            on_ground=info["on_ground"],
            has_flipped=info["has_flipped"],
            has_flip=info["has_flip"],
            is_demoed=info["is_demoed"],
            demo_respawn_timer=info["demo_respawn_timer"],
            is_supersonic=info["is_supersonic"],
            ball_touched=info["ball_touched"],
            ball_hit_is_valid=info["ball_hit_is_valid"],
            pad_is_active=info["pad_is_active"],
            pad_cooldown=info["pad_cooldown"],
            is_goal=info["is_goal"],
            scoring_team=info["scoring_team"],
            is_out_of_bounds=info["is_out_of_bounds"],
            tick_count=info["tick_count"],
            step_touches=info["step_touches"],
            step_shots=info["step_shots"],
            step_saves=info["step_saves"],
            step_goals=info["step_goals"],
            step_assists=info["step_assists"],
            total_touches=info["total_touches"],
            total_shots=info["total_shots"],
            total_saves=info["total_saves"],
            total_goals=info["total_goals"],
            total_assists=info["total_assists"],
            delta_touches=deltas_buf[0],
            delta_shots=deltas_buf[1],
            delta_saves=deltas_buf[2],
            delta_goals=deltas_buf[3],
            delta_assists=deltas_buf[4],
            team_ids=team_ids,
            _deltas_buf=deltas_buf,
        )

    @property
    def car_pos(self) -> torch.Tensor:
        """Zero-copy car position view ``[N, C, 3]`` (x, y, z)."""
        return self.car_obs[..., 0:3]

    @property
    def car_vel(self) -> torch.Tensor:
        """Zero-copy car linear velocity view ``[N, C, 3]`` (vx, vy, vz)."""
        return self.car_obs[..., 3:6]

    @property
    def car_quat(self) -> torch.Tensor:
        """Zero-copy car orientation quaternion view ``[N, C, 4]`` (w, x, y, z)."""
        return self.car_obs[..., 6:10]

    @property
    def car_ang_vel(self) -> torch.Tensor:
        """Zero-copy car angular velocity view ``[N, C, 3]`` (wx, wy, wz)."""
        return self.car_obs[..., 10:13]

    @property
    def ball_pos(self) -> torch.Tensor:
        """Zero-copy ball position view ``[N, 3]`` (x, y, z)."""
        return self.ball_obs[..., 0:3]

    @property
    def ball_vel(self) -> torch.Tensor:
        """Zero-copy ball linear velocity view ``[N, 3]`` (vx, vy, vz)."""
        return self.ball_obs[..., 3:6]

    @property
    def ball_quat(self) -> torch.Tensor:
        """Zero-copy ball orientation quaternion view ``[N, 4]`` (w, x, y, z)."""
        return self.ball_obs[..., 6:10]

    @property
    def ball_ang_vel(self) -> torch.Tensor:
        """Zero-copy ball angular velocity view ``[N, 3]`` (wx, wy, wz)."""
        return self.ball_obs[..., 10:13]

    @property
    def flip_available(self) -> torch.Tensor:
        """Boolean flip availability ``[N, C]`` (``has_flipped == 0``)."""
        return self.has_flipped == 0

    def _copy_totals_into(self, dst: torch.Tensor) -> None:
        torch.stack(
            (
                self.total_touches,
                self.total_shots,
                self.total_saves,
                self.total_goals,
                self.total_assists,
            ),
            dim=0,
            out=dst,
        )

    def snapshot_totals(self) -> None:
        """Copy current cumulative ``total_*`` uint32 counters into int64 ``_prev_total_*`` buffers."""
        if self._prev_totals is not None:
            self._copy_totals_into(self._prev_totals)
            return
        self._prev_total_touches.copy_(self.total_touches)  # type: ignore[union-attr]
        self._prev_total_shots.copy_(self.total_shots)  # type: ignore[union-attr]
        self._prev_total_saves.copy_(self.total_saves)  # type: ignore[union-attr]
        self._prev_total_goals.copy_(self.total_goals)  # type: ignore[union-attr]
        self._prev_total_assists.copy_(self.total_assists)  # type: ignore[union-attr]

    def reset_deltas(self, env_mask: Optional[torch.Tensor] = None) -> None:
        """Reset ``delta_*`` to 0 and align ``_prev_total_*`` with current ``total_*``.

        When ``env_mask`` (``[N]`` bool) is given, only masked arenas are cleared and
        re-baselined; active arenas keep their current ``delta_*`` and ``_prev_total_*``.
        """
        if env_mask is None:
            if self._deltas_buf is not None:
                self._deltas_buf.zero_()
            else:
                self.delta_touches.zero_()
                self.delta_shots.zero_()
                self.delta_saves.zero_()
                self.delta_goals.zero_()
                self.delta_assists.zero_()
            self.snapshot_totals()
            return

        if (
            self._deltas_buf is not None
            and self._prev_totals is not None
            and self._scratch_totals is not None
        ):
            mask_3d = env_mask.view(1, self.num_envs, 1)
            self._deltas_buf.masked_fill_(mask_3d, 0)
            self._copy_totals_into(self._scratch_totals)
            torch.where(mask_3d, self._scratch_totals, self._prev_totals, out=self._prev_totals)
            return

        mask_2d = env_mask.unsqueeze(1)
        for name in _EVENT_NAMES:
            delta: torch.Tensor = getattr(self, f"delta_{name}")
            total: torch.Tensor = getattr(self, f"total_{name}")
            prev: torch.Tensor = getattr(self, f"_prev_total_{name}")
            scratch: torch.Tensor = getattr(self, f"_scratch_total_{name}")

            delta.masked_fill_(mask_2d, 0)
            scratch.copy_(total)
            torch.where(mask_2d, scratch, prev, out=prev)

    def update_deltas(self) -> None:
        """Compute ``delta_* = total_* - _prev_total_*`` in place on GPU."""
        if (
            self._deltas_buf is not None
            and self._prev_totals is not None
            and self._scratch_totals is not None
        ):
            self._copy_totals_into(self._scratch_totals)
            torch.sub(self._scratch_totals, self._prev_totals, out=self._deltas_buf)
            return

        for name in _EVENT_NAMES:
            total: torch.Tensor = getattr(self, f"total_{name}")
            prev: torch.Tensor = getattr(self, f"_prev_total_{name}")
            scratch: torch.Tensor = getattr(self, f"_scratch_total_{name}")
            delta: torch.Tensor = getattr(self, f"delta_{name}")
            scratch.copy_(total)
            torch.sub(scratch, prev, out=delta)

    def refresh(
        self,
        car_obs: torch.Tensor,
        info: Dict[str, Any],
        compute_deltas: bool = True,
    ) -> None:
        """Refresh DLPack tensor views in place and optionally update ``delta_*`` buffers."""
        self.car_obs = car_obs
        self.ball_obs = info["ball"]
        self.boost = info["boost"]
        self.on_ground = info["on_ground"]
        self.has_flipped = info["has_flipped"]
        self.has_flip = info["has_flip"]
        self.is_demoed = info["is_demoed"]
        self.demo_respawn_timer = info["demo_respawn_timer"]
        self.is_supersonic = info["is_supersonic"]
        self.ball_touched = info["ball_touched"]
        self.ball_hit_is_valid = info["ball_hit_is_valid"]
        self.pad_is_active = info["pad_is_active"]
        self.pad_cooldown = info["pad_cooldown"]
        self.is_goal = info["is_goal"]
        self.scoring_team = info["scoring_team"]
        self.is_out_of_bounds = info["is_out_of_bounds"]
        self.tick_count = info["tick_count"]

        self.step_touches = info["step_touches"]
        self.step_shots = info["step_shots"]
        self.step_saves = info["step_saves"]
        self.step_goals = info["step_goals"]
        self.step_assists = info["step_assists"]

        self.total_touches = info["total_touches"]
        self.total_shots = info["total_shots"]
        self.total_saves = info["total_saves"]
        self.total_goals = info["total_goals"]
        self.total_assists = info["total_assists"]

        if compute_deltas:
            self.update_deltas()


__all__ = ["BatchedState"]
