"""Vectorized GPU DefaultObs builder for RLGym-CUDA."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from ..api.contracts import ObsBuilder
from ..api.state import BatchedState
from ..common_values import (
    BLUE_TO_RLGYM_PAD_ORDER,
    MAX_BOOST_PADS,
    ORANGE_TO_RLGYM_PAD_ORDER,
)

CAR_FEAT_DIM: int = 21
GLOBAL_FEAT_DIM: int = 9 + MAX_BOOST_PADS  # 9 ball scalars + 34 pad cooldowns = 43


class DefaultObs(ObsBuilder[int, torch.Tensor, BatchedState, Tuple[str, int]]):
    """Vectorized zero-copy GPU observation builder mirroring RLGym's ``DefaultObs``.

    Builds ``float32[N, C, obs_dim]`` ego-centric observations on ``state.device``
    with Orange-team ``[-1, -1, 1]`` spatial/vector inversion and RLGym boost-pad
    reordering.

    Exact per-ego-car feature layout (``obs_dim = 43 + 21 * num_car_slots``):

    - ``[0:3]``   Ball position ``* pos_coef`` (ego-team inverted)
    - ``[3:6]``   Ball linear velocity ``* lin_vel_coef`` (ego-team inverted)
    - ``[6:9]``   Ball angular velocity ``* ang_vel_coef`` (ego-team inverted)
    - ``[9:43]``  Boost pad cooldown timers ``* pad_timer_coef`` (``34`` pads in
      RLGym ``BOOST_LOCATIONS`` order: ``BLUE_TO_RLGYM_PAD_ORDER`` for Blue,
      ``ORANGE_TO_RLGYM_PAD_ORDER`` for Orange)
    - ``[43:64]`` Ego car (``self``) 21-dim block (ego-team inverted):
      ``pos(0:3) * pos_coef``, ``forward(3:6)``, ``up(6:9)``,
      ``vel(9:12) * lin_vel_coef``, ``ang_vel(12:15) * ang_vel_coef``,
      ``boost(15) * boost_coef``, ``demo_respawn_timer(16)``,
      ``on_ground(17)``, ``has_flip(18)`` (``1.0`` if ``has_flipped == 0``),
      ``is_demoed(19)``, ``is_supersonic(20)``
    - ``[64 : 64 + 21 * num_ally_slots]`` Teammate 21-dim blocks (ego-team inverted).
      When ``zero_padding is not None``, ``num_ally_slots = zero_padding - 1``
      and unused slots are zero-padded; otherwise all same-team non-self cars.
    - ``[64 + 21 * num_ally_slots : obs_dim]`` Opponent 21-dim blocks (ego-team
      inverted). When ``zero_padding is not None``, ``num_opp_slots = zero_padding``
      and unused slots are zero-padded; otherwise all opposing-team cars.

    Total ``obs_dim``:
    - ``43 + 21 * (2 * zero_padding)`` when ``zero_padding is not None`` (e.g. ``169`` for ``3``).
    - ``43 + 21 * cars_per_env`` when ``zero_padding is None`` (e.g. ``64`` for 1v0,
      ``85`` for 1v1, ``106`` for 2v1, ``127`` for 2v2, ``169`` for 3v3).
    """

    def __init__(
        self,
        zero_padding: Optional[int] = 3,
        cars_per_env: Optional[int] = None,
        pos_coef: float = 1.0 / 2300.0,
        ang_coef: float = 1.0 / math.pi,
        lin_vel_coef: float = 1.0 / 2300.0,
        ang_vel_coef: float = 1.0 / math.pi,
        pad_timer_coef: float = 1.0 / 10.0,
        boost_coef: float = 1.0 / 100.0,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        if zero_padding is not None and zero_padding < 1:
            raise ValueError(f"zero_padding must be >= 1 or None, got {zero_padding}.")
        if cars_per_env is not None and not (1 <= cars_per_env <= 8):
            raise ValueError(f"cars_per_env must be in [1, 8] or None, got {cars_per_env}.")

        self.zero_padding = zero_padding
        self._cars_per_env: Optional[int] = cars_per_env
        self.POS_COEF = float(pos_coef)
        self.ANG_COEF = float(ang_coef)
        self.LIN_VEL_COEF = float(lin_vel_coef)
        self.ANG_VEL_COEF = float(ang_vel_coef)
        self.PAD_TIMER_COEF = float(pad_timer_coef)
        self.BOOST_COEF = float(boost_coef)

        req_device = torch.device(device)
        if req_device.type == "cuda" and req_device.index is None and torch.cuda.is_available():
            req_device = torch.device("cuda", torch.cuda.current_device())
        self.device = req_device

        self._cached_cars_per_env: Optional[int] = None
        self._cached_device: Optional[torch.device] = None

        self._blue_pad_order: Optional[torch.Tensor] = None
        self._orange_pad_order: Optional[torch.Tensor] = None
        self._pad_order_per_car: Optional[torch.Tensor] = None
        self._car_teams: Optional[torch.Tensor] = None
        self._ball_inv_per_car: Optional[torch.Tensor] = None
        self._ball_scale_inv: Optional[torch.Tensor] = None
        self._car_inv_vec: Optional[torch.Tensor] = None
        self._car_scale: Optional[torch.Tensor] = None
        self._self_car_inv_mask: Optional[torch.Tensor] = None
        self._self_car_scale_inv: Optional[torch.Tensor] = None
        self._orange_car_scale_inv: Optional[torch.Tensor] = None
        self._self_indices: Optional[torch.Tensor] = None
        self._other_indices: Optional[torch.Tensor] = None
        self._ally_indices: Optional[torch.Tensor] = None
        self._ally_mask: Optional[torch.Tensor] = None
        self._opp_indices: Optional[torch.Tensor] = None
        self._opp_mask: Optional[torch.Tensor] = None

        if cars_per_env is not None:
            self._validate_team_capacity(cars_per_env)
            if self.device.type != "cuda" or torch.cuda.is_available():
                self._ensure_topology(cars_per_env, self.device)

    def _validate_team_capacity(self, cars_per_env: int) -> None:
        if self.zero_padding is not None:
            max_team_cars = (cars_per_env + 1) // 2
            if max_team_cars > self.zero_padding:
                raise ValueError(
                    f"cars_per_env={cars_per_env} requires max_team_cars={max_team_cars}, "
                    f"which exceeds zero_padding={self.zero_padding}."
                )

    def _ensure_topology(self, cars_per_env: int, device: torch.device) -> None:
        if self._cached_cars_per_env == cars_per_env and self._cached_device == device:
            return

        self._validate_team_capacity(cars_per_env)
        self._cars_per_env = cars_per_env
        self._cached_cars_per_env = cars_per_env
        self._cached_device = device
        self.device = device

        self._blue_pad_order = torch.tensor(BLUE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=device)
        self._orange_pad_order = torch.tensor(ORANGE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=device)

        car_teams = [c % 2 for c in range(cars_per_env)]
        self._car_teams = torch.tensor(car_teams, dtype=torch.long, device=device)
        self._pad_order_per_car = torch.stack(
            [self._orange_pad_order if t == 1 else self._blue_pad_order for t in car_teams],
            dim=0,
        )  # [C, 34]
        self._self_indices = torch.arange(cars_per_env, dtype=torch.long, device=device)

        inv_9 = torch.tensor([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0], dtype=torch.float32, device=device)
        ones_9 = torch.ones((9,), dtype=torch.float32, device=device)
        ball_inv_rows = [inv_9 if t == 1 else ones_9 for t in car_teams]
        self._ball_inv_per_car = torch.stack(ball_inv_rows, dim=0).unsqueeze(0)  # [1, C, 9]
        ball_scale = torch.tensor(
            [self.POS_COEF] * 3 + [self.LIN_VEL_COEF] * 3 + [self.ANG_VEL_COEF] * 3,
            dtype=torch.float32,
            device=device,
        ).view(1, 1, 9)
        self._ball_scale_inv = self._ball_inv_per_car * ball_scale  # [1, C, 9]

        car_inv_vec = torch.tensor(
            [
                -1.0, -1.0, 1.0,  # pos
                -1.0, -1.0, 1.0,  # forward
                -1.0, -1.0, 1.0,  # up
                -1.0, -1.0, 1.0,  # vel
                -1.0, -1.0, 1.0,  # ang_vel
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # scalars
            ],
            dtype=torch.float32,
            device=device,
        )
        self._car_inv_vec = car_inv_vec
        car_scale = torch.tensor(
            [self.POS_COEF] * 3
            + [1.0] * 6
            + [self.LIN_VEL_COEF] * 3
            + [self.ANG_VEL_COEF] * 3
            + [self.BOOST_COEF]
            + [1.0] * 5,
            dtype=torch.float32,
            device=device,
        ).view(1, 1, CAR_FEAT_DIM)
        self._car_scale = car_scale
        ones_21 = torch.ones((CAR_FEAT_DIM,), dtype=torch.float32, device=device)
        self_inv_rows = [car_inv_vec if t == 1 else ones_21 for t in car_teams]
        self._self_car_inv_mask = torch.stack(self_inv_rows, dim=0).unsqueeze(0)  # [1, C, 21]
        self._self_car_scale_inv = self._self_car_inv_mask * car_scale  # [1, C, 21]
        self._orange_car_scale_inv = car_inv_vec.view(1, 1, CAR_FEAT_DIM) * car_scale  # [1, 1, 21]

        if self.zero_padding is None:
            other_rows: List[List[int]] = []
            for c in range(cars_per_env):
                t_c = car_teams[c]
                allies = [j for j in range(cars_per_env) if j != c and car_teams[j] == t_c]
                opponents = [j for j in range(cars_per_env) if car_teams[j] != t_c]
                other_rows.append(allies + opponents)
            self._other_indices = torch.tensor(other_rows, dtype=torch.long, device=device)  # [C, C-1]
            self._ally_indices = None
            self._ally_mask = None
            self._opp_indices = None
            self._opp_mask = None
        else:
            ally_slots = self.zero_padding - 1
            opp_slots = self.zero_padding
            ally_idx_rows: List[List[int]] = []
            ally_mask_rows: List[List[float]] = []
            opp_idx_rows: List[List[int]] = []
            opp_mask_rows: List[List[float]] = []

            for c in range(cars_per_env):
                t_c = car_teams[c]
                allies = [j for j in range(cars_per_env) if j != c and car_teams[j] == t_c]
                opponents = [j for j in range(cars_per_env) if car_teams[j] != t_c]

                a_pad = ally_slots - len(allies)
                o_pad = opp_slots - len(opponents)
                ally_idx_rows.append(allies + [0] * a_pad)
                ally_mask_rows.append([1.0] * len(allies) + [0.0] * a_pad)
                opp_idx_rows.append(opponents + [0] * o_pad)
                opp_mask_rows.append([1.0] * len(opponents) + [0.0] * o_pad)

            self._other_indices = None
            self._ally_indices = torch.tensor(ally_idx_rows, dtype=torch.long, device=device)  # [C, P-1]
            self._ally_mask = (
                torch.tensor(ally_mask_rows, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .unsqueeze(-1)
            )  # [1, C, P-1, 1]
            self._opp_indices = torch.tensor(opp_idx_rows, dtype=torch.long, device=device)  # [C, P]
            self._opp_mask = (
                torch.tensor(opp_mask_rows, dtype=torch.float32, device=device)
                .unsqueeze(0)
                .unsqueeze(-1)
            )  # [1, C, P, 1]

    def get_obs_space(self, agent: int = 0) -> Tuple[str, int]:
        """Return ``("real", obs_dim)`` or ``("real", -1)`` if dynamic size is unknown."""
        if self.zero_padding is not None:
            return ("real", GLOBAL_FEAT_DIM + CAR_FEAT_DIM * (2 * self.zero_padding))
        if self._cars_per_env is not None:
            return ("real", GLOBAL_FEAT_DIM + CAR_FEAT_DIM * self._cars_per_env)
        return ("real", -1)

    def reset(
        self,
        initial_state: BatchedState,
        shared_info: Dict[str, Any],
        env_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Cache static car-topology index/mask tensors on ``initial_state.device``."""
        self._ensure_topology(initial_state.cars_per_env, initial_state.device)

    def build_obs(self, state: BatchedState, shared_info: Dict[str, Any]) -> torch.Tensor:
        """Build ``float32[N, C, obs_dim]`` ego-centric observations on ``state.device``."""
        n = state.num_envs
        c = state.cars_per_env
        self._ensure_topology(c, state.device)

        assert self._pad_order_per_car is not None
        assert self._car_teams is not None
        assert self._ball_scale_inv is not None
        assert self._car_scale is not None
        assert self._self_car_scale_inv is not None
        assert self._orange_car_scale_inv is not None

        # 1. Ball [N, C, 9] (scaled & ego-team inverted)
        ball_raw = torch.cat((state.ball_obs[..., 0:6], state.ball_obs[..., 10:13]), dim=-1)
        ball_obs = ball_raw.unsqueeze(1) * self._ball_scale_inv

        # 2. Boost pads [N, C, 34] (team-ordered in single gather)
        pad_cd = state.pad_cooldown * self.PAD_TIMER_COEF
        pads_obs = pad_cd[:, self._pad_order_per_car]  # [N, C, 34]

        # 3. Per-car 21-dim features in Blue (world) frame [N, C, 21]
        quat = state.car_quat
        w, x, y, z = quat.unbind(dim=-1)
        x2, y2, z2 = (quat[..., 1:4] * 2.0).unbind(dim=-1)
        xx2 = x * x2
        yy2 = y * y2
        zz2 = z * z2
        xy2 = x * y2
        xz2 = x * z2
        yz2 = y * z2
        wx2 = w * x2
        wy2 = w * y2
        wz2 = w * z2

        forward_up = torch.stack(
            (
                1.0 - (yy2 + zz2),
                xy2 + wz2,
                xz2 - wy2,
                xz2 + wy2,
                yz2 - wx2,
                1.0 - (xx2 + yy2),
            ),
            dim=-1,
        )

        flags = torch.stack(
            (
                state.on_ground,
                state.has_flipped == 0,
                state.is_demoed,
                state.is_supersonic,
            ),
            dim=-1,
        ).to(dtype=torch.float32)

        cars_raw = torch.cat(
            (
                state.car_pos,
                forward_up,
                state.car_vel,
                state.car_ang_vel,
                state.boost.unsqueeze(-1),
                state.demo_respawn_timer.unsqueeze(-1),
                flags,
            ),
            dim=-1,
        )  # [N, C, 21]

        self_obs = cars_raw * self._self_car_scale_inv  # [N, C, 21]

        # If C == 1 and zero_padding is None, there are no allies or opponents to gather.
        if self.zero_padding is None:
            if c == 1:
                return torch.cat((ball_obs, pads_obs, self_obs), dim=-1)

            cars_blue = cars_raw * self._car_scale
            cars_orange = cars_raw * self._orange_car_scale_inv
            if c == 2:
                # 1v1 fast path: Blue car 0 sees Orange car 1 in Blue frame;
                # Orange car 1 sees Blue car 0 in Orange frame.
                others_flat = torch.stack((cars_blue[:, 1, :], cars_orange[:, 0, :]), dim=1)
                return torch.cat((ball_obs, pads_obs, self_obs, others_flat), dim=-1)

            assert self._other_indices is not None
            cars_by_team = torch.stack((cars_blue, cars_orange), dim=1)  # [N, 2, C, 21]
            others = cars_by_team[:, self._car_teams.unsqueeze(1), self._other_indices, :]  # [N, C, C-1, 21]
            others_flat = others.reshape(n, c, (c - 1) * CAR_FEAT_DIM)
            return torch.cat((ball_obs, pads_obs, self_obs, others_flat), dim=-1)

        assert self._ally_indices is not None and self._ally_mask is not None
        assert self._opp_indices is not None and self._opp_mask is not None

        cars_blue = cars_raw * self._car_scale
        cars_orange = cars_raw * self._orange_car_scale_inv
        cars_by_team = torch.stack((cars_blue, cars_orange), dim=1)  # [N, 2, C, 21]
        team_idx = self._car_teams.unsqueeze(1)

        opponents = cars_by_team[:, team_idx, self._opp_indices, :] * self._opp_mask
        opponents_flat = opponents.reshape(n, c, self.zero_padding * CAR_FEAT_DIM)

        if self.zero_padding > 1:
            allies = cars_by_team[:, team_idx, self._ally_indices, :] * self._ally_mask
            allies_flat = allies.reshape(n, c, (self.zero_padding - 1) * CAR_FEAT_DIM)
            return torch.cat((ball_obs, pads_obs, self_obs, allies_flat, opponents_flat), dim=-1)

        return torch.cat((ball_obs, pads_obs, self_obs, opponents_flat), dim=-1)


__all__ = ["CAR_FEAT_DIM", "DefaultObs", "GLOBAL_FEAT_DIM"]
