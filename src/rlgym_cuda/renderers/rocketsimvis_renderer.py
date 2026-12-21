"""UDP renderer for RocketSimVis consuming a single arena from :class:`BatchedState`.

UDP JSON Schema
---------------
Each :meth:`RocketSimVisRenderer.render` call slices only ``env_idx`` to CPU
(keeping all remaining ``num_envs - 1`` arenas untouched on ``cuda:0``),
serializes it as UTF-8 JSON, and transmits it over ``socket.SOCK_DGRAM`` to
``(host, port)``::

    {
        "gamemode": "soccar",
        "ball_phys": {
            "pos": [x, y, z],
            "forward": [fx, fy, fz],       # omitted when send_rotation=False
            "up": [ux, uy, uz],            # omitted when send_rotation=False
            "vel": [vx, vy, vz],
            "ang_vel": [wx, wy, wz]
        },
        "cars": [
            {
                "team_num": 0,             # 0 = Blue, 1 = Orange
                "phys": {
                    "pos": [x, y, z],
                    "forward": [fx, fy, fz],   # omitted when send_rotation=False
                    "up": [ux, uy, uz],        # omitted when send_rotation=False
                    "vel": [vx, vy, vz],
                    "ang_vel": [wx, wy, wz]
                },
                "boost_amount": 33.333332,     # float in [0.0, 100.0] from car_obs[..., 13]
                "on_ground": true,
                "is_demoed": false,
                "has_flipped_or_double_jumped": false
            }
        ],
        "boost_pad_states": [true, false, ...]  # 34 bools in RLGym order; omitted when send_boost_pads=False
    }
"""

from __future__ import annotations

import json
import socket
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..api.contracts import Renderer
from ..api.state import BatchedState
from ..common_values import BLUE_TO_RLGYM_PAD_ORDER


def _quat_to_forward_up(quat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize ``(w, x, y, z)`` quaternions ``[..., 4]`` and return ``(forward, up)``."""
    q_norm = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q_norm.unbind(dim=-1)

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    forward = torch.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy + wz),
            2.0 * (xz - wy),
        ),
        dim=-1,
    )
    up = torch.stack(
        (
            2.0 * (xz + wy),
            2.0 * (yz - wx),
            1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    )
    return forward, up


def _build_phys_dict(
    pos: List[float],
    vel: List[float],
    ang_vel: List[float],
    forward: Optional[List[float]] = None,
    up: Optional[List[float]] = None,
) -> Dict[str, List[float]]:
    """Build a RocketSimVis ``PhysicsState`` payload dictionary."""
    phys: Dict[str, List[float]] = {
        "pos": pos,
        "vel": vel,
        "ang_vel": ang_vel,
    }
    if forward is not None and up is not None:
        phys["forward"] = forward
        phys["up"] = up
    return phys


class RocketSimVisRenderer(Renderer[BatchedState]):
    """UDP JSON renderer compatible with ``RocketSimVis`` for a single arena index.

    Extracts only ``env_idx`` from GPU VRAM to host CPU on each :meth:`render`
    call, leaving all other arenas untouched on ``state.device``.

    UDP JSON Schema
    ---------------
    - ``gamemode`` (``str``): Game mode identifier (e.g. ``"soccar"``).
    - ``ball_phys`` (``dict``): Ball ``pos``, ``vel``, ``ang_vel`` (3-float lists)
      plus ``forward`` and ``up`` unit vectors when ``send_rotation=True``.
    - ``cars`` (``list[dict]``): Per-car entries with ``team_num`` (``0`` Blue /
      ``1`` Orange), ``phys`` (same fields as ``ball_phys``), ``boost_amount``
      (``float`` in ``[0, 100]`` directly from ``car_obs[..., 13]``),
      ``on_ground`` (``bool``), ``is_demoed`` (``bool``), and
      ``has_flipped_or_double_jumped`` (``bool``).
    - ``boost_pad_states`` (``list[bool]``): 34 booleans reordered into RLGym
      ``BOOST_LOCATIONS`` order via ``BLUE_TO_RLGYM_PAD_ORDER`` when
      ``send_boost_pads=True``.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9273,
        env_idx: int = 0,
        gamemode: str = "soccar",
        send_boost_pads: bool = True,
        send_rotation: bool = True,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"host must be a non-empty string, got {host!r}.")
        if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
            raise ValueError(f"port must be an integer in [1, 65535], got {port!r}.")
        if not isinstance(env_idx, int) or isinstance(env_idx, bool) or env_idx < 0:
            raise ValueError(f"env_idx must be a non-negative integer, got {env_idx!r}.")
        if not isinstance(gamemode, str) or not gamemode.strip():
            raise ValueError(f"gamemode must be a non-empty string, got {gamemode!r}.")

        self.host: str = host.strip()
        self.port: int = port
        self.env_idx: int = env_idx
        self.gamemode: str = gamemode.strip()
        self.send_boost_pads: bool = bool(send_boost_pads)
        self.send_rotation: bool = bool(send_rotation)
        self._sock: Optional[socket.socket] = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def render(self, state: BatchedState, shared_info: Dict[str, Any]) -> Dict[str, Any]:
        """Serialize ``state`` at ``self.env_idx`` to RocketSimVis JSON and send via UDP.

        Returns the constructed payload dictionary. Raises :class:`RuntimeError` if
        called after :meth:`close`, or :class:`IndexError` if ``self.env_idx >= state.num_envs``.
        """
        if self._sock is None:
            raise RuntimeError("RocketSimVisRenderer is closed.")
        idx = self.env_idx
        if idx >= state.num_envs:
            raise IndexError(
                f"env_idx={idx} is out of bounds for BatchedState with num_envs={state.num_envs}."
            )

        # Transfer only the single rendered arena from GPU VRAM to CPU.
        ball_cpu = state.ball_obs[idx].detach().cpu().to(dtype=torch.float32)
        cars_cpu = state.car_obs[idx].detach().cpu().to(dtype=torch.float32)
        team_ids_cpu: List[int] = state.team_ids[idx].detach().cpu().tolist()
        on_ground_cpu: List[Any] = state.on_ground[idx].detach().cpu().tolist()
        is_demoed_cpu: List[Any] = state.is_demoed[idx].detach().cpu().tolist()
        has_flipped_cpu: List[Any] = state.has_flipped[idx].detach().cpu().tolist()

        ball_list: List[float] = ball_cpu.tolist()
        cars_list: List[List[float]] = cars_cpu.tolist()

        ball_forward: Optional[List[float]] = None
        ball_up: Optional[List[float]] = None
        car_forwards: Optional[List[List[float]]] = None
        car_ups: Optional[List[List[float]]] = None

        if self.send_rotation:
            ball_f_t, ball_u_t = _quat_to_forward_up(ball_cpu[6:10])
            ball_forward = ball_f_t.tolist()
            ball_up = ball_u_t.tolist()

            car_f_t, car_u_t = _quat_to_forward_up(cars_cpu[:, 6:10])
            car_forwards = car_f_t.tolist()
            car_ups = car_u_t.tolist()

        payload: Dict[str, Any] = {
            "gamemode": self.gamemode,
            "ball_phys": _build_phys_dict(
                pos=ball_list[0:3],
                vel=ball_list[3:6],
                ang_vel=ball_list[10:13],
                forward=ball_forward,
                up=ball_up,
            ),
            "cars": [
                {
                    "team_num": int(team_ids_cpu[car_i]),
                    "phys": _build_phys_dict(
                        pos=car_row[0:3],
                        vel=car_row[3:6],
                        ang_vel=car_row[10:13],
                        forward=car_forwards[car_i] if car_forwards is not None else None,
                        up=car_ups[car_i] if car_ups is not None else None,
                    ),
                    "boost_amount": float(car_row[13]),
                    "on_ground": bool(on_ground_cpu[car_i]),
                    "is_demoed": bool(is_demoed_cpu[car_i]),
                    "has_flipped_or_double_jumped": bool(has_flipped_cpu[car_i]),
                }
                for car_i, car_row in enumerate(cars_list)
            ],
        }

        if self.send_boost_pads:
            pad_active_cpu: List[Any] = state.pad_is_active[idx].detach().cpu().tolist()
            payload["boost_pad_states"] = [
                bool(pad_active_cpu[pad_i]) for pad_i in BLUE_TO_RLGYM_PAD_ORDER
            ]

        packet = json.dumps(payload).encode("utf-8")
        self._sock.sendto(packet, (self.host, self.port))
        return payload

    def close(self) -> None:
        """Close the UDP socket idempotently."""
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


__all__ = ["RocketSimVisRenderer"]
