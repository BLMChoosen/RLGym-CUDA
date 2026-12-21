"""Black-box acceptance tests for RocketSimVisRenderer on GPU."""

from __future__ import annotations

import json
import math
import socket
from typing import Any, Dict, Tuple

import pytest
import torch

from rlgym_cuda.common_values import BLUE_TO_RLGYM_PAD_ORDER

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda renderer tests",
)

CUDA_DEVICE = torch.device("cuda:0")


def _bind_loopback_udp() -> Tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(2.0)
    return sock, int(sock.getsockname()[1])


def _recv_json(sock: socket.socket) -> Dict[str, Any]:
    data, _ = sock.recvfrom(65536)
    return json.loads(data.decode("utf-8"))


def _assert_vec3_close(actual: Any, expected: torch.Tensor, atol: float = 1e-4) -> None:
    assert isinstance(actual, list) and len(actual) == 3
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in actual)
    actual_t = torch.tensor(actual, dtype=torch.float32, device=expected.device)
    assert torch.allclose(actual_t, expected.to(dtype=torch.float32), atol=atol)


def _assert_unit_ortho(forward: Any, up: Any, atol: float = 1e-4) -> None:
    assert isinstance(forward, list) and len(forward) == 3
    assert isinstance(up, list) and len(up) == 3
    f = torch.tensor(forward, dtype=torch.float32)
    u = torch.tensor(up, dtype=torch.float32)
    assert abs(f.norm().item() - 1.0) < atol
    assert abs(u.norm().item() - 1.0) < atol
    assert abs(torch.dot(f, u).item()) < atol


class TestRocketSimVisRendererIntegration:
    def test_udp_schema_after_reset_and_step_with_auto_reset(self) -> None:
        from rlgym_cuda import GoalCondition, RLGymCudaEnv
        from rlgym_cuda.renderers import RocketSimVisRenderer

        recv_sock, port = _bind_loopback_udp()
        renderer = RocketSimVisRenderer(host="127.0.0.1", port=port, env_idx=1)
        env = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            tick_skip=8,
            termination_cond=GoalCondition(),
            renderer=renderer,
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            env.reset()

            # Snapshot non-rendered arenas (0, 2, 3) and state data pointers before render()
            other_envs = [0, 2, 3]
            ball_before = env.state.ball_obs[other_envs].clone()
            cars_before = env.state.car_obs[other_envs].clone()
            pads_before = env.state.pad_is_active[other_envs].clone()
            ball_ptr = env.state.ball_obs.data_ptr()
            car_ptr = env.state.car_obs.data_ptr()

            ret_reset = env.render()
            pkt_reset = _recv_json(recv_sock)
            assert pkt_reset == ret_reset

            # Non-rendered arenas remain untouched on cuda:0
            assert env.state.ball_obs.device == CUDA_DEVICE
            assert env.state.car_obs.device == CUDA_DEVICE
            assert env.state.ball_obs.data_ptr() == ball_ptr
            assert env.state.car_obs.data_ptr() == car_ptr
            assert torch.equal(env.state.ball_obs[other_envs], ball_before)
            assert torch.equal(env.state.car_obs[other_envs], cars_before)
            assert torch.equal(env.state.pad_is_active[other_envs], pads_before)

            # Verify exact top-level schema after reset()
            assert set(pkt_reset.keys()) == {"gamemode", "ball_phys", "cars", "boost_pad_states"}
            assert pkt_reset["gamemode"] == "soccar"

            ball_phys = pkt_reset["ball_phys"]
            assert set(ball_phys.keys()) == {"pos", "forward", "up", "vel", "ang_vel"}
            _assert_vec3_close(ball_phys["pos"], env.state.ball_obs[1, 0:3])
            _assert_vec3_close(ball_phys["vel"], env.state.ball_obs[1, 3:6])
            _assert_vec3_close(ball_phys["ang_vel"], env.state.ball_obs[1, 10:13])
            _assert_unit_ortho(ball_phys["forward"], ball_phys["up"])

            cars = pkt_reset["cars"]
            assert isinstance(cars, list) and len(cars) == 2
            for car_idx, car_pkt in enumerate(cars):
                assert set(car_pkt.keys()) == {
                    "team_num",
                    "phys",
                    "boost_amount",
                    "on_ground",
                    "is_demoed",
                    "has_flipped_or_double_jumped",
                }
                assert car_pkt["team_num"] == int(env.state.team_ids[1, car_idx].item())
                assert isinstance(car_pkt["boost_amount"], float)
                assert 0.0 <= car_pkt["boost_amount"] <= 100.0
                assert abs(car_pkt["boost_amount"] - float(env.state.car_obs[1, car_idx, 13].item())) < 1e-4
                assert isinstance(car_pkt["on_ground"], bool)
                assert car_pkt["on_ground"] is bool(env.state.on_ground[1, car_idx].item())
                assert isinstance(car_pkt["is_demoed"], bool)
                assert car_pkt["is_demoed"] is bool(env.state.is_demoed[1, car_idx].item())
                assert isinstance(car_pkt["has_flipped_or_double_jumped"], bool)
                assert car_pkt["has_flipped_or_double_jumped"] is bool(env.state.has_flipped[1, car_idx].item())

                c_phys = car_pkt["phys"]
                assert set(c_phys.keys()) == {"pos", "forward", "up", "vel", "ang_vel"}
                _assert_vec3_close(c_phys["pos"], env.state.car_obs[1, car_idx, 0:3])
                _assert_vec3_close(c_phys["vel"], env.state.car_obs[1, car_idx, 3:6])
                _assert_vec3_close(c_phys["ang_vel"], env.state.car_obs[1, car_idx, 10:13])
                _assert_unit_ortho(c_phys["forward"], c_phys["up"])

            pad_states = pkt_reset["boost_pad_states"]
            assert isinstance(pad_states, list) and len(pad_states) == 34
            assert all(isinstance(x, bool) for x in pad_states)
            expected_pads = [
                bool(env.state.pad_is_active[1, pad_i].item()) for pad_i in BLUE_TO_RLGYM_PAD_ORDER
            ]
            assert pad_states == expected_pads

            # Customize pad_is_active on arena 1 and trigger auto_reset on arena 0 while stepping arena 1
            pad_active = env.state.pad_is_active.clone()
            pad_active[1] = 0
            pad_active[1, BLUE_TO_RLGYM_PAD_ORDER[0]] = 1
            pad_active[1, BLUE_TO_RLGYM_PAD_ORDER[17]] = 1
            pad_cd = torch.where(pad_active == 0, 5.0, 0.0).to(dtype=torch.float32)
            env.transition_engine.set_pad_state(pad_is_active=pad_active, pad_cooldown=pad_cd)

            ball_state = env.state.ball_obs.clone()
            ball_state[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            env.transition_engine.set_ball_state(ball_state)

            actions = torch.zeros((4, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            actions[1, 0, 0] = 1.0  # throttle forward
            actions[1, 0, 5] = 1.0  # jump
            actions[1, 1, 6] = 1.0  # boost
            _, _, term, _, _ = env.step(actions)
            assert term[0].item() is True and term[1].item() is False

            ret_step = env.render()
            pkt_step = _recv_json(recv_sock)
            assert pkt_step == ret_step
            assert len(pkt_step["cars"]) == 2
            _assert_vec3_close(pkt_step["ball_phys"]["pos"], env.state.ball_obs[1, 0:3])
            expected_step_pads = [
                bool(env.state.pad_is_active[1, pad_i].item()) for pad_i in BLUE_TO_RLGYM_PAD_ORDER
            ]
            assert pkt_step["boost_pad_states"] == expected_step_pads
            assert pkt_step["boost_pad_states"][0] is True
            assert pkt_step["boost_pad_states"][1] is False
            assert pkt_step["boost_pad_states"][17] is True
        finally:
            env.close()
            recv_sock.close()

    def test_optional_flags_omit_rotation_and_boost_pads(self) -> None:
        from rlgym_cuda import RLGymCudaEnv
        from rlgym_cuda.renderers import RocketSimVisRenderer

        recv_sock, port = _bind_loopback_udp()
        renderer = RocketSimVisRenderer(
            host="127.0.0.1",
            port=port,
            env_idx=0,
            send_boost_pads=False,
            send_rotation=False,
        )
        env = RLGymCudaEnv(num_envs=2, team_size=1, renderer=renderer, device=CUDA_DEVICE)
        try:
            env.reset()
            env.render()
            pkt = _recv_json(recv_sock)

            assert "boost_pad_states" not in pkt
            assert set(pkt["ball_phys"].keys()) == {"pos", "vel", "ang_vel"}
            for car_pkt in pkt["cars"]:
                assert set(car_pkt["phys"].keys()) == {"pos", "vel", "ang_vel"}
        finally:
            env.close()
            recv_sock.close()

    def test_non_unit_quaternion_normalization(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.renderers import RocketSimVisRenderer

        recv_sock, port = _bind_loopback_udp()
        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        renderer = RocketSimVisRenderer(host="127.0.0.1", port=port, env_idx=0)
        try:
            # 90 deg yaw around Z: unit quat = (cos(pi/4), 0, 0, sin(pi/4)) -> forward=(0,1,0), up=(0,0,1)
            # Scale by 3.5 to test non-unit quaternion normalization
            s = math.sqrt(0.5)
            engine.state.ball_obs[0, 6:10] = torch.tensor([3.5 * s, 0.0, 0.0, 3.5 * s], device=CUDA_DEVICE)
            # 90 deg pitch up / roll test on car 0: unit quat = (cos(pi/4), sin(pi/4), 0, 0) * 5.0
            # forward=(1,0,0), up=(0,-1,0)
            engine.state.car_obs[0, 0, 6:10] = torch.tensor([5.0 * s, 5.0 * s, 0.0, 0.0], device=CUDA_DEVICE)

            renderer.render(engine.state, {})
            pkt = _recv_json(recv_sock)

            _assert_unit_ortho(pkt["ball_phys"]["forward"], pkt["ball_phys"]["up"])
            _assert_vec3_close(pkt["ball_phys"]["forward"], torch.tensor([0.0, 1.0, 0.0]))
            _assert_vec3_close(pkt["ball_phys"]["up"], torch.tensor([0.0, 0.0, 1.0]))

            car0_phys = pkt["cars"][0]["phys"]
            _assert_unit_ortho(car0_phys["forward"], car0_phys["up"])
            _assert_vec3_close(car0_phys["forward"], torch.tensor([1.0, 0.0, 0.0]))
            _assert_vec3_close(car0_phys["up"], torch.tensor([0.0, -1.0, 0.0]))
        finally:
            renderer.close()
            engine.close()
            recv_sock.close()


class TestRocketSimVisRendererValidationAndLifecycle:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"host": ""},
            {"host": "   "},
            {"host": None},
            {"port": 0},
            {"port": -1},
            {"port": 65536},
            {"port": True},
            {"port": "9273"},
            {"env_idx": -1},
            {"env_idx": True},
            {"env_idx": False},
            {"env_idx": 1.5},
            {"gamemode": ""},
            {"gamemode": "   "},
            {"gamemode": 123},
        ],
    )
    def test_invalid_constructor_args_raise_value_error(self, kwargs: Dict[str, Any]) -> None:
        from rlgym_cuda.renderers import RocketSimVisRenderer

        with pytest.raises(ValueError):
            RocketSimVisRenderer(**kwargs)

    def test_env_idx_out_of_bounds_raises_index_error(self) -> None:
        from rlgym_cuda import RLGymCudaEnv
        from rlgym_cuda.renderers import RocketSimVisRenderer

        renderer = RocketSimVisRenderer(host="127.0.0.1", port=9273, env_idx=4)
        env = RLGymCudaEnv(num_envs=4, team_size=1, renderer=renderer, device=CUDA_DEVICE)
        try:
            env.reset()
            with pytest.raises(IndexError):
                env.render()
        finally:
            env.close()

    def test_close_is_idempotent_and_post_close_render_raises_runtime_error(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.renderers import RocketSimVisRenderer

        recv_sock, port = _bind_loopback_udp()
        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        renderer = RocketSimVisRenderer(host="127.0.0.1", port=port, env_idx=0)
        try:
            renderer.render(engine.state, {})
            _ = _recv_json(recv_sock)

            renderer.close()
            renderer.close()  # idempotent

            with pytest.raises(RuntimeError):
                renderer.render(engine.state, {})
        finally:
            engine.close()
            recv_sock.close()
