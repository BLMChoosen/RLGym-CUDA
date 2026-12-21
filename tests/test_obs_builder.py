"""Black-box acceptance tests for DefaultObs on GPU."""

from __future__ import annotations

import math

import pytest
import torch

from rlgym_cuda.common_values import (
    BLUE_TO_RLGYM_PAD_ORDER,
    ORANGE_TO_RLGYM_PAD_ORDER,
    ROCKETSIM_PAD_INV_PERM,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda obs builder tests",
)

CUDA_DEVICE = torch.device("cuda:0")


def _mirror_quat_z_pi(q: torch.Tensor) -> torch.Tensor:
    """Rotate unit quaternion (w, x, y, z) by 180 deg around Z: (0,0,0,1) * q = (-z, -y, x, w)."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack((-z, -y, x, w), dim=-1)


def _quat_to_forward_up(q: torch.Tensor):
    """Reference forward and up vectors from unit quaternion (w, x, y, z)."""
    w, x, y, z = q.unbind(dim=-1)
    fwd = torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        dim=-1,
    )
    up = torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    )
    return fwd, up


class TestDefaultObsShapesAndSpaces:
    @pytest.mark.parametrize("cars_per_env,expected_dim", [(1, 64), (2, 85), (3, 106), (4, 127), (6, 169)])
    def test_zero_padding_none_even_and_odd_car_counts(self, cars_per_env: int, expected_dim: int) -> None:
        from rlgym_cuda import RLGymCudaEnv
        from rlgym_cuda.obs_builders import DefaultObs

        obs_builder = DefaultObs(zero_padding=None, device=CUDA_DEVICE)
        assert obs_builder.get_obs_space(0) == ("real", -1)

        env = RLGymCudaEnv(
            num_envs=4,
            team_size=max(1, (cars_per_env + 1) // 2),
            cars_per_env=cars_per_env,
            obs_builder=obs_builder,
            device=CUDA_DEVICE,
        )
        try:
            # Valid immediately before reset()
            assert env.observation_space == ("real", expected_dim)
            assert obs_builder.get_obs_space(0) == ("real", expected_dim)

            obs, _ = env.reset()
            assert obs.shape == (4, cars_per_env, expected_dim)
            assert obs.dtype == torch.float32
            assert obs.device == CUDA_DEVICE
            assert torch.isfinite(obs).all()
        finally:
            env.close()

    @pytest.mark.parametrize("cars_per_env", [1, 2, 3, 4, 6])
    def test_zero_padding_3_fixed_dim_169_and_masked_slots(self, cars_per_env: int) -> None:
        from rlgym_cuda import RLGymCudaEnv
        from rlgym_cuda.obs_builders import DefaultObs

        obs_builder = DefaultObs(zero_padding=3, device=CUDA_DEVICE)
        assert obs_builder.get_obs_space(0) == ("real", 169)

        env = RLGymCudaEnv(
            num_envs=4,
            team_size=max(1, (cars_per_env + 1) // 2),
            cars_per_env=cars_per_env,
            obs_builder=obs_builder,
            device=CUDA_DEVICE,
        )
        try:
            assert env.observation_space == ("real", 169)
            obs, _ = env.reset()
            assert obs.shape == (4, cars_per_env, 169)
            assert obs.dtype == torch.float32
            assert obs.device == CUDA_DEVICE
            assert torch.isfinite(obs).all()

            # Check padded ally and opponent slots are strictly 0.0
            # Car 0 is Blue (team 0): num_allies = ceil(C/2) - 1, num_opps = floor(C/2)
            num_blue = (cars_per_env + 1) // 2
            num_orange = cars_per_env // 2
            num_allies = num_blue - 1
            ally_pad_start = 64 + 21 * num_allies
            ally_pad_end = 64 + 21 * 2
            if ally_pad_start < ally_pad_end:
                assert torch.equal(
                    obs[:, 0, ally_pad_start:ally_pad_end],
                    torch.zeros((4, ally_pad_end - ally_pad_start), dtype=torch.float32, device=CUDA_DEVICE),
                )
            opp_pad_start = 64 + 21 * 2 + 21 * num_orange
            if opp_pad_start < 169:
                assert torch.equal(
                    obs[:, 0, opp_pad_start:169],
                    torch.zeros((4, 169 - opp_pad_start), dtype=torch.float32, device=CUDA_DEVICE),
                )
        finally:
            env.close()

    def test_zero_padding_too_small_raises_value_error(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.obs_builders import DefaultObs

        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=3, team_size=2, device=CUDA_DEVICE)
        try:
            obs_builder = DefaultObs(zero_padding=1, device=CUDA_DEVICE)
            with pytest.raises(ValueError):
                obs_builder.reset(engine.state, {})
        finally:
            engine.close()


class TestDefaultObsSymmetryAndFeatures:
    def test_blue_orange_mirror_symmetry_including_pads_and_quats(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.obs_builders import DefaultObs

        num_envs = 2
        cars_per_env = 4  # 2v2: car 0,2=Blue; car 1,3=Orange
        engine = BatchedTransitionEngine(num_envs=num_envs, cars_per_env=cars_per_env, team_size=2, device=CUDA_DEVICE)
        try:
            # Arbitrary non-trivial ball state in env 0, mirrored in env 1
            b0_pos = torch.tensor([1234.0, -2100.0, 450.0], device=CUDA_DEVICE)
            b0_vel = torch.tensor([800.0, 1500.0, -300.0], device=CUDA_DEVICE)
            b0_ang = torch.tensor([1.5, -2.2, 0.7], device=CUDA_DEVICE)
            b_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=CUDA_DEVICE)

            mirror = torch.tensor([-1.0, -1.0, 1.0], device=CUDA_DEVICE)
            ball_states = torch.zeros((2, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_states[0] = torch.cat((b0_pos, b0_vel, b_quat, b0_ang))
            ball_states[1] = torch.cat((b0_pos * mirror, b0_vel * mirror, _mirror_quat_z_pi(b_quat), b0_ang * mirror))
            engine.set_ball_state(ball_states)

            # Arbitrary 3D car states in env 0 (c=0,1,2,3), mirrored with team swap in env 1 (c=1,0,3,2)
            raw_quats = torch.tensor(
                [
                    [0.9, 0.2, -0.3, 0.1],
                    [0.5, -0.4, 0.3, 0.7],
                    [0.6, 0.1, 0.5, -0.4],
                    [0.8, -0.2, 0.1, -0.5],
                ],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            raw_quats = raw_quats / raw_quats.norm(dim=-1, keepdim=True)

            c0_pos = torch.tensor(
                [
                    [-1500.0, -2400.0, 120.0],
                    [1800.0, 1900.0, 300.0],
                    [700.0, -900.0, 50.0],
                    [-600.0, 3100.0, 420.0],
                ],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            c0_vel = torch.tensor(
                [
                    [900.0, 1200.0, 150.0],
                    [-700.0, -1600.0, -200.0],
                    [300.0, 400.0, 50.0],
                    [-1100.0, -500.0, 100.0],
                ],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            c0_ang = torch.tensor(
                [
                    [1.1, -0.8, 2.3],
                    [-1.7, 0.5, -2.9],
                    [0.4, 1.9, -0.6],
                    [-2.1, -1.2, 1.8],
                ],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            c0_boost = torch.tensor([12.0, 88.0, 45.0, 67.0], dtype=torch.float32, device=CUDA_DEVICE)

            car_states = torch.zeros((2, 4, 14), dtype=torch.float32, device=CUDA_DEVICE)
            for c in range(4):
                car_states[0, c] = torch.cat((c0_pos[c], c0_vel[c], raw_quats[c], c0_ang[c], c0_boost[c : c + 1]))

            # Swap Blue<->Orange pairs: (0<->1, 2<->3) and mirror (x, y, z) -> (-x, -y, z)
            swap_idx = [1, 0, 3, 2]
            for dst_c, src_c in enumerate(swap_idx):
                car_states[1, dst_c] = torch.cat(
                    (
                        c0_pos[src_c] * mirror,
                        c0_vel[src_c] * mirror,
                        _mirror_quat_z_pi(raw_quats[src_c]),
                        c0_ang[src_c] * mirror,
                        c0_boost[src_c : src_c + 1],
                    )
                )
            engine.set_car_state(car_states)

            # Distinct pad cooldowns for all 34 pads in env 0, mirrored via ROCKETSIM_PAD_INV_PERM in env 1
            perm = torch.tensor(ROCKETSIM_PAD_INV_PERM, dtype=torch.long, device=CUDA_DEVICE)
            pad_cd = torch.zeros((2, 34), dtype=torch.float32, device=CUDA_DEVICE)
            pad_cd[0] = torch.linspace(0.1, 9.9, steps=34, dtype=torch.float32, device=CUDA_DEVICE)
            pad_cd[1, perm] = pad_cd[0]
            pad_active = (pad_cd == 0.0).to(torch.uint8)
            engine.set_pad_state(pad_is_active=pad_active, pad_cooldown=pad_cd)

            # Refresh state views via zero-copy getters
            info = engine.sim_env.get_info()
            engine.state.refresh(engine.sim_env.get_car_observations(), info, compute_deltas=False)

            for zp in (None, 3):
                obs_builder = DefaultObs(zero_padding=zp, device=CUDA_DEVICE)
                obs_builder.reset(engine.state, {})
                obs = obs_builder.build_obs(engine.state, {})

                assert torch.isfinite(obs).all()
                # Env 0 Blue car 0 must match Env 1 Orange car 1; Env 0 Blue car 2 must match Env 1 Orange car 3
                assert torch.allclose(obs[0, 0], obs[1, 1], atol=1e-5), f"zp={zp}: car 0 vs mirrored 1 mismatch"
                assert torch.allclose(obs[0, 2], obs[1, 3], atol=1e-5), f"zp={zp}: car 2 vs mirrored 3 mismatch"
                assert torch.allclose(obs[0, 1], obs[1, 0], atol=1e-5), f"zp={zp}: car 1 vs mirrored 0 mismatch"
                assert torch.allclose(obs[0, 3], obs[1, 2], atol=1e-5), f"zp={zp}: car 3 vs mirrored 2 mismatch"

                # Spot-check forward/up vectors and pad cooldown ordering in env 0
                fwd0, up0 = _quat_to_forward_up(raw_quats[0])
                assert torch.allclose(obs[0, 0, 43 + 3 : 43 + 6], fwd0, atol=1e-5)
                assert torch.allclose(obs[0, 0, 43 + 6 : 43 + 9], up0, atol=1e-5)

                blue_pad_order = torch.tensor(BLUE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=CUDA_DEVICE)
                orange_pad_order = torch.tensor(ORANGE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=CUDA_DEVICE)
                assert torch.allclose(obs[0, 0, 9:43], pad_cd[0, blue_pad_order] / 10.0, atol=1e-5)
                assert torch.allclose(obs[0, 1, 9:43], pad_cd[0, orange_pad_order] / 10.0, atol=1e-5)
        finally:
            engine.close()

    def test_1v1_blue_orange_mirror_symmetry_and_opponent_frame(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.obs_builders import DefaultObs

        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            b0_pos = torch.tensor([950.0, -1750.0, 380.0], device=CUDA_DEVICE)
            b0_vel = torch.tensor([600.0, 1300.0, -250.0], device=CUDA_DEVICE)
            b0_ang = torch.tensor([1.2, -1.8, 0.9], device=CUDA_DEVICE)
            b_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=CUDA_DEVICE)

            mirror = torch.tensor([-1.0, -1.0, 1.0], device=CUDA_DEVICE)
            ball_states = torch.zeros((2, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_states[0] = torch.cat((b0_pos, b0_vel, b_quat, b0_ang))
            ball_states[1] = torch.cat((b0_pos * mirror, b0_vel * mirror, _mirror_quat_z_pi(b_quat), b0_ang * mirror))
            engine.set_ball_state(ball_states)

            raw_quats = torch.tensor(
                [
                    [0.85, 0.25, -0.35, 0.30],
                    [0.55, -0.45, 0.25, 0.65],
                ],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            raw_quats = raw_quats / raw_quats.norm(dim=-1, keepdim=True)

            c0_pos = torch.tensor([[-1400.0, -2200.0, 150.0], [1650.0, 1850.0, 290.0]], device=CUDA_DEVICE)
            c0_vel = torch.tensor([[820.0, 1100.0, 120.0], [-760.0, -1450.0, -180.0]], device=CUDA_DEVICE)
            c0_ang = torch.tensor([[1.3, -0.7, 2.1], [-1.5, 0.6, -2.4]], device=CUDA_DEVICE)
            c0_boost = torch.tensor([24.0, 77.0], dtype=torch.float32, device=CUDA_DEVICE)

            car_states = torch.zeros((2, 2, 14), dtype=torch.float32, device=CUDA_DEVICE)
            for c in range(2):
                car_states[0, c] = torch.cat((c0_pos[c], c0_vel[c], raw_quats[c], c0_ang[c], c0_boost[c : c + 1]))
            for dst_c, src_c in enumerate((1, 0)):
                car_states[1, dst_c] = torch.cat(
                    (
                        c0_pos[src_c] * mirror,
                        c0_vel[src_c] * mirror,
                        _mirror_quat_z_pi(raw_quats[src_c]),
                        c0_ang[src_c] * mirror,
                        c0_boost[src_c : src_c + 1],
                    )
                )
            engine.set_car_state(car_states)

            perm = torch.tensor(ROCKETSIM_PAD_INV_PERM, dtype=torch.long, device=CUDA_DEVICE)
            pad_cd = torch.zeros((2, 34), dtype=torch.float32, device=CUDA_DEVICE)
            pad_cd[0] = torch.linspace(0.2, 9.8, steps=34, dtype=torch.float32, device=CUDA_DEVICE)
            pad_cd[1, perm] = pad_cd[0]
            engine.set_pad_state(pad_is_active=(pad_cd == 0.0).to(torch.uint8), pad_cooldown=pad_cd)

            engine.state.refresh(engine.sim_env.get_car_observations(), engine.sim_env.get_info(), compute_deltas=False)

            obs_builder = DefaultObs(zero_padding=None, device=CUDA_DEVICE)
            obs_builder.reset(engine.state, {})
            obs = obs_builder.build_obs(engine.state, {})

            assert obs.shape == (2, 2, 85)
            assert torch.isfinite(obs).all()
            assert torch.allclose(obs[0, 0], obs[1, 1], atol=1e-5)
            assert torch.allclose(obs[0, 1], obs[1, 0], atol=1e-5)

            # Verify Blue car 0's opponent slot [64:85] holds Orange car 1 in Blue (un-inverted) frame,
            # while Orange car 1's opponent slot [64:85] holds Blue car 0 in Orange (x,y-inverted) frame.
            assert torch.allclose(obs[0, 0, 64:67], c0_pos[1] / 2300.0, atol=1e-5)
            assert torch.allclose(obs[0, 1, 64:67], (c0_pos[0] * mirror) / 2300.0, atol=1e-5)
            assert torch.allclose(obs[0, 0, 73:76], c0_vel[1] / 2300.0, atol=1e-5)
            assert torch.allclose(obs[0, 1, 73:76], (c0_vel[0] * mirror) / 2300.0, atol=1e-5)
        finally:
            engine.close()

    def test_has_flip_polarity_on_live_flip(self) -> None:
        from rlgym_cuda import RLGymCudaEnv
        from rlgym_cuda.obs_builders import DefaultObs

        env = RLGymCudaEnv(
            num_envs=2,
            team_size=1,
            cars_per_env=2,
            tick_skip=4,
            obs_builder=DefaultObs(zero_padding=None, device=CUDA_DEVICE),
            device=CUDA_DEVICE,
        )
        try:
            obs, _ = env.reset()
            # At kickoff on ground, has_flipped == 0 -> has_flip feature (index 43 + 18 = 61) must be 1.0
            assert torch.all(env.state.has_flipped == 0)
            assert torch.equal(obs[:, :, 61], torch.ones((2, 2), dtype=torch.float32, device=CUDA_DEVICE))

            # Step 1: jump
            act_jump = torch.zeros((2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            act_jump[..., 5] = 1.0
            obs, _, _, _, _ = env.step(act_jump)

            # Step 2: release jump for 1 step so car is airborne and ready for second jump
            act_coast = torch.zeros((2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            obs, _, _, _, _ = env.step(act_coast)

            # Step 3: pitch forward + jump to execute front-flip
            act_flip = torch.zeros((2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            act_flip[..., 2] = -1.0
            act_flip[..., 5] = 1.0
            obs, _, _, _, _ = env.step(act_flip)

            assert torch.all(env.state.has_flipped == 1), "Expected cars to consume flip on front-flip"
            assert torch.equal(obs[:, :, 61], torch.zeros((2, 2), dtype=torch.float32, device=CUDA_DEVICE))
        finally:
            env.close()

    def test_normalization_coefficients_applied_correctly(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.obs_builders import DefaultObs

        engine = BatchedTransitionEngine(num_envs=1, cars_per_env=1, device=CUDA_DEVICE)
        try:
            obs_builder = DefaultObs(
                zero_padding=None,
                pos_coef=1.0 / 1000.0,
                lin_vel_coef=1.0 / 500.0,
                ang_vel_coef=1.0 / math.pi,
                pad_timer_coef=1.0 / 5.0,
                boost_coef=1.0 / 50.0,
                device=CUDA_DEVICE,
            )
            obs_builder.reset(engine.state, {})

            ball_state = torch.tensor(
                [[1000.0, 2000.0, 500.0, 500.0, -500.0, 250.0, 1.0, 0.0, 0.0, 0.0, math.pi, -math.pi, 0.5 * math.pi]],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            car_state = torch.tensor(
                [[[-1000.0, 500.0, 100.0, 250.0, 500.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, math.pi, 0.0, 50.0]]],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            engine.set_ball_state(ball_state)
            engine.set_car_state(car_state)
            engine.state.refresh(engine.sim_env.get_car_observations(), engine.sim_env.get_info(), compute_deltas=False)

            obs = obs_builder.build_obs(engine.state, {})
            assert torch.allclose(obs[0, 0, 0:3], torch.tensor([1.0, 2.0, 0.5], device=CUDA_DEVICE), atol=1e-5)
            assert torch.allclose(obs[0, 0, 3:6], torch.tensor([1.0, -1.0, 0.5], device=CUDA_DEVICE), atol=1e-5)
            assert torch.allclose(obs[0, 0, 6:9], torch.tensor([1.0, -1.0, 0.5], device=CUDA_DEVICE), atol=1e-5)
            assert torch.allclose(obs[0, 0, 43:46], torch.tensor([-1.0, 0.5, 0.1], device=CUDA_DEVICE), atol=1e-5)
            assert torch.allclose(obs[0, 0, 52:55], torch.tensor([0.5, 1.0, 0.0], device=CUDA_DEVICE), atol=1e-5)
            assert torch.allclose(obs[0, 0, 58], torch.tensor(1.0, device=CUDA_DEVICE), atol=1e-5)
        finally:
            engine.close()
