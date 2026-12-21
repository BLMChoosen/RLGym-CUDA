"""Phase 3 tests: kernel fusion parity, masked reset safety, compile_utils, and CUDAGraphEnvWrapper."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional

import pytest
import torch

from rlgym_cuda import (
    CombinedReward,
    ContinuousAction,
    DefaultObs,
    GoalCondition,
    GoalReward,
    KickoffMutator,
    LookupTableAction,
    RLGymCudaEnv,
    SharedInfoProvider,
    TimeoutCondition,
    TouchReward,
    VelocityBallToGoalReward,
    VelocityPlayerToBallReward,
)
from rlgym_cuda.api import BatchedState, BatchedTransitionEngine
from rlgym_cuda.common_values import (
    BLUE_GOAL_BACK,
    BLUE_TEAM,
    BLUE_TO_RLGYM_PAD_ORDER,
    ORANGE_GOAL_BACK,
    ORANGE_TO_RLGYM_PAD_ORDER,
)
from rlgym_cuda.compile_utils import is_triton_available, maybe_compile
from rlgym_cuda.cuda_graph import CUDAGraphEnvWrapper

CUDA_DEVICE = torch.device("cuda:0")


def _reference_default_obs(
    state: BatchedState,
    zero_padding: Optional[int],
    pos_coef: float = 1.0 / 2300.0,
    lin_vel_coef: float = 1.0 / 2300.0,
    ang_vel_coef: float = 1.0 / math.pi,
    pad_timer_coef: float = 1.0 / 10.0,
    boost_coef: float = 1.0 / 100.0,
) -> torch.Tensor:
    """Straightforward unoptimized reference implementation of DefaultObs."""
    n = state.num_envs
    c = state.cars_per_env
    dev = state.device

    blue_pads = torch.tensor(BLUE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=dev)
    orange_pads = torch.tensor(ORANGE_TO_RLGYM_PAD_ORDER, dtype=torch.long, device=dev)

    w, x, y, z = state.car_quat.unbind(dim=-1)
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
    flags = torch.stack(
        (state.on_ground, state.has_flipped == 0, state.is_demoed, state.is_supersonic),
        dim=-1,
    ).to(dtype=torch.float32)

    car_base = torch.cat(
        (
            state.car_pos * pos_coef,
            fwd,
            up,
            state.car_vel * lin_vel_coef,
            state.car_ang_vel * ang_vel_coef,
            (state.boost * boost_coef).unsqueeze(-1),
            state.demo_respawn_timer.unsqueeze(-1),
            flags,
        ),
        dim=-1,
    )

    inv_car = torch.tensor(
        [-1.0, -1.0, 1.0] * 5 + [1.0] * 6,
        dtype=torch.float32,
        device=dev,
    )
    inv_vec3 = torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32, device=dev)

    rows = []
    for ego in range(c):
        team = ego % 2
        if team == 1:
            b_pos = state.ball_pos * inv_vec3 * pos_coef
            b_vel = state.ball_vel * inv_vec3 * lin_vel_coef
            b_ang = state.ball_ang_vel * inv_vec3 * ang_vel_coef
            pads = state.pad_cooldown[:, orange_pads] * pad_timer_coef
            car_frame = car_base * inv_car
        else:
            b_pos = state.ball_pos * pos_coef
            b_vel = state.ball_vel * lin_vel_coef
            b_ang = state.ball_ang_vel * ang_vel_coef
            pads = state.pad_cooldown[:, blue_pads] * pad_timer_coef
            car_frame = car_base

        self_feat = car_frame[:, ego, :]
        allies = [car_frame[:, j, :] for j in range(c) if j != ego and (j % 2) == team]
        opps = [car_frame[:, j, :] for j in range(c) if (j % 2) != team]

        if zero_padding is not None:
            ally_pad = [torch.zeros((n, 21), dtype=torch.float32, device=dev)] * (
                (zero_padding - 1) - len(allies)
            )
            opp_pad = [torch.zeros((n, 21), dtype=torch.float32, device=dev)] * (
                zero_padding - len(opps)
            )
            others = allies + ally_pad + opps + opp_pad
        else:
            others = allies + opps

        ego_vec = torch.cat([b_pos, b_vel, b_ang, pads, self_feat, *others], dim=-1)
        rows.append(ego_vec)

    return torch.stack(rows, dim=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestPhase3KernelOptimizationParity:
    @pytest.mark.parametrize("cars_per_env", [1, 2, 3, 4, 6])
    @pytest.mark.parametrize("zero_padding", [None, 3])
    def test_default_obs_parity_and_non_aliasing(
        self, cars_per_env: int, zero_padding: Optional[int]
    ) -> None:
        engine = BatchedTransitionEngine(
            num_envs=4,
            cars_per_env=cars_per_env,
            team_size=max(1, (cars_per_env + 1) // 2),
            tick_skip=8,
            device=CUDA_DEVICE,
        )
        try:
            obs_builder = DefaultObs(zero_padding=zero_padding, device=CUDA_DEVICE)
            obs_builder.reset(engine.state, {})

            gen = torch.Generator(device=CUDA_DEVICE).manual_seed(100 + cars_per_env)
            actions = torch.rand((4 * cars_per_env, 8), generator=gen, device=CUDA_DEVICE) * 2.0 - 1.0
            state = engine.step(actions, {})

            obs_opt = obs_builder.build_obs(state, {})
            obs_ref = _reference_default_obs(state, zero_padding=zero_padding)
            assert obs_opt.shape == obs_ref.shape
            assert obs_opt.dtype == torch.float32
            assert obs_opt.device == CUDA_DEVICE
            assert torch.allclose(obs_opt, obs_ref, atol=1e-5)

            # build_obs_into writes into pre-allocated buffer without changing data_ptr
            out_buf = torch.empty_like(obs_opt)
            out_ptr = out_buf.data_ptr()
            obs_into = obs_builder.build_obs_into(state, {}, out_buf)
            assert obs_into.data_ptr() == out_ptr
            assert torch.allclose(obs_into, obs_ref, atol=1e-5)

            # Standard build_obs must NOT alias previous return buffers
            obs_prev_snapshot = obs_opt.clone()
            state2 = engine.step(-actions, {})
            obs_next = obs_builder.build_obs(state2, {})
            assert obs_next.data_ptr() != obs_opt.data_ptr()
            assert torch.allclose(obs_opt, obs_prev_snapshot, atol=0.0)
        finally:
            engine.close()

    def test_velocity_rewards_parity_and_zero_distance_safety(self) -> None:
        engine = BatchedTransitionEngine(
            num_envs=4, cars_per_env=4, team_size=2, tick_skip=4, device=CUDA_DEVICE
        )
        try:
            # Put env 0 ball directly at ORANGE_GOAL_BACK (zero distance for Blue)
            # Put env 1 ball directly at BLUE_GOAL_BACK (zero distance for Orange)
            # Put env 2 & 3 ball at arbitrary positions with velocity
            ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_state[:, 6] = 1.0
            ball_state[0, 0:3] = torch.tensor(ORANGE_GOAL_BACK, device=CUDA_DEVICE)
            ball_state[0, 3:6] = torch.tensor([1000.0, 2000.0, -500.0], device=CUDA_DEVICE)
            ball_state[1, 0:3] = torch.tensor(BLUE_GOAL_BACK, device=CUDA_DEVICE)
            ball_state[1, 3:6] = torch.tensor([-1200.0, -1800.0, 300.0], device=CUDA_DEVICE)
            ball_state[2, 0:3] = torch.tensor([1200.0, -1500.0, 400.0], device=CUDA_DEVICE)
            ball_state[2, 3:6] = torch.tensor([-500.0, 2400.0, 150.0], device=CUDA_DEVICE)
            ball_state[3, 0:3] = torch.tensor([-800.0, 2200.0, 250.0], device=CUDA_DEVICE)
            ball_state[3, 3:6] = torch.tensor([900.0, -3100.0, -200.0], device=CUDA_DEVICE)
            engine.set_ball_state(ball_state)

            # Put car 0 in env 0 exactly on top of ball (zero distance player-to-ball)
            car_state = torch.zeros((4, 4, 14), dtype=torch.float32, device=CUDA_DEVICE)
            car_state[:, :, 6] = 1.0
            car_state[0, 0, 0:3] = torch.tensor(ORANGE_GOAL_BACK, device=CUDA_DEVICE)
            car_state[0, 0, 3:6] = torch.tensor([500.0, 1200.0, 0.0], device=CUDA_DEVICE)
            car_state[2, :, 0:3] = torch.tensor(
                [[0.0, -3000.0, 50.0], [500.0, 2000.0, 100.0], [-400.0, -500.0, 80.0], [200.0, 900.0, 150.0]],
                device=CUDA_DEVICE,
            )
            car_state[2, :, 3:6] = torch.tensor(
                [[600.0, 1400.0, 200.0], [-800.0, -1200.0, 100.0], [1100.0, -300.0, -50.0], [-400.0, 700.0, 90.0]],
                device=CUDA_DEVICE,
            )
            engine.set_car_state(car_state)
            engine.state.refresh(
                engine.sim_env.get_car_observations(), engine.sim_env.get_info(), compute_deltas=False
            )

            flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
            for own_goal in (False, True):
                rew_fn = VelocityBallToGoalReward(own_goal=own_goal)
                rew_fn.reset(engine.state, {})
                got = rew_fn.get_rewards(engine.state, flags, flags, {})
                assert torch.isfinite(got).all()

                # Reference computation
                blue_goal = torch.tensor(BLUE_GOAL_BACK, dtype=torch.float32, device=CUDA_DEVICE)
                orange_goal = torch.tensor(ORANGE_GOAL_BACK, dtype=torch.float32, device=CUDA_DEVICE)
                is_blue = (engine.state.team_ids == BLUE_TEAM).unsqueeze(-1)
                tgt = torch.where(is_blue, blue_goal if own_goal else orange_goal, orange_goal if own_goal else blue_goal)
                diff = tgt - engine.state.ball_pos.unsqueeze(1)
                ref = ((engine.state.ball_vel.unsqueeze(1) * (diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8))).sum(-1)) / rew_fn.max_speed
                assert torch.allclose(got, ref, atol=1e-5)

                # Zero distance in env 0 Blue cars (0, 2) when own_goal=False must be exact 0.0
                if not own_goal:
                    assert torch.equal(got[0, [0, 2]], torch.zeros(2, device=CUDA_DEVICE))
                    assert torch.equal(got[1, [1, 3]], torch.zeros(2, device=CUDA_DEVICE))

            p2b = VelocityPlayerToBallReward()
            got_p2b = p2b.get_rewards(engine.state, flags, flags, {})
            assert torch.isfinite(got_p2b).all()
            assert got_p2b[0, 0].item() == 0.0

            diff_p2b = engine.state.ball_pos.unsqueeze(1) - engine.state.car_pos
            ref_p2b = ((engine.state.car_vel * (diff_p2b / diff_p2b.norm(dim=-1, keepdim=True).clamp_min(1e-8))).sum(-1)) / p2b.max_speed
            assert torch.allclose(got_p2b, ref_p2b, atol=1e-5)
        finally:
            engine.close()

    def test_goal_touch_and_combined_reward_edge_cases(self) -> None:
        engine = BatchedTransitionEngine(
            num_envs=4, cars_per_env=2, team_size=1, tick_skip=4, device=CUDA_DEVICE
        )
        try:
            state = engine.state
            flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)

            # Empty and all-zero CombinedReward
            empty_comb = CombinedReward()
            zero_comb = CombinedReward((TouchReward(), 0.0), (GoalReward(), 0.0))
            assert torch.equal(
                empty_comb.get_rewards(state, flags, flags, {}),
                torch.zeros((4, 2), dtype=torch.float32, device=CUDA_DEVICE),
            )
            assert torch.equal(
                zero_comb.get_rewards(state, flags, flags, {}),
                torch.zeros((4, 2), dtype=torch.float32, device=CUDA_DEVICE),
            )

            # Ensure CombinedReward with weight == 1.0 as first term does NOT mutate cached child tensor
            cached_tensor = torch.ones((4, 2), dtype=torch.float32, device=CUDA_DEVICE)

            class _CachedReward(GoalReward):
                def get_rewards(self, st, it, itr, si):
                    return cached_tensor

            comb = CombinedReward((_CachedReward(), 1.0), (TouchReward(), 2.5))
            state.delta_touches.zero_()
            state.delta_touches[0, 0] = 1
            out = comb.get_rewards(state, flags, flags, {})
            assert torch.equal(cached_tensor, torch.ones((4, 2), dtype=torch.float32, device=CUDA_DEVICE))
            assert math.isclose(out[0, 0].item(), 3.5, rel_tol=1e-5)
            assert math.isclose(out[1, 0].item(), 1.0, rel_tol=1e-5)

            # GoalReward parity
            ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_state[:, 2] = 200.0
            ball_state[:, 6] = 1.0
            ball_state[0, 1] = 5220.0
            ball_state[2, 1] = -5220.0
            engine.set_ball_state(ball_state)
            state = engine.step(torch.zeros((8, 8), dtype=torch.float32, device=CUDA_DEVICE), {})
            g_rew = GoalReward().get_rewards(state, flags, flags, {})
            expected_g = torch.tensor(
                [[1.0, -1.0], [0.0, 0.0], [-1.0, 1.0], [0.0, 0.0]],
                dtype=torch.float32,
                device=CUDA_DEVICE,
            )
            assert torch.allclose(g_rew, expected_g, atol=1e-5)
        finally:
            engine.close()

    def test_timeout_condition_static_data_ptr_on_masked_reset(self) -> None:
        engine = BatchedTransitionEngine(
            num_envs=4, cars_per_env=1, tick_skip=12, device=CUDA_DEVICE
        )
        try:
            cond = TimeoutCondition(timeout_seconds=0.2)
            cond.reset(engine.state, {})
            assert cond._initial_tick is not None
            ptr = cond._initial_tick.data_ptr()

            actions = torch.zeros((4, 8), dtype=torch.float32, device=CUDA_DEVICE)
            state = engine.step(actions, {})
            assert not cond.is_done(state, {}).any()

            mask = torch.tensor([True, False, True, False], device=CUDA_DEVICE)
            state = engine.reset_masked(mask, {})
            cond.reset(state, {}, env_mask=mask)
            assert cond._initial_tick.data_ptr() == ptr

            state = engine.step(actions, {})
            assert torch.equal(
                cond.is_done(state, {}),
                torch.tensor([False, True, False, True], device=CUDA_DEVICE),
            )
        finally:
            engine.close()

    def test_custom_subclass_reset_still_called_on_auto_reset(self) -> None:
        reset_calls: Dict[str, List[Optional[torch.Tensor]]] = {
            "obs": [],
            "act": [],
            "rew": [],
            "term": [],
            "trunc": [],
        }

        class _CustomObs(DefaultObs):
            def reset(self, initial_state, shared_info, env_mask=None):
                super().reset(initial_state, shared_info, env_mask=env_mask)
                reset_calls["obs"].append(env_mask)

        class _CustomAct(LookupTableAction):
            def reset(self, initial_state, shared_info, env_mask=None):
                super().reset(initial_state, shared_info, env_mask=env_mask)
                reset_calls["act"].append(env_mask)

        class _CustomRew(GoalReward):
            def reset(self, initial_state, shared_info, env_mask=None):
                super().reset(initial_state, shared_info, env_mask=env_mask)
                reset_calls["rew"].append(env_mask)

        class _CustomTerm(GoalCondition):
            def reset(self, initial_state, shared_info, env_mask=None):
                super().reset(initial_state, shared_info, env_mask=env_mask)
                reset_calls["term"].append(env_mask)

        class _CustomTrunc(TimeoutCondition):
            def reset(self, initial_state, shared_info, env_mask=None):
                super().reset(initial_state, shared_info, env_mask=env_mask)
                reset_calls["trunc"].append(env_mask)

        env = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            tick_skip=8,
            obs_builder=_CustomObs(zero_padding=None, device=CUDA_DEVICE),
            action_parser=_CustomAct(device=CUDA_DEVICE),
            reward_fn=CombinedReward((_CustomRew(), 1.0), (TouchReward(), 0.5)),
            termination_cond=_CustomTerm(),
            truncation_cond=_CustomTrunc(timeout_seconds=10.0),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            env.reset()
            for key in reset_calls:
                reset_calls[key].clear()

            actions = torch.zeros((4, 2), dtype=torch.int64, device=CUDA_DEVICE)
            env.step(actions)
            for key, calls in reset_calls.items():
                assert len(calls) == 1, f"Expected masked reset call on {key}"
                assert calls[0] is not None and calls[0].shape == (4,)
        finally:
            env.close()


class TestCompileUtils:
    def test_is_triton_available_and_maybe_compile_fallbacks(self) -> None:
        triton_avail = is_triton_available()
        assert isinstance(triton_avail, bool)
        assert triton_avail is False  # Windows cp314 baseline

        fn = lambda x: x + 1.0  # noqa: E731
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            same = maybe_compile(fn, enabled=False)
        assert same is fn
        assert len(caught) == 0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fallback = maybe_compile(fn, enabled=True, backend="inductor")
        assert fallback is fn
        assert any("TritonMissing" in str(w.message) for w in caught)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bad_backend = maybe_compile(fn, enabled=True, backend="nonexistent_backend_xyz")
        assert bad_backend is fn
        assert len(caught) >= 1

        if torch.cuda.is_available():
            compiled_aot = maybe_compile(fn, enabled=True, backend="aot_eager")
            x = torch.ones((4,), device=CUDA_DEVICE)
            assert torch.allclose(compiled_aot(x), fn(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCUDAGraphEnvWrapper:
    def test_preconditions_enforced(self) -> None:
        env_no_auto = RLGymCudaEnv(num_envs=4, team_size=1, auto_reset=False, device=CUDA_DEVICE)
        try:
            with pytest.raises(ValueError, match="auto_reset"):
                CUDAGraphEnvWrapper(env_no_auto)
        finally:
            env_no_auto.close()

        env_rand = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            state_mutator=KickoffMutator(randomize_positions=True),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            with pytest.raises(ValueError, match="requires_custom_reset"):
                CUDAGraphEnvWrapper(env_rand)
        finally:
            env_rand.close()

        class _DummySIP(SharedInfoProvider[Any, BatchedState]):
            def create(self, shared_info: Dict[str, Any]) -> Dict[str, Any]:
                return {}

            def set_state(self, initial_state: BatchedState, shared_info: Dict[str, Any], env_mask=None) -> Dict[str, Any]:
                return shared_info

            def step(self, state: BatchedState, shared_info: Dict[str, Any]) -> Dict[str, Any]:
                return shared_info

        env_sip = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            shared_info_provider=_DummySIP(),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            with pytest.raises(ValueError, match="shared_info_provider"):
                CUDAGraphEnvWrapper(env_sip)
        finally:
            env_sip.close()

        env_ok = RLGymCudaEnv(num_envs=4, team_size=1, auto_reset=True, device=CUDA_DEVICE)
        try:
            with pytest.raises(ValueError, match="warmup_steps"):
                CUDAGraphEnvWrapper(env_ok, warmup_steps=0)

            side = torch.cuda.Stream(device=CUDA_DEVICE)
            with torch.cuda.stream(side):
                with pytest.raises(RuntimeError, match="stream"):
                    CUDAGraphEnvWrapper(env_ok)
        finally:
            env_ok.close()

    def test_three_segment_capture_parity_and_data_ptr_stability(self) -> None:
        def _make_env() -> RLGymCudaEnv:
            return RLGymCudaEnv(
                num_envs=16,
                team_size=1,
                tick_skip=12,
                obs_builder=DefaultObs(zero_padding=None, device=CUDA_DEVICE),
                action_parser=LookupTableAction(device=CUDA_DEVICE),
                reward_fn=CombinedReward(
                    (GoalReward(), 10.0),
                    (TouchReward(), 1.0),
                    (VelocityBallToGoalReward(), 0.5),
                    (VelocityPlayerToBallReward(), 0.1),
                ),
                termination_cond=GoalCondition(),
                truncation_cond=TimeoutCondition(timeout_seconds=0.2),  # 24 ticks -> resets every 2 steps
                auto_reset=True,
                device=CUDA_DEVICE,
            )

        eager_env = _make_env()
        graph_env_raw = _make_env()
        wrapper = CUDAGraphEnvWrapper(graph_env_raw, warmup_steps=3)
        try:
            assert wrapper.is_captured is True
            assert wrapper.num_envs == 16
            assert wrapper.cars_per_env == 2
            assert wrapper.total_cars == 32
            assert wrapper.device == CUDA_DEVICE
            assert wrapper.observation_space == eager_env.observation_space
            assert wrapper.action_space == eager_env.action_space

            obs_e, _ = eager_env.reset()
            obs_g, _ = wrapper.reset()
            assert torch.allclose(obs_g, obs_e, atol=1e-5)

            obs_ptr = obs_g.data_ptr()
            state_ptrs = {
                "car_obs": graph_env_raw.state.car_obs.data_ptr(),
                "ball_obs": graph_env_raw.state.ball_obs.data_ptr(),
                "tick_count": graph_env_raw.state.tick_count.data_ptr(),
                "delta_touches": graph_env_raw.state.delta_touches.data_ptr(),
            }
            rew_ptr: Optional[int] = None
            term_ptr: Optional[int] = None
            trunc_ptr: Optional[int] = None
            info_ball_ptr: Optional[int] = None

            gen = torch.Generator(device=CUDA_DEVICE).manual_seed(1234)
            saw_trunc = False
            for step_idx in range(10):
                actions = torch.randint(0, 90, (16, 2), generator=gen, device=CUDA_DEVICE, dtype=torch.int64)
                obs_e, rew_e, term_e, trunc_e, info_e = eager_env.step(actions)
                obs_g, rew_g, term_g, trunc_g, info_g = wrapper.step(actions)

                if rew_ptr is None:
                    rew_ptr = rew_g.data_ptr()
                    term_ptr = term_g.data_ptr()
                    trunc_ptr = trunc_g.data_ptr()
                    info_ball_ptr = info_g["ball"].data_ptr()
                else:
                    assert obs_g.data_ptr() == obs_ptr
                    assert rew_g.data_ptr() == rew_ptr
                    assert term_g.data_ptr() == term_ptr
                    assert trunc_g.data_ptr() == trunc_ptr
                    assert info_g["ball"].data_ptr() == info_ball_ptr

                for attr, ptr in state_ptrs.items():
                    assert getattr(graph_env_raw.state, attr).data_ptr() == ptr, (
                        f"state.{attr} data_ptr changed at step {step_idx}"
                    )

                assert torch.equal(term_g, term_e)
                assert torch.equal(trunc_g, trunc_e)
                assert torch.equal(info_g["done_mask"], info_e["done_mask"])
                assert torch.equal(info_g["is_goal"], info_e["is_goal"])
                assert torch.allclose(rew_g, rew_e, atol=1e-5)
                assert torch.allclose(obs_g, obs_e, atol=1e-5)
                assert torch.allclose(info_g["ball"], info_e["ball"], atol=1e-5)
                if trunc_g.any():
                    saw_trunc = True

            assert saw_trunc, "Expected timeout auto-resets during 10-step rollout"
        finally:
            eager_env.close()
            wrapper.close()

        assert wrapper.is_captured is False
        with pytest.raises(RuntimeError):
            wrapper.step(torch.zeros((16, 2), dtype=torch.int64, device=CUDA_DEVICE))
        with pytest.raises(RuntimeError):
            wrapper.reset()

    def test_cuda_graph_continuous_action_capture(self) -> None:
        env = RLGymCudaEnv(
            num_envs=8,
            team_size=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=3, device=CUDA_DEVICE),
            action_parser=ContinuousAction(device=CUDA_DEVICE),
            reward_fn=CombinedReward((GoalReward(), 1.0), (VelocityPlayerToBallReward(), 0.2)),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        wrapper = CUDAGraphEnvWrapper(env, warmup_steps=2)
        try:
            assert wrapper.is_captured is True
            actions = torch.zeros((8, 4, 8), dtype=torch.float32, device=CUDA_DEVICE)
            actions[..., 0] = 1.0
            obs, rew, term, trunc, info = wrapper.step(actions)
            assert obs.shape == (8, 4, 169)
            assert rew.shape == (8, 4)
            assert term.shape == (8,) and trunc.shape == (8,)
            assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
            assert info["ball"].device == CUDA_DEVICE
        finally:
            wrapper.close()
