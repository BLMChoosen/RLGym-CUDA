"""Black-box integration tests for RLGymCudaEnv and public package exports."""

from __future__ import annotations

import pytest
import torch

from rlgym_cuda.common_values import BALL_RESTING_HEIGHT

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda integration tests",
)

CUDA_DEVICE = torch.device("cuda:0")

EXPECTED_PUBLIC_EXPORTS = (
    "__version__",
    "RLGymCudaEnv",
    "BatchedState",
    "BatchedTransitionEngine",
    "ObsBuilder",
    "RewardFunction",
    "ActionParser",
    "StateMutator",
    "DoneCondition",
    "SharedInfoProvider",
    "Renderer",
    "TransitionEngine",
    "ContinuousAction",
    "LookupTableAction",
    "RepeatAction",
    "DefaultObs",
    "CombinedReward",
    "TouchReward",
    "GoalReward",
    "EventReward",
    "VelocityBallToGoalReward",
    "VelocityPlayerToBallReward",
    "AlignBallGoalReward",
    "SaveBoostReward",
    "DemoReward",
    "FaceBallReward",
    "ClipReward",
    "KickoffMutator",
    "RandomStateMutator",
    "GoalCondition",
    "TimeoutCondition",
    "NoTouchTimeoutCondition",
    "AnyCondition",
    "AllCondition",
    "RocketSimVisRenderer",
    "common_values",
)


def _assert_all_cuda_and_finite(obs: torch.Tensor, reward: torch.Tensor, term: torch.Tensor, trunc: torch.Tensor, info: dict) -> None:
    for tensor in (obs, reward, term, trunc):
        assert isinstance(tensor, torch.Tensor)
        assert tensor.device == CUDA_DEVICE
    assert obs.dtype == torch.float32 and torch.isfinite(obs).all()
    assert reward.dtype == torch.float32 and torch.isfinite(reward).all()
    assert term.dtype == torch.bool
    assert trunc.dtype == torch.bool

    for key, val in info.items():
        if isinstance(val, torch.Tensor):
            assert val.device == CUDA_DEVICE, f"info[{key!r}] not on cuda:0: {val.device}"
            if val.is_floating_point():
                assert torch.isfinite(val).all(), f"Non-finite values in info[{key!r}]"


class TestPublicExportsAndDefaults:
    def test_top_level_exports_and_all(self) -> None:
        import rlgym_cuda

        assert hasattr(rlgym_cuda, "__all__")
        for symbol in EXPECTED_PUBLIC_EXPORTS:
            assert symbol in rlgym_cuda.__all__, f"{symbol!r} missing from rlgym_cuda.__all__"
            assert hasattr(rlgym_cuda, symbol), f"{symbol!r} missing from rlgym_cuda namespace"

    def test_env_defaults_spaces_before_reset_and_lifecycle(self) -> None:
        from rlgym_cuda import RLGymCudaEnv

        env = RLGymCudaEnv(num_envs=8, team_size=2, tick_skip=8, device=CUDA_DEVICE)
        try:
            assert env.num_envs == 8
            assert env.cars_per_env == 4
            assert env.total_cars == 32
            assert env.device == CUDA_DEVICE
            assert env.agents == [0, 1, 2, 3]

            # Valid immediately before reset()
            assert env.observation_space == ("real", 43 + 21 * 4)
            assert env.action_space == ("continuous", 8)
            assert env.observation_spaces == {a: ("real", 127) for a in range(4)}
            assert env.action_spaces == {a: ("continuous", 8) for a in range(4)}

            with pytest.raises(RuntimeError):
                env.render()

            obs, info = env.reset()
            assert obs.shape == (8, 4, 127)
            assert obs.device == CUDA_DEVICE and obs.dtype == torch.float32
            assert torch.isfinite(obs).all()
            assert isinstance(info, dict) and info["ball"].device == CUDA_DEVICE
        finally:
            env.close()

        assert env.sim_env is None


class TestAutoResetAndTerminalInfoIsolation:
    def test_auto_reset_preserves_terminal_info_and_returns_fresh_obs(self) -> None:
        from rlgym_cuda import (
            DefaultObs,
            GoalCondition,
            GoalReward,
            LookupTableAction,
            RLGymCudaEnv,
            TimeoutCondition,
        )

        # 0.2s = 24 ticks -> 2 steps at tick_skip=12
        env = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            tick_skip=12,
            obs_builder=DefaultObs(zero_padding=None, device=CUDA_DEVICE),
            action_parser=LookupTableAction(device=CUDA_DEVICE),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=0.2),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            assert env.action_space == ("discrete", 90)
            env.reset()
            actions = torch.zeros((4, 2), dtype=torch.int64, device=CUDA_DEVICE)

            # Step 1: all 4 envs advance to 12 ticks (none timed out yet)
            obs, rew, term, trunc, info = env.step(actions)
            _assert_all_cuda_and_finite(obs, rew, term, trunc, info)
            assert not term.any() and not trunc.any()

            # Selectively reset envs 0, 2, 3 back to tick 0 while env 1 remains at tick 12
            env.reset_masked(torch.tensor([True, False, True, True], device=CUDA_DEVICE))

            # Place ball inside Orange goal in env 0 (Blue scores) and Blue goal in env 2 (Orange scores)
            ball_state = env.state.ball_obs.clone()
            ball_state[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            ball_state[0, 3:6] = 0.0
            ball_state[2, 0:3] = torch.tensor([0.0, -5220.0, 200.0], device=CUDA_DEVICE)
            ball_state[2, 3:6] = 0.0
            env.transition_engine.set_ball_state(ball_state)

            # Step 2:
            # - env 0: Goal (Blue scores) -> terminated=True
            # - env 1: Timeout (24 ticks) -> truncated=True
            # - env 2: Goal (Orange scores) -> terminated=True
            # - env 3: Active (12 ticks, no goal) -> done=False
            obs, rew, term, trunc, info = env.step(actions)
            _assert_all_cuda_and_finite(obs, rew, term, trunc, info)

            assert torch.equal(term, torch.tensor([True, False, True, False], device=CUDA_DEVICE))
            assert torch.equal(trunc, torch.tensor([False, True, False, False], device=CUDA_DEVICE))
            assert torch.allclose(rew[0], torch.tensor([1.0, -1.0], device=CUDA_DEVICE))
            assert torch.allclose(rew[1], torch.zeros(2, device=CUDA_DEVICE))
            assert torch.allclose(rew[2], torch.tensor([-1.0, 1.0], device=CUDA_DEVICE))
            assert torch.allclose(rew[3], torch.zeros(2, device=CUDA_DEVICE))

            # Terminal info MUST reflect pre-reset terminal step (not clobbered by auto_reset!)
            assert torch.equal(info["done_mask"], torch.tensor([True, True, True, False], device=CUDA_DEVICE))
            assert torch.equal(info["is_goal"], torch.tensor([1, 0, 1, 0], dtype=torch.uint8, device=CUDA_DEVICE))
            assert info["scoring_team"][0].item() == 0
            assert info["scoring_team"][2].item() == 1
            assert info["ball"][0, 1].item() > 5215.5
            assert info["ball"][2, 1].item() < -5215.5

            # Live state and returned obs[done_mask] MUST reflect fresh reset episodes
            assert torch.equal(env.state.is_goal, torch.zeros(4, dtype=torch.uint8, device=CUDA_DEVICE))
            assert torch.equal(env.state.tick_count, torch.tensor([0, 0, 0, 12], dtype=torch.uint32, device=CUDA_DEVICE))

            # Blue car (index 0) normalized ball pos in obs[done_mask] must be at kickoff center (0, 0, 93.15/2300)
            expected_ball_obs = torch.tensor([0.0, 0.0, BALL_RESTING_HEIGHT / 2300.0], device=CUDA_DEVICE)
            for done_env in (0, 1, 2):
                assert torch.allclose(obs[done_env, 0, 0:3], expected_ball_obs, atol=1e-4)
        finally:
            env.close()

    def test_auto_reset_false_retains_terminal_state_until_manual_reset(self) -> None:
        from rlgym_cuda import GoalCondition, GoalReward, RLGymCudaEnv

        env = RLGymCudaEnv(
            num_envs=2,
            team_size=1,
            tick_skip=8,
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            auto_reset=False,
            device=CUDA_DEVICE,
        )
        try:
            env.reset()
            ball_state = env.state.ball_obs.clone()
            ball_state[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            env.transition_engine.set_ball_state(ball_state)

            obs, rew, term, trunc, info = env.step(torch.zeros((2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE))
            _assert_all_cuda_and_finite(obs, rew, term, trunc, info)
            assert torch.equal(term, torch.tensor([True, False], device=CUDA_DEVICE))
            assert env.state.is_goal[0].item() == 1
            assert obs[0, 0, 1].item() > 2.0  # ball still in Orange goal (5220 / 2300 > 2.2)

            # Manual masked reset clears env 0 only
            obs_after, _ = env.reset_masked(torch.tensor([True, False], device=CUDA_DEVICE))
            assert env.state.is_goal[0].item() == 0
            assert env.state.tick_count[0].item() == 0
            assert abs(obs_after[0, 0, 1].item()) < 1e-4
        finally:
            env.close()


class TestMultiStepRolloutAndDataPtrStability:
    def test_multi_step_rollout_and_dlpack_data_ptr_stability(self) -> None:
        from rlgym_cuda import (
            CombinedReward,
            DefaultObs,
            GoalCondition,
            GoalReward,
            LookupTableAction,
            RLGymCudaEnv,
            RandomStateMutator,
            TimeoutCondition,
            TouchReward,
            VelocityBallToGoalReward,
            VelocityPlayerToBallReward,
        )

        env = RLGymCudaEnv(
            num_envs=16,
            team_size=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=3, device=CUDA_DEVICE),
            action_parser=LookupTableAction(device=CUDA_DEVICE),
            reward_fn=CombinedReward(
                (GoalReward(), 10.0),
                (TouchReward(), 1.0),
                (VelocityBallToGoalReward(), 0.5),
                (VelocityPlayerToBallReward(), 0.1),
            ),
            state_mutator=RandomStateMutator(device=CUDA_DEVICE),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=1.0),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            obs, _ = env.reset()
            assert obs.shape == (16, 4, 169)

            # Record initial DLPack / pre-allocated VRAM addresses
            s = env.state
            initial_ptrs = {
                "car_obs": s.car_obs.data_ptr(),
                "ball_obs": s.ball_obs.data_ptr(),
                "boost": s.boost.data_ptr(),
                "on_ground": s.on_ground.data_ptr(),
                "has_flipped": s.has_flipped.data_ptr(),
                "pad_is_active": s.pad_is_active.data_ptr(),
                "pad_cooldown": s.pad_cooldown.data_ptr(),
                "is_goal": s.is_goal.data_ptr(),
                "tick_count": s.tick_count.data_ptr(),
                "total_touches": s.total_touches.data_ptr(),
                "delta_touches": s.delta_touches.data_ptr(),
                "team_ids": s.team_ids.data_ptr(),
            }

            gen = torch.Generator(device=CUDA_DEVICE).manual_seed(42)
            for step_idx in range(40):
                actions = torch.randint(0, 90, (16, 4), generator=gen, device=CUDA_DEVICE, dtype=torch.int64)
                obs, rew, term, trunc, info = env.step(actions)
                _assert_all_cuda_and_finite(obs, rew, term, trunc, info)
                assert obs.shape == (16, 4, 169)
                assert rew.shape == (16, 4)

                # Verify zero-copy underlying VRAM addresses remain stable across step & auto_reset
                for attr, ptr in initial_ptrs.items():
                    assert getattr(env.state, attr).data_ptr() == ptr, (
                        f"data_ptr changed for {attr!r} at step {step_idx}"
                    )

            # Explicit reset and reset_masked also preserve underlying DLPack VRAM pointers
            env.reset_masked(torch.arange(16, device=CUDA_DEVICE) % 2 == 0)
            for attr, ptr in initial_ptrs.items():
                assert getattr(env.state, attr).data_ptr() == ptr, f"data_ptr changed for {attr!r} after reset_masked"

            env.reset()
            for attr, ptr in initial_ptrs.items():
                assert getattr(env.state, attr).data_ptr() == ptr, f"data_ptr changed for {attr!r} after reset"
        finally:
            env.close()
