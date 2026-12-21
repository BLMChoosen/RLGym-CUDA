"""Black-box acceptance tests for reward functions, state mutators, and done conditions."""

from __future__ import annotations

import math

import pytest
import torch

from rlgym_cuda.common_values import (
    BALL_MAX_ANG_VEL,
    BALL_MAX_SPEED,
    BALL_RESTING_HEIGHT,
    BLUE_GOAL_BACK,
    CAR_MAX_ANG_VEL,
    CAR_MAX_SPEED,
    ORANGE_GOAL_BACK,
    TICKS_PER_SECOND,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda reward/mutator/done tests",
)

CUDA_DEVICE = torch.device("cuda:0")


@pytest.fixture()
def engine_2v2():
    from rlgym_cuda.api import BatchedTransitionEngine

    engine = BatchedTransitionEngine(num_envs=4, cars_per_env=4, team_size=2, tick_skip=8, device=CUDA_DEVICE)
    try:
        yield engine
    finally:
        engine.close()


class TestRewardFunctions:
    def test_touch_reward_multi_tick_detection(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import TouchReward

        # Use tick_skip=8 so collision occurs mid-step, proving delta_touches catches multi-tick touches
        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=1, team_size=1, tick_skip=8, device=CUDA_DEVICE)
        try:
            reward_fn = TouchReward()
            reward_fn.reset(engine.state, {})

            # Env 0: car moving fast (+Y) straight into ball ahead; Env 1: ball far away (no touch)
            ball_state = torch.zeros((2, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_state[0, 0:3] = torch.tensor([0.0, 190.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            ball_state[0, 6] = 1.0
            ball_state[1, 0:3] = torch.tensor([0.0, 3000.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            ball_state[1, 6] = 1.0
            engine.set_ball_state(ball_state)

            # Rotate car 0 to face +Y (yaw = pi/2)
            yaw_half = math.pi / 4.0
            car_state = torch.zeros((2, 1, 14), dtype=torch.float32, device=CUDA_DEVICE)
            car_state[0, 0, 0:3] = torch.tensor([0.0, 0.0, 17.03], device=CUDA_DEVICE)
            car_state[0, 0, 3:6] = torch.tensor([0.0, 2200.0, 0.0], device=CUDA_DEVICE)
            car_state[0, 0, 6:10] = torch.tensor([math.cos(yaw_half), 0.0, 0.0, math.sin(yaw_half)], device=CUDA_DEVICE)
            car_state[1, 0, 0:3] = torch.tensor([0.0, -2000.0, 17.03], device=CUDA_DEVICE)
            car_state[1, 0, 6] = 1.0
            engine.set_car_state(car_state)

            actions = torch.zeros((2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            actions[0, 0] = 1.0  # throttle forward in env 0
            state = engine.step(actions, {})

            assert state.delta_touches[0, 0].item() >= 1
            assert state.delta_touches[1, 0].item() == 0

            zeros_flag = torch.zeros((2,), dtype=torch.bool, device=CUDA_DEVICE)
            rew = reward_fn.get_rewards(state, zeros_flag, zeros_flag, {})
            assert rew.shape == (2, 1)
            assert rew.dtype == torch.float32
            assert rew.device == CUDA_DEVICE
            assert rew[0, 0].item() == 1.0
            assert rew[1, 0].item() == 0.0
        finally:
            engine.close()

    def test_goal_reward_blue_and_orange_polarity(self, engine_2v2) -> None:
        from rlgym_cuda.reward_functions import GoalReward

        reward_fn = GoalReward()
        reward_fn.reset(engine_2v2.state, {})

        # Env 0: Blue scores (ball in Orange goal Y > 5215.5)
        # Env 1: Orange scores (ball in Blue goal Y < -5215.5)
        # Env 2 & 3: No goal
        ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
        ball_state[:, 2] = 200.0
        ball_state[:, 6] = 1.0
        ball_state[0, 1] = 5220.0
        ball_state[1, 1] = -5220.0
        engine_2v2.set_ball_state(ball_state)

        actions = torch.zeros((16, 8), dtype=torch.float32, device=CUDA_DEVICE)
        state = engine_2v2.step(actions, {})

        assert state.is_goal[0].item() == 1 and state.scoring_team[0].item() == 0
        assert state.is_goal[1].item() == 1 and state.scoring_team[1].item() == 1
        assert state.is_goal[2].item() == 0 and state.is_goal[3].item() == 0

        term = state.is_goal.bool()
        trunc = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
        rew = reward_fn.get_rewards(state, term, trunc, {})

        assert rew.shape == (4, 4)
        assert rew.dtype == torch.float32
        assert rew.device == CUDA_DEVICE
        # Team IDs per env: [0=Blue, 1=Orange, 2=Blue, 3=Orange]
        assert torch.allclose(rew[0], torch.tensor([1.0, -1.0, 1.0, -1.0], device=CUDA_DEVICE))
        assert torch.allclose(rew[1], torch.tensor([-1.0, 1.0, -1.0, 1.0], device=CUDA_DEVICE))
        assert torch.allclose(rew[2], torch.zeros(4, device=CUDA_DEVICE))
        assert torch.allclose(rew[3], torch.zeros(4, device=CUDA_DEVICE))

    def test_event_reward_uses_all_delta_counters(self, engine_2v2) -> None:
        from rlgym_cuda.reward_functions import EventReward

        reward_fn = EventReward(touch=1.0, shot=2.5, save=3.0, goal=10.0, assist=4.0)
        state = engine_2v2.state
        reward_fn.reset(state, {})

        state.delta_touches.zero_()
        state.delta_shots.zero_()
        state.delta_saves.zero_()
        state.delta_goals.zero_()
        state.delta_assists.zero_()

        state.delta_touches[0, 0] = 2
        state.delta_shots[0, 0] = 1
        state.delta_saves[1, 1] = 1
        state.delta_goals[2, 2] = 1
        state.delta_assists[2, 0] = 1

        flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
        rew = reward_fn.get_rewards(state, flags, flags, {})
        assert rew.shape == (4, 4)
        assert rew.dtype == torch.float32
        assert rew.device == CUDA_DEVICE
        assert math.isclose(rew[0, 0].item(), 2 * 1.0 + 1 * 2.5, rel_tol=1e-5)
        assert math.isclose(rew[1, 1].item(), 3.0, rel_tol=1e-5)
        assert math.isclose(rew[2, 2].item(), 10.0, rel_tol=1e-5)
        assert math.isclose(rew[2, 0].item(), 4.0, rel_tol=1e-5)
        assert rew[3].abs().sum().item() == 0.0

    def test_velocity_ball_to_goal_reward(self, engine_2v2) -> None:
        from rlgym_cuda.reward_functions import VelocityBallToGoalReward

        ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
        ball_state[:, 2] = ORANGE_GOAL_BACK[2]
        ball_state[:, 6] = 1.0
        # Env 0: ball moving toward Orange goal (+Y) at 3000 uu/s
        ball_state[0, 4] = 3000.0
        # Env 1: ball moving toward Blue goal (-Y) at 6000 uu/s
        ball_state[1, 4] = -6000.0
        engine_2v2.set_ball_state(ball_state)
        engine_2v2.state.refresh(
            engine_2v2.sim_env.get_car_observations(),
            engine_2v2.sim_env.get_info(),
            compute_deltas=False,
        )

        flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
        r_std = VelocityBallToGoalReward(own_goal=False).get_rewards(engine_2v2.state, flags, flags, {})
        r_own = VelocityBallToGoalReward(own_goal=True).get_rewards(engine_2v2.state, flags, flags, {})

        assert r_std.shape == (4, 4) and r_std.dtype == torch.float32 and r_std.device == CUDA_DEVICE
        assert torch.allclose(r_std[0], torch.tensor([0.5, -0.5, 0.5, -0.5], device=CUDA_DEVICE), atol=1e-4)
        assert torch.allclose(r_std[1], torch.tensor([-1.0, 1.0, -1.0, 1.0], device=CUDA_DEVICE), atol=1e-4)
        assert torch.allclose(r_own, -r_std, atol=1e-5)

    def test_velocity_player_to_ball_reward(self, engine_2v2) -> None:
        from rlgym_cuda.reward_functions import VelocityPlayerToBallReward

        ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
        ball_state[:, 2] = 100.0
        ball_state[:, 6] = 1.0
        engine_2v2.set_ball_state(ball_state)

        car_state = torch.zeros((4, 4, 14), dtype=torch.float32, device=CUDA_DEVICE)
        car_state[:, :, 6] = 1.0
        # Car 0: at (0, -1000, 100) moving +Y (toward ball) at 1150 -> +0.5
        car_state[0, 0, 0:6] = torch.tensor([0.0, -1000.0, 100.0, 0.0, 1150.0, 0.0], device=CUDA_DEVICE)
        # Car 1: at (0, -1000, 100) moving -Y (away) at 2300 -> -1.0
        car_state[0, 1, 0:6] = torch.tensor([0.0, -1000.0, 100.0, 0.0, -2300.0, 0.0], device=CUDA_DEVICE)
        # Car 2: at (0, -1000, 100) moving +X (perpendicular) -> 0.0
        car_state[0, 2, 0:6] = torch.tensor([0.0, -1000.0, 100.0, 1000.0, 0.0, 0.0], device=CUDA_DEVICE)
        engine_2v2.set_car_state(car_state)
        engine_2v2.state.refresh(
            engine_2v2.sim_env.get_car_observations(),
            engine_2v2.sim_env.get_info(),
            compute_deltas=False,
        )

        flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
        rew = VelocityPlayerToBallReward().get_rewards(engine_2v2.state, flags, flags, {})
        assert rew.shape == (4, 4) and rew.dtype == torch.float32 and rew.device == CUDA_DEVICE
        assert torch.allclose(rew[0, :3], torch.tensor([0.5, -1.0, 0.0], device=CUDA_DEVICE), atol=1e-5)

    def test_align_ball_goal_reward_and_combined_reward(self, engine_2v2) -> None:
        from rlgym_cuda.reward_functions import (
            AlignBallGoalReward,
            CombinedReward,
            TouchReward,
            VelocityPlayerToBallReward,
        )

        ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
        ball_state[:, 2] = ORANGE_GOAL_BACK[2]
        ball_state[:, 6] = 1.0
        engine_2v2.set_ball_state(ball_state)

        car_state = torch.zeros((4, 4, 14), dtype=torch.float32, device=CUDA_DEVICE)
        car_state[:, :, 6] = 1.0
        # Blue car 0 behind ball along Y-axis -> both defense and offense align == +1.0
        car_state[0, 0, 0:3] = torch.tensor([0.0, -1000.0, BLUE_GOAL_BACK[2]], device=CUDA_DEVICE)
        car_state[0, 0, 3:6] = torch.tensor([0.0, 1150.0, 0.0], device=CUDA_DEVICE)
        # Blue car 2 ahead of ball on goal-line side -> car_to_ball is -Y, own_to_car is +Y, ball_to_target is +Y -> -1.0
        car_state[0, 2, 0:3] = torch.tensor([0.0, 1000.0, ORANGE_GOAL_BACK[2]], device=CUDA_DEVICE)
        engine_2v2.set_car_state(car_state)
        engine_2v2.state.refresh(
            engine_2v2.sim_env.get_car_observations(),
            engine_2v2.sim_env.get_info(),
            compute_deltas=False,
        )

        flags = torch.zeros((4,), dtype=torch.bool, device=CUDA_DEVICE)
        align_both = AlignBallGoalReward(defense=1.0, offense=1.0)
        align_def_only = AlignBallGoalReward(defense=1.0, offense=0.0)
        align_off_only = AlignBallGoalReward(defense=0.0, offense=1.0)
        align_zero = AlignBallGoalReward(defense=0.0, offense=0.0)
        r_align = align_both.get_rewards(engine_2v2.state, flags, flags, {})
        r_def = align_def_only.get_rewards(engine_2v2.state, flags, flags, {})
        r_off = align_off_only.get_rewards(engine_2v2.state, flags, flags, {})
        r_zero = align_zero.get_rewards(engine_2v2.state, flags, flags, {})

        assert torch.isfinite(r_align).all()
        assert math.isclose(r_align[0, 0].item(), 1.0, abs_tol=1e-4)
        assert math.isclose(r_align[0, 2].item(), -1.0, abs_tol=1e-4)
        assert math.isclose(r_def[0, 0].item(), 1.0, abs_tol=1e-4)
        assert math.isclose(r_off[0, 2].item(), -1.0, abs_tol=1e-4)
        assert torch.equal(r_zero, torch.zeros((4, 4), dtype=torch.float32, device=CUDA_DEVICE))

        # CombinedReward weighted sum and reset forwarding
        r_touch = TouchReward()
        r_vel = VelocityPlayerToBallReward()
        combined = CombinedReward((align_both, 2.0), r_vel, (r_touch, 0.5))
        combined.reset(engine_2v2.state, {}, env_mask=torch.tensor([True, False, False, False], device=CUDA_DEVICE))
        r_comb = combined.get_rewards(engine_2v2.state, flags, flags, {})
        expected = (
            2.0 * r_align
            + 1.0 * r_vel.get_rewards(engine_2v2.state, flags, flags, {})
            + 0.5 * r_touch.get_rewards(engine_2v2.state, flags, flags, {})
        )
        assert torch.allclose(r_comb, expected, atol=1e-5)


class TestStateMutators:
    def test_kickoff_mutator_default_and_randomized_3v3_no_slot_collision(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.state_mutators import KickoffMutator

        default_mut = KickoffMutator(randomize_positions=False)
        assert default_mut.requires_custom_reset is False

        rand_mut = KickoffMutator(randomize_positions=True)
        assert rand_mut.requires_custom_reset is True

        engine = BatchedTransitionEngine(num_envs=8, cars_per_env=6, team_size=3, device=CUDA_DEVICE)
        try:
            rand_mut.apply(engine, engine.state, {}, env_mask=None)
            engine.state.refresh(
                engine.sim_env.get_car_observations(),
                engine.sim_env.get_info(),
                compute_deltas=False,
            )

            # Ball at kickoff center
            expected_ball_pos = torch.tensor([0.0, 0.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            assert torch.allclose(engine.state.ball_pos, expected_ball_pos.unsqueeze(0).expand(8, 3), atol=1e-3)
            assert torch.allclose(engine.state.ball_vel, torch.zeros((8, 3), device=CUDA_DEVICE), atol=1e-4)

            # Within each arena, Blue cars (0, 2, 4) and Orange cars (1, 3, 5) must not share kickoff slots
            pos = engine.state.car_pos  # [8, 6, 3]
            for e in range(8):
                blue_pos = pos[e, [0, 2, 4], :2]
                orange_pos = pos[e, [1, 3, 5], :2]
                assert torch.pdist(blue_pos).min().item() > 100.0
                assert torch.pdist(orange_pos).min().item() > 100.0

            # Masked apply only mutates masked envs
            before_pos = engine.state.car_pos.clone()
            mask = torch.tensor([True, False, True, False, False, False, False, False], device=CUDA_DEVICE)
            # Perturb env 1 car pos slightly in VRAM to verify it stays untouched
            car_obs = engine.sim_env.get_car_observations()
            car_obs[1, 0, 0] = 123.45
            rand_mut.apply(engine, engine.state, {}, env_mask=mask)
            after_pos = engine.sim_env.get_car_observations()[..., 0:3]
            assert math.isclose(after_pos[1, 0, 0].item(), 123.45, abs_tol=1e-3)
            assert torch.allclose(after_pos[3:], before_pos[3:], atol=1e-4)
        finally:
            engine.close()

    def test_random_state_mutator_bounds_and_masked_isolation(self, engine_2v2) -> None:
        from rlgym_cuda.state_mutators import RandomStateMutator

        mutator = RandomStateMutator(
            max_ball_speed=4000.0,
            max_car_speed=2000.0,
            device=CUDA_DEVICE,
        )
        assert mutator.requires_custom_reset is True

        # Full reset
        mutator.apply(engine_2v2, engine_2v2.state, {}, env_mask=None)
        engine_2v2.state.refresh(
            engine_2v2.sim_env.get_car_observations(),
            engine_2v2.sim_env.get_info(),
            compute_deltas=False,
        )
        s = engine_2v2.state
        assert torch.isfinite(s.car_obs).all()
        assert torch.isfinite(s.ball_obs).all()
        assert torch.allclose(s.ball_quat.norm(dim=-1), torch.ones(4, device=CUDA_DEVICE), atol=1e-4)
        assert torch.allclose(s.car_quat.norm(dim=-1), torch.ones((4, 4), device=CUDA_DEVICE), atol=1e-4)
        assert (s.ball_vel.norm(dim=-1) <= 4000.0 + 1e-2).all()
        assert (s.car_vel.norm(dim=-1) <= 2000.0 + 1e-2).all()
        assert (s.ball_ang_vel.norm(dim=-1) <= BALL_MAX_ANG_VEL + 1e-3).all()
        assert (s.car_ang_vel.norm(dim=-1) <= CAR_MAX_ANG_VEL + 1e-3).all()
        assert (s.boost >= 0.0).all() and (s.boost <= 100.0 + 1e-3).all()

        # Partial masked reset preserves unmasked envs (1 and 3)
        car_before = s.car_obs.clone()
        ball_before = s.ball_obs.clone()
        mask = torch.tensor([True, False, True, False], device=CUDA_DEVICE)
        mutator.apply(engine_2v2, s, {}, env_mask=mask)
        car_after = engine_2v2.sim_env.get_car_observations()
        ball_after = engine_2v2.sim_env.get_ball_observations()

        assert torch.equal(car_after[[1, 3]], car_before[[1, 3]])
        assert torch.equal(ball_after[[1, 3]], ball_before[[1, 3]])
        assert not torch.equal(ball_after[[0, 2]], ball_before[[0, 2]])


class TestDoneConditions:
    def test_goal_condition(self, engine_2v2) -> None:
        from rlgym_cuda.done_conditions import GoalCondition

        cond = GoalCondition()
        cond.reset(engine_2v2.state, {})

        ball_state = torch.zeros((4, 13), dtype=torch.float32, device=CUDA_DEVICE)
        ball_state[:, 2] = 200.0
        ball_state[:, 6] = 1.0
        ball_state[2, 1] = 5220.0
        engine_2v2.set_ball_state(ball_state)
        state = engine_2v2.step(torch.zeros((16, 8), dtype=torch.float32, device=CUDA_DEVICE), {})

        done = cond.is_done(state, {})
        assert done.dtype == torch.bool and done.device == CUDA_DEVICE and done.shape == (4,)
        assert torch.equal(done, torch.tensor([False, False, True, False], device=CUDA_DEVICE))

    def test_timeout_condition_guard_and_masked_reset(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.done_conditions import TimeoutCondition

        engine = BatchedTransitionEngine(num_envs=4, cars_per_env=1, tick_skip=12, device=CUDA_DEVICE)
        try:
            # 0.2 seconds = 24 ticks -> 2 steps of tick_skip=12
            cond = TimeoutCondition(timeout_seconds=0.2)
            with pytest.raises(RuntimeError):
                cond.is_done(engine.state, {})

            cond.reset(engine.state, {})
            actions = torch.zeros((4, 8), dtype=torch.float32, device=CUDA_DEVICE)

            # Step 1 (12 ticks < 24): False
            state = engine.step(actions, {})
            assert torch.equal(cond.is_done(state, {}), torch.zeros(4, dtype=torch.bool, device=CUDA_DEVICE))

            # Selectively reset env 0 & 2 physics + timeout counter at tick 12
            mask = torch.tensor([True, False, True, False], device=CUDA_DEVICE)
            state = engine.reset_masked(mask, {})
            cond.reset(state, {}, env_mask=mask)

            # Step 2: env 1 & 3 reach 24 ticks -> True; env 0 & 2 are at 12 ticks -> False
            state = engine.step(actions, {})
            done = cond.is_done(state, {})
            assert done.dtype == torch.bool and done.device == CUDA_DEVICE
            assert torch.equal(done, torch.tensor([False, True, False, True], device=CUDA_DEVICE))
        finally:
            engine.close()

    def test_no_touch_timeout_condition_and_any_condition(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition

        engine = BatchedTransitionEngine(num_envs=3, cars_per_env=1, tick_skip=12, device=CUDA_DEVICE)
        try:
            # 0.2 seconds = 24 ticks without touch
            no_touch = NoTouchTimeoutCondition(timeout_seconds=0.2)
            with pytest.raises(RuntimeError):
                no_touch.is_done(engine.state, {})

            any_cond = AnyCondition(GoalCondition(), no_touch)
            any_cond.reset(engine.state, {})

            # Env 0: touch occurs on step 1 -> resets touch timer
            # Env 1: no touch, no goal -> times out on step 2
            # Env 2: scores goal on step 1 -> AnyCondition triggers on step 1
            ball_state = torch.zeros((3, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_state[:, 6] = 1.0
            ball_state[0, 0:3] = torch.tensor([0.0, 180.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            ball_state[1, 0:3] = torch.tensor([0.0, 3000.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            ball_state[2, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            engine.set_ball_state(ball_state)

            yaw_half = math.pi / 4.0
            car_state = torch.zeros((3, 1, 14), dtype=torch.float32, device=CUDA_DEVICE)
            car_state[:, 0, 2] = 17.03
            car_state[:, 0, 6] = 1.0
            car_state[0, 0, 3:6] = torch.tensor([0.0, 2200.0, 0.0], device=CUDA_DEVICE)
            car_state[0, 0, 6:10] = torch.tensor([math.cos(yaw_half), 0.0, 0.0, math.sin(yaw_half)], device=CUDA_DEVICE)
            car_state[1, 0, 1] = -2000.0
            car_state[2, 0, 1] = -2000.0
            engine.set_car_state(car_state)

            actions = torch.zeros((3, 8), dtype=torch.float32, device=CUDA_DEVICE)
            actions[0, 0] = 1.0
            state = engine.step(actions, {})

            assert state.delta_touches[0, 0].item() >= 1
            # Step 1: Env 0 touched (no timeout), Env 1 at 12 ticks (< 24), Env 2 scored goal -> AnyCondition True for Env 2
            assert torch.equal(no_touch.is_done(state, {}), torch.tensor([False, False, False], device=CUDA_DEVICE))
            assert torch.equal(any_cond.is_done(state, {}), torch.tensor([False, False, True], device=CUDA_DEVICE))

            # Reset Env 2 and clear Env 0's ball away so step 2 has no touch in Env 0
            mask = torch.tensor([False, False, True], device=CUDA_DEVICE)
            state = engine.reset_masked(mask, {})
            any_cond.reset(state, {}, env_mask=mask)

            # Move ball in Env 0 away so no touch occurs on step 2
            b2 = engine.sim_env.get_ball_observations().clone()
            b2[0, 1] = 3000.0
            b2[0, 3:6] = 0.0
            engine.set_ball_state(b2)

            state = engine.step(torch.zeros((3, 8), dtype=torch.float32, device=CUDA_DEVICE), {})
            # Env 0 touched at tick 12, so at tick 24 delta is 12 < 24 -> False; Env 1 never touched -> 24 >= 24 -> True
            assert torch.equal(no_touch.is_done(state, {}), torch.tensor([False, True, False], device=CUDA_DEVICE))
        finally:
            engine.close()
