"""Black-box acceptance tests for Phase 2 action parsers, rewards, and done conditions."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import pytest
import torch

from rlgym_cuda.common_values import BALL_RESTING_HEIGHT, CAR_RESTING_Z

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda Phase 2 catalog tests",
)

CUDA_DEVICE = torch.device("cuda:0")


class TestRepeatAction:
    @pytest.mark.parametrize("bad_repeats", [0, -1, -5, True, False, 1.5])
    def test_invalid_repeats_raises_value_error(self, bad_repeats: Any) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction, RepeatAction

        with pytest.raises(ValueError):
            RepeatAction(ContinuousAction(device=CUDA_DEVICE), repeats=bad_repeats)

    def test_repeats_1_passthrough_continuous_and_lookup(self) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction, LookupTableAction, RepeatAction
        from rlgym_cuda.api import BatchedTransitionEngine

        engine = BatchedTransitionEngine(num_envs=3, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            # ContinuousAction passthrough
            cont_base = ContinuousAction(device=CUDA_DEVICE)
            cont_rep = RepeatAction(cont_base, repeats=1)
            assert cont_rep.get_action_space(0) == ("continuous", 8)
            cont_rep.reset(engine.state, {})

            a1 = torch.full((3, 2, 8), 0.25, dtype=torch.float32, device=CUDA_DEVICE)
            a2 = torch.full((3, 2, 8), -0.5, dtype=torch.float32, device=CUDA_DEVICE)
            out1 = cont_rep.parse_actions(a1, engine.state, {})
            out2 = cont_rep.parse_actions(a2, engine.state, {})
            assert out1.device == CUDA_DEVICE and out1.dtype == torch.float32 and out1.shape == (6, 8)
            assert torch.allclose(out1, cont_base.parse_actions(a1, engine.state, {}))
            assert torch.allclose(out2, cont_base.parse_actions(a2, engine.state, {}))

            # LookupTableAction passthrough
            lut_base = LookupTableAction(device=CUDA_DEVICE)
            lut_rep = RepeatAction(lut_base, repeats=1)
            assert lut_rep.get_action_space(0) == ("discrete", 90)
            lut_rep.reset(engine.state, {})

            idx1 = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int64, device=CUDA_DEVICE)
            idx2 = torch.tensor([[10, 11], [12, 13], [14, 15]], dtype=torch.int64, device=CUDA_DEVICE)
            assert torch.allclose(
                lut_rep.parse_actions(idx1, engine.state, {}),
                lut_base.parse_actions(idx1, engine.state, {}),
            )
            assert torch.allclose(
                lut_rep.parse_actions(idx2, engine.state, {}),
                lut_base.parse_actions(idx2, engine.state, {}),
            )
        finally:
            engine.close()

    @pytest.mark.parametrize("parser_kind", ["lookup", "continuous"])
    def test_repeats_3_holds_action_and_masked_reset(self, parser_kind: str) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction, LookupTableAction, RepeatAction
        from rlgym_cuda.api import BatchedTransitionEngine

        engine = BatchedTransitionEngine(num_envs=4, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            if parser_kind == "lookup":
                base = LookupTableAction(device=CUDA_DEVICE)
                act_step1 = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int64, device=CUDA_DEVICE)
                act_step2 = torch.tensor([[20, 21], [22, 23], [24, 25], [26, 27]], dtype=torch.int64, device=CUDA_DEVICE)
                act_step3 = torch.tensor([[30, 31], [32, 33], [34, 35], [36, 37]], dtype=torch.int64, device=CUDA_DEVICE)
                act_step4 = torch.tensor([[40, 41], [42, 43], [44, 45], [46, 47]], dtype=torch.int64, device=CUDA_DEVICE)
            else:
                base = ContinuousAction(device=CUDA_DEVICE)
                act_step1 = torch.full((4, 2, 8), 0.2, dtype=torch.float32, device=CUDA_DEVICE)
                act_step2 = torch.full((4, 2, 8), -0.4, dtype=torch.float32, device=CUDA_DEVICE)
                act_step3 = torch.full((4, 2, 8), 0.7, dtype=torch.float32, device=CUDA_DEVICE)
                act_step4 = torch.full((4, 2, 8), -0.9, dtype=torch.float32, device=CUDA_DEVICE)

            exp1 = base.parse_actions(act_step1, engine.state, {}).reshape(4, 2, 8)
            exp2 = base.parse_actions(act_step2, engine.state, {}).reshape(4, 2, 8)
            exp4 = base.parse_actions(act_step4, engine.state, {}).reshape(4, 2, 8)

            rep = RepeatAction(base, repeats=3)
            rep.reset(engine.state, {})

            # Steps 1, 2, 3 all hold act_step1; step 4 refreshes to act_step4
            out1 = rep.parse_actions(act_step1, engine.state, {}).reshape(4, 2, 8)
            assert out1.device == CUDA_DEVICE and out1.dtype == torch.float32
            assert torch.allclose(out1, exp1)

            out2 = rep.parse_actions(act_step2, engine.state, {}).reshape(4, 2, 8)
            assert torch.allclose(out2, exp1)

            out3 = rep.parse_actions(act_step3, engine.state, {}).reshape(4, 2, 8)
            assert torch.allclose(out3, exp1)

            out4 = rep.parse_actions(act_step4, engine.state, {}).reshape(4, 2, 8)
            assert torch.allclose(out4, exp4)

            # Now all arenas are at remaining_repeats == 2 (from step 4).
            # Masked reset on arenas [1, 3] clears only their countdowns.
            mask = torch.tensor([False, True, False, True], dtype=torch.bool, device=CUDA_DEVICE)
            rep.reset(engine.state, {}, env_mask=mask)

            out_after_mask = rep.parse_actions(act_step2, engine.state, {}).reshape(4, 2, 8)
            # Masked arenas (1, 3) refreshed to act_step2; unmasked arenas (0, 2) kept act_step4
            assert torch.allclose(out_after_mask[0], exp4[0])
            assert torch.allclose(out_after_mask[1], exp2[1])
            assert torch.allclose(out_after_mask[2], exp4[2])
            assert torch.allclose(out_after_mask[3], exp2[3])
        finally:
            engine.close()

    def test_lazy_reallocation_without_reset_and_on_shape_change(self) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction, RepeatAction
        from rlgym_cuda.api import BatchedTransitionEngine

        rep = RepeatAction(ContinuousAction(device=CUDA_DEVICE), repeats=2)
        eng_small = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        eng_large = BatchedTransitionEngine(num_envs=3, cars_per_env=4, team_size=2, device=CUDA_DEVICE)
        try:
            # Skip reset() intentionally
            a_small_1 = torch.full((2, 2, 8), 0.3, dtype=torch.float32, device=CUDA_DEVICE)
            a_small_2 = torch.full((2, 2, 8), -0.3, dtype=torch.float32, device=CUDA_DEVICE)
            out1 = rep.parse_actions(a_small_1, eng_small.state, {}).clone()
            out2 = rep.parse_actions(a_small_2, eng_small.state, {})
            assert out1.shape == (4, 8)
            assert torch.allclose(out2, out1)

            # Dimension change without calling reset() reallocates cleanly
            a_large = torch.full((3, 4, 8), 0.8, dtype=torch.float32, device=CUDA_DEVICE)
            out_large = rep.parse_actions(a_large, eng_large.state, {})
            assert out_large.shape == (12, 8)
            assert out_large.device == CUDA_DEVICE
            assert torch.allclose(out_large[:, 0], torch.full((12,), 0.8, device=CUDA_DEVICE))
        finally:
            eng_small.close()
            eng_large.close()

    def test_invalid_env_mask_raises(self) -> None:
        from rlgym_cuda.action_parsers import ContinuousAction, RepeatAction
        from rlgym_cuda.api import BatchedTransitionEngine

        engine = BatchedTransitionEngine(num_envs=3, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            rep = RepeatAction(ContinuousAction(device=CUDA_DEVICE), repeats=2)
            with pytest.raises(TypeError):
                rep.reset(engine.state, {}, env_mask=[True, False, True])  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                rep.reset(engine.state, {}, env_mask=torch.tensor([True, False], device=CUDA_DEVICE))
            with pytest.raises(ValueError):
                rep.reset(engine.state, {}, env_mask=torch.tensor([True, False, True], device="cpu"))
        finally:
            engine.close()


class TestSaveBoostReward:
    @pytest.mark.parametrize("bad_exp", [0.0, -0.5, -1.0, float("nan"), float("inf"), float("-inf"), True])
    def test_invalid_exponent_raises_value_error(self, bad_exp: Any) -> None:
        from rlgym_cuda.reward_functions import SaveBoostReward

        with pytest.raises(ValueError):
            SaveBoostReward(exponent=bad_exp)

    def test_values_and_custom_exponent_on_gpu(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import SaveBoostReward

        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            car_state = engine.state.car_obs.clone()
            car_state[0, 0, 13] = 0.0
            car_state[0, 1, 13] = 25.0
            car_state[1, 0, 13] = 100.0
            car_state[1, 1, 13] = 50.0
            engine.set_car_state(car_state)
            engine.state.refresh(engine.sim_env.get_car_observations(), engine.sim_env.get_info(), compute_deltas=False)

            flags = torch.zeros((2,), dtype=torch.bool, device=CUDA_DEVICE)
            rew_default = SaveBoostReward().get_rewards(engine.state, flags, flags, {})
            assert rew_default.shape == (2, 2)
            assert rew_default.dtype == torch.float32
            assert rew_default.device == CUDA_DEVICE
            assert torch.allclose(
                rew_default,
                torch.tensor([[0.0, 0.5], [1.0, math.sqrt(0.5)]], dtype=torch.float32, device=CUDA_DEVICE),
                atol=1e-5,
            )

            rew_linear = SaveBoostReward(exponent=1.0).get_rewards(engine.state, flags, flags, {})
            assert torch.allclose(
                rew_linear,
                torch.tensor([[0.0, 0.25], [1.0, 0.5]], dtype=torch.float32, device=CUDA_DEVICE),
                atol=1e-5,
            )

            rew_quad = SaveBoostReward(exponent=2.0).get_rewards(engine.state, flags, flags, {})
            assert torch.allclose(
                rew_quad,
                torch.tensor([[0.0, 0.0625], [1.0, 0.25]], dtype=torch.float32, device=CUDA_DEVICE),
                atol=1e-5,
            )
        finally:
            engine.close()


class TestDemoReward:
    def test_unreset_guard_raises_runtime_error(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import DemoReward

        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            rew_fn = DemoReward()
            flags = torch.zeros((2,), dtype=torch.bool, device=CUDA_DEVICE)
            with pytest.raises(RuntimeError):
                rew_fn.get_rewards(engine.state, flags, flags, {})
        finally:
            engine.close()

    def test_transition_sustained_masked_reset_and_2v2_team_credit(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import DemoReward

        # 2v2: team_ids per arena are [0 (Blue), 1 (Orange), 0 (Blue), 1 (Orange)]
        engine = BatchedTransitionEngine(num_envs=3, cars_per_env=4, team_size=2, device=CUDA_DEVICE)
        try:
            rew_fn = DemoReward(demo_reward=2.0, demoed_penalty=1.5)
            rew_fn.reset(engine.state, {})
            flags = torch.zeros((3,), dtype=torch.bool, device=CUDA_DEVICE)

            # Step 1:
            # - env 0: car 0 (Blue) demoed -> Blue victim gets -1.5, teammate car 2 gets 0.0, Orange cars (1,3) get +2.0
            # - env 1: cars 1 and 3 (both Orange) demoed -> Blue cars (0,2) get +4.0, victims (1,3) get -1.5
            # - env 2: no demos
            engine.state.is_demoed.zero_()
            engine.state.is_demoed[0, 0] = 1
            engine.state.is_demoed[1, 1] = 1
            engine.state.is_demoed[1, 3] = 1

            r1 = rew_fn.get_rewards(engine.state, flags, flags, {})
            assert r1.shape == (3, 4) and r1.dtype == torch.float32 and r1.device == CUDA_DEVICE
            assert torch.allclose(r1[0], torch.tensor([-1.5, 2.0, 0.0, 2.0], device=CUDA_DEVICE))
            assert torch.allclose(r1[1], torch.tensor([4.0, -1.5, 4.0, -1.5], device=CUDA_DEVICE))
            assert torch.allclose(r1[2], torch.zeros(4, device=CUDA_DEVICE))

            # Step 2: sustained is_demoed == 1 emits 0.0
            r2 = rew_fn.get_rewards(engine.state, flags, flags, {})
            assert torch.allclose(r2, torch.zeros((3, 4), device=CUDA_DEVICE))

            # Masked reset clears only env 0 while env 1 keeps its baseline (is_demoed == 1)
            engine.state.is_demoed[0, 0] = 0
            mask = torch.tensor([True, False, False], dtype=torch.bool, device=CUDA_DEVICE)
            rew_fn.reset(engine.state, {}, env_mask=mask)

            # Re-demo car 0 in env 0 -> fires again in env 0; env 1 remains 0.0
            engine.state.is_demoed[0, 0] = 1
            r3 = rew_fn.get_rewards(engine.state, flags, flags, {})
            assert torch.allclose(r3[0], torch.tensor([-1.5, 2.0, 0.0, 2.0], device=CUDA_DEVICE))
            assert torch.allclose(r3[1], torch.zeros(4, device=CUDA_DEVICE))
            assert torch.allclose(r3[2], torch.zeros(4, device=CUDA_DEVICE))
        finally:
            engine.close()

    def test_end_to_end_in_rlgym_cuda_env_auto_reset_and_terminal_demo(self) -> None:
        from rlgym_cuda import GoalCondition, RLGymCudaEnv
        from rlgym_cuda.reward_functions import DemoReward

        env = RLGymCudaEnv(
            num_envs=2,
            team_size=1,
            tick_skip=8,
            reward_fn=DemoReward(demo_reward=1.0, demoed_penalty=1.0),
            termination_cond=GoalCondition(),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        try:
            env.reset()

            # Stage a supersonic Blue->Orange collision in BOTH arenas, and a simultaneous goal in env 0 only
            car_state = env.state.car_obs.clone()
            for e in (0, 1):
                # Blue car (slot 0): at y=-150 moving +Y at 2300 uu/s (supersonic) facing +Y
                car_state[e, 0, 0:3] = torch.tensor([0.0, -150.0, CAR_RESTING_Z], device=CUDA_DEVICE)
                car_state[e, 0, 3:6] = torch.tensor([0.0, 2300.0, 0.0], device=CUDA_DEVICE)
                car_state[e, 0, 6:10] = torch.tensor(
                    [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], device=CUDA_DEVICE
                )
                # Orange car (slot 1): stationary directly in path at y=0
                car_state[e, 1, 0:3] = torch.tensor([0.0, 0.0, CAR_RESTING_Z], device=CUDA_DEVICE)
                car_state[e, 1, 3:6] = torch.tensor([0.0, 0.0, 0.0], device=CUDA_DEVICE)
                car_state[e, 1, 6:10] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=CUDA_DEVICE)
            env.transition_engine.set_car_state(car_state)

            ball_state = env.state.ball_obs.clone()
            ball_state[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            ball_state[1, 0:3] = torch.tensor([2000.0, 2000.0, BALL_RESTING_HEIGHT], device=CUDA_DEVICE)
            env.transition_engine.set_ball_state(ball_state)

            actions = torch.zeros((2, 2, 8), dtype=torch.float32, device=CUDA_DEVICE)
            actions[:, 0, 0] = 1.0  # Blue accelerates forward into Orange

            _, rew1, term1, _, _ = env.step(actions)
            assert term1[0].item() is True and term1[1].item() is False

            # Both arenas had Orange car 1 demoed on step 1
            assert torch.allclose(rew1[0], torch.tensor([1.0, -1.0], device=CUDA_DEVICE))
            assert torch.allclose(rew1[1], torch.tensor([1.0, -1.0], device=CUDA_DEVICE))
            # Auto-reset cleared env 0 back to kickoff (is_demoed == 0), while env 1 still has demoed car 1
            assert env.state.is_demoed[0, 1].item() == 0
            assert env.state.is_demoed[1, 1].item() == 1

            # Step 2:
            # - env 1 still has sustained is_demoed == 1 -> reward 0.0
            # - env 0 was re-baselined by auto-reset; staging a new demo in env 0 fires +1/-1 again
            car_state2 = env.state.car_obs.clone()
            car_state2[0, 0, 0:3] = torch.tensor([0.0, -150.0, CAR_RESTING_Z], device=CUDA_DEVICE)
            car_state2[0, 0, 3:6] = torch.tensor([0.0, 2300.0, 0.0], device=CUDA_DEVICE)
            car_state2[0, 0, 6:10] = torch.tensor(
                [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], device=CUDA_DEVICE
            )
            car_state2[0, 1, 0:3] = torch.tensor([0.0, 0.0, CAR_RESTING_Z], device=CUDA_DEVICE)
            car_state2[0, 1, 3:6] = torch.tensor([0.0, 0.0, 0.0], device=CUDA_DEVICE)
            env.transition_engine.set_car_state(car_state2)

            _, rew2, _, _, _ = env.step(actions)
            assert torch.allclose(rew2[0], torch.tensor([1.0, -1.0], device=CUDA_DEVICE))
            assert torch.allclose(rew2[1], torch.zeros(2, device=CUDA_DEVICE))
        finally:
            env.close()


class TestFaceBallReward:
    def test_facing_away_perpendicular_and_coincident(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import FaceBallReward

        # 4 cars in 1 env covering: facing (+1), away (-1), perpendicular (0), coincident (0)
        engine = BatchedTransitionEngine(num_envs=1, cars_per_env=4, team_size=2, device=CUDA_DEVICE)
        try:
            ball_state = torch.zeros((1, 13), dtype=torch.float32, device=CUDA_DEVICE)
            ball_state[0, 0:3] = torch.tensor([0.0, 0.0, 200.0], device=CUDA_DEVICE)
            ball_state[0, 6] = 1.0
            engine.set_ball_state(ball_state)

            # Identity quat (1,0,0,0) -> forward = +X (1, 0, 0)
            car_state = torch.zeros((1, 4, 14), dtype=torch.float32, device=CUDA_DEVICE)
            car_state[0, :, 6] = 1.0
            car_state[0, 0, 0:3] = torch.tensor([-500.0, 0.0, 200.0], device=CUDA_DEVICE)  # ball is +X -> +1.0
            car_state[0, 1, 0:3] = torch.tensor([500.0, 0.0, 200.0], device=CUDA_DEVICE)   # ball is -X -> -1.0
            car_state[0, 2, 0:3] = torch.tensor([0.0, -500.0, 200.0], device=CUDA_DEVICE)  # ball is +Y -> 0.0
            car_state[0, 3, 0:3] = torch.tensor([0.0, 0.0, 200.0], device=CUDA_DEVICE)     # coincident -> 0.0 (no NaN)
            engine.set_car_state(car_state)
            engine.state.refresh(engine.sim_env.get_car_observations(), engine.sim_env.get_info(), compute_deltas=False)

            flags = torch.zeros((1,), dtype=torch.bool, device=CUDA_DEVICE)
            rew = FaceBallReward().get_rewards(engine.state, flags, flags, {})
            assert rew.shape == (1, 4) and rew.dtype == torch.float32 and rew.device == CUDA_DEVICE
            assert torch.isfinite(rew).all()
            assert torch.allclose(
                rew,
                torch.tensor([[1.0, -1.0, 0.0, 0.0]], dtype=torch.float32, device=CUDA_DEVICE),
                atol=1e-5,
            )
        finally:
            engine.close()


class TestClipReward:
    @pytest.mark.parametrize(
        "min_r,max_r",
        [
            (2.0, 1.0),
            (float("nan"), 1.0),
            (-1.0, float("nan")),
            (True, 1.0),
            (-1.0, False),
        ],
    )
    def test_invalid_bounds_raise_value_error(self, min_r: Any, max_r: Any) -> None:
        from rlgym_cuda.reward_functions import ClipReward, SaveBoostReward

        with pytest.raises(ValueError):
            ClipReward(SaveBoostReward(), min_reward=min_r, max_reward=max_r)

    def test_clamping_and_masked_reset_forwarding(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.reward_functions import ClipReward, DemoReward

        engine = BatchedTransitionEngine(num_envs=2, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            child = DemoReward(demo_reward=5.0, demoed_penalty=4.0)
            clipped = ClipReward(child, min_reward=-2.0, max_reward=3.0)
            clipped.reset(engine.state, {})

            flags = torch.zeros((2,), dtype=torch.bool, device=CUDA_DEVICE)
            engine.state.is_demoed[0, 1] = 1
            engine.state.is_demoed[1, 0] = 1

            r1 = clipped.get_rewards(engine.state, flags, flags, {})
            assert r1.shape == (2, 2) and r1.dtype == torch.float32 and r1.device == CUDA_DEVICE
            assert torch.allclose(
                r1,
                torch.tensor([[3.0, -2.0], [-2.0, 3.0]], dtype=torch.float32, device=CUDA_DEVICE),
            )

            # Forward masked reset for env 0 only
            engine.state.is_demoed[0, 1] = 0
            clipped.reset(engine.state, {}, env_mask=torch.tensor([True, False], device=CUDA_DEVICE))

            engine.state.is_demoed[0, 1] = 1
            r2 = clipped.get_rewards(engine.state, flags, flags, {})
            assert torch.allclose(
                r2,
                torch.tensor([[3.0, -2.0], [0.0, 0.0]], dtype=torch.float32, device=CUDA_DEVICE),
            )
        finally:
            engine.close()


class TestAllCondition:
    def test_empty_all_condition_returns_all_false(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.done_conditions import AllCondition

        engine = BatchedTransitionEngine(num_envs=4, cars_per_env=2, team_size=1, device=CUDA_DEVICE)
        try:
            cond = AllCondition()
            cond.reset(engine.state, {})
            done = cond.is_done(engine.state, {})
            assert done.shape == (4,) and done.dtype == torch.bool and done.device == CUDA_DEVICE
            assert not done.any()
        finally:
            engine.close()

    def test_conjunction_and_masked_reset_forwarding(self) -> None:
        from rlgym_cuda.api import BatchedTransitionEngine
        from rlgym_cuda.done_conditions import AllCondition, GoalCondition, TimeoutCondition

        engine = BatchedTransitionEngine(num_envs=4, cars_per_env=2, team_size=1, tick_skip=12, device=CUDA_DEVICE)
        try:
            # 0.2s = 24 ticks -> 2 steps at tick_skip=12
            timeout_cond = TimeoutCondition(timeout_seconds=0.2)
            goal_cond = GoalCondition()
            all_cond = AllCondition(goal_cond, timeout_cond)
            all_cond.reset(engine.state, {})

            actions = torch.zeros((8, 8), dtype=torch.float32, device=CUDA_DEVICE)

            # Step 1 (12 ticks): goal in env 0 & env 1, no timeout yet -> all False
            ball_state = engine.state.ball_obs.clone()
            ball_state[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            ball_state[1, 0:3] = torch.tensor([0.0, -5220.0, 200.0], device=CUDA_DEVICE)
            engine.set_ball_state(ball_state)
            state = engine.step(actions, {})
            assert torch.equal(all_cond.is_done(state, {}), torch.tensor([False, False, False, False], device=CUDA_DEVICE))

            # Masked reset on env 1 only before step 2 -> resets timeout baseline for env 1
            engine.reset_masked(torch.tensor([False, True, False, False], device=CUDA_DEVICE), {})
            all_cond.reset(
                engine.state,
                {},
                env_mask=torch.tensor([False, True, False, False], device=CUDA_DEVICE),
            )

            # Step 2 (24 ticks for envs 0, 2, 3; 12 ticks for env 1):
            # - env 0: goal + timeout -> True
            # - env 1: goal, no timeout (due to masked reset) -> False
            # - env 2: timeout, no goal -> False
            # - env 3: neither -> False
            ball_state2 = engine.state.ball_obs.clone()
            ball_state2[0, 0:3] = torch.tensor([0.0, 5220.0, 200.0], device=CUDA_DEVICE)
            ball_state2[1, 0:3] = torch.tensor([0.0, -5220.0, 200.0], device=CUDA_DEVICE)
            engine.set_ball_state(ball_state2)
            state2 = engine.step(actions, {})

            assert torch.equal(
                all_cond.is_done(state2, {}),
                torch.tensor([True, False, False, False], device=CUDA_DEVICE),
            )
        finally:
            engine.close()
