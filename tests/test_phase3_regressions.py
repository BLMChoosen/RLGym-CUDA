"""Phase 3 adversarial regression tests for RLGym-CUDA."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from rlgym_cuda import (
    ContinuousAction,
    CUDAGraphEnvWrapper,
    DefaultObs,
    GoalCondition,
    GoalReward,
    LookupTableAction,
    RLGymCudaEnv,
    TimeoutCondition,
    VelocityBallToGoalReward,
)
from rlgym_cuda.common_values import (
    BLUE_GOAL_BACK,
    BLUE_TEAM,
    ORANGE_GOAL_BACK,
    ORANGE_TEAM,
)
from rlgym_cuda.env import _needs_masked_reset


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for regression tests.")
    return torch.device("cuda:0")


class TestPhase3Regressions:
    """Reproducible regression tests discovered during Phase 3 Gate 2 probing."""

    def test_velocity_ball_to_goal_reflects_in_place_team_ids_mutation(self) -> None:
        """Mutating ``state.team_ids`` in place must not serve stale cached goal targets."""
        dev = _require_cuda()
        env = RLGymCudaEnv(num_envs=4, team_size=1, cars_per_env=2, tick_skip=8, device=dev)
        try:
            env.reset()
            state = env.state
            state.ball_pos.zero_()
            state.ball_vel.zero_()
            state.ball_vel[:, 1] = 1000.0

            rew_fn = VelocityBallToGoalReward(own_goal=False)
            rew_fn.reset(state, {})
            zeros_b = torch.zeros((4,), dtype=torch.bool, device=dev)

            # Warm cache with default [Blue, Orange] teams.
            _ = rew_fn.get_rewards(state, zeros_b, zeros_b, {})

            # Swap teams in env 0 in place (preserving tensor identity and data_ptr).
            state.team_ids[0, 0] = ORANGE_TEAM
            state.team_ids[0, 1] = BLUE_TEAM

            rew_fn.reset(state, {}, env_mask=None)
            actual = rew_fn.get_rewards(state, zeros_b, zeros_b, {})

            blue_g = torch.tensor(BLUE_GOAL_BACK, dtype=torch.float32, device=dev)
            orange_g = torch.tensor(ORANGE_GOAL_BACK, dtype=torch.float32, device=dev)
            target = torch.where((state.team_ids == BLUE_TEAM).unsqueeze(-1), orange_g, blue_g)
            diff = target - state.ball_pos.unsqueeze(1)
            expected = (
                (state.ball_vel.unsqueeze(1) * diff).sum(dim=-1)
                / diff.norm(dim=-1).clamp_min(1e-8)
                / rew_fn.max_speed
            )
            assert torch.allclose(actual, expected, atol=1e-5)
        finally:
            env.close()

    def test_no_touch_timeout_inside_cuda_graph_wrapper_matches_eager(self) -> None:
        """``NoTouchTimeoutCondition`` must keep static GPU buffer pointers across CUDA Graph replay."""
        _require_cuda()
        # Run in an isolated subprocess so any CUDA illegal-memory-access failure
        # does not poison the parent pytest CUDA context.
        script = """
import torch
from rlgym_cuda import (
    CUDAGraphEnvWrapper,
    DefaultObs,
    GoalCondition,
    LookupTableAction,
    NoTouchTimeoutCondition,
    RLGymCudaEnv,
    TouchReward,
)

dev = torch.device("cuda:0")

def make_env():
    return RLGymCudaEnv(
        num_envs=4,
        team_size=1,
        cars_per_env=2,
        tick_skip=8,
        obs_builder=DefaultObs(zero_padding=None, device=dev),
        action_parser=LookupTableAction(device=dev),
        reward_fn=TouchReward(),
        termination_cond=GoalCondition(),
        truncation_cond=NoTouchTimeoutCondition(timeout_seconds=0.5),
        auto_reset=True,
        device=dev,
    )

e_eager = make_env()
e_graph_inner = make_env()
w_graph = CUDAGraphEnvWrapper(e_graph_inner, warmup_steps=3)
try:
    e_eager.reset()
    w_graph.reset()
    idle = torch.zeros((4, 2), dtype=torch.int64, device=dev)
    for step_i in range(1, 25):
        oe, re, te, tre, _ = e_eager.step(idle)
        og, rg, tg, trg, _ = w_graph.step(idle)
        assert torch.equal(te, tg), f"terminated mismatch at step {step_i}"
        assert torch.equal(tre, trg), f"truncated mismatch at step {step_i}: eager={tre.tolist()}, graph={trg.tolist()}"
        assert torch.allclose(re, rg, atol=1e-5), f"reward mismatch at step {step_i}"
        assert torch.allclose(oe, og, atol=1e-5), f"obs mismatch at step {step_i}"
finally:
    e_eager.close()
    w_graph.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"NoTouchTimeoutCondition failed inside CUDAGraphEnvWrapper "
            f"(rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    def test_cuda_graph_step_action_shape_validation_matches_eager(self) -> None:
        """``CUDAGraphEnvWrapper.step`` must reject invalid shapes with matching ``numel()`` like eager."""
        dev = _require_cuda()

        # 1. Discrete (LookupTableAction)
        e_disc_eager = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            cars_per_env=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=None, device=dev),
            action_parser=LookupTableAction(device=dev),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=10.0),
            auto_reset=True,
            device=dev,
        )
        e_disc_graph = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            cars_per_env=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=None, device=dev),
            action_parser=LookupTableAction(device=dev),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=10.0),
            auto_reset=True,
            device=dev,
        )
        w_disc = CUDAGraphEnvWrapper(e_disc_graph, warmup_steps=2)
        try:
            e_disc_eager.reset()
            w_disc.reset()
            bad_disc = torch.zeros((2, 4), dtype=torch.int64, device=dev)
            with pytest.raises(ValueError):
                e_disc_eager.step(bad_disc)
            with pytest.raises(ValueError):
                w_disc.step(bad_disc)

            base = torch.arange(8, dtype=torch.int64, device=dev)
            for valid_shape in ((4, 2), (4, 2, 1), (8,), (8, 1)):
                e_disc_eager.reset()
                w_disc.reset()
                act = base.reshape(valid_shape)
                oe, re, te, tre, _ = e_disc_eager.step(act)
                og, rg, tg, trg, _ = w_disc.step(act)
                assert torch.equal(te, tg), f"terminated mismatch for shape {valid_shape}"
                assert torch.equal(tre, trg), f"truncated mismatch for shape {valid_shape}"
                assert torch.allclose(re, rg, atol=1e-5), f"reward mismatch for shape {valid_shape}"
                assert torch.allclose(oe, og, atol=1e-5), f"obs mismatch for shape {valid_shape}"
        finally:
            e_disc_eager.close()
            w_disc.close()

        # 2. Continuous (ContinuousAction)
        e_cont_eager = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            cars_per_env=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=None, device=dev),
            action_parser=ContinuousAction(device=dev),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=10.0),
            auto_reset=True,
            device=dev,
        )
        e_cont_graph = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            cars_per_env=2,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=None, device=dev),
            action_parser=ContinuousAction(device=dev),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=TimeoutCondition(timeout_seconds=10.0),
            auto_reset=True,
            device=dev,
        )
        w_cont = CUDAGraphEnvWrapper(e_cont_graph, warmup_steps=2)
        try:
            e_cont_eager.reset()
            w_cont.reset()
            bad_cont = torch.zeros((2, 4, 8), dtype=torch.float32, device=dev)
            with pytest.raises(ValueError):
                e_cont_eager.step(bad_cont)
            with pytest.raises(ValueError):
                w_cont.step(bad_cont)

            gen = torch.Generator(device=dev).manual_seed(99)
            base_cont = torch.rand((8, 8), generator=gen, dtype=torch.float32, device=dev) * 2.0 - 1.0
            for valid_shape in ((4, 2, 8), (8, 8)):
                e_cont_eager.reset()
                w_cont.reset()
                act = base_cont.reshape(valid_shape)
                oe, re, te, tre, _ = e_cont_eager.step(act)
                og, rg, tg, trg, _ = w_cont.step(act)
                assert torch.equal(te, tg), f"terminated mismatch for shape {valid_shape}"
                assert torch.equal(tre, trg), f"truncated mismatch for shape {valid_shape}"
                assert torch.allclose(re, rg, atol=1e-5), f"reward mismatch for shape {valid_shape}"
                assert torch.allclose(oe, og, atol=1e-5), f"obs mismatch for shape {valid_shape}"
        finally:
            e_cont_eager.close()
            w_cont.close()

    def test_instance_assigned_reset_override_called_on_auto_reset(self) -> None:
        """Instance-level ``.reset`` overrides on built-ins must still execute during ``auto_reset=True``."""
        dev = _require_cuda()
        calls: dict[str, list[torch.Tensor | None]] = {
            "obs": [],
            "act": [],
            "term": [],
            "rew": [],
        }

        obs_builder = DefaultObs(zero_padding=None, device=dev)
        action_parser = LookupTableAction(device=dev)
        term_cond = GoalCondition()
        reward_fn = GoalReward()

        orig_obs_reset = obs_builder.reset
        orig_act_reset = action_parser.reset
        orig_term_reset = term_cond.reset
        orig_rew_reset = reward_fn.reset

        def obs_reset(initial_state, shared_info, env_mask=None):
            calls["obs"].append(env_mask)
            return orig_obs_reset(initial_state, shared_info, env_mask=env_mask)

        def act_reset(initial_state, shared_info, env_mask=None):
            calls["act"].append(env_mask)
            return orig_act_reset(initial_state, shared_info, env_mask=env_mask)

        def term_reset(initial_state, shared_info, env_mask=None):
            calls["term"].append(env_mask)
            return orig_term_reset(initial_state, shared_info, env_mask=env_mask)

        def rew_reset(initial_state, shared_info, env_mask=None):
            calls["rew"].append(env_mask)
            return orig_rew_reset(initial_state, shared_info, env_mask=env_mask)

        obs_builder.reset = obs_reset  # type: ignore[method-assign]
        action_parser.reset = act_reset  # type: ignore[method-assign]
        term_cond.reset = term_reset  # type: ignore[method-assign]
        reward_fn.reset = rew_reset  # type: ignore[method-assign]

        assert "reset" in obs_builder.__dict__
        assert _needs_masked_reset(obs_builder) is True
        assert _needs_masked_reset(action_parser) is True
        assert _needs_masked_reset(term_cond) is True
        assert _needs_masked_reset(reward_fn) is True

        env = RLGymCudaEnv(
            num_envs=4,
            team_size=1,
            cars_per_env=2,
            tick_skip=8,
            obs_builder=obs_builder,
            action_parser=action_parser,
            reward_fn=reward_fn,
            termination_cond=term_cond,
            truncation_cond=TimeoutCondition(timeout_seconds=10.0),
            auto_reset=True,
            device=dev,
        )
        try:
            env.reset()
            for k in calls:
                calls[k].clear()

            env.step(torch.zeros((4, 2), dtype=torch.int64, device=dev))
            for k, mask_list in calls.items():
                assert len(mask_list) == 1, f"Expected masked reset call on {k}"
                assert mask_list[0] is not None and mask_list[0].shape == (4,)
        finally:
            env.close()
