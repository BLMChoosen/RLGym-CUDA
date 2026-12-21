"""Phase 3 adversarial regression tests for RLGym-CUDA."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from rlgym_cuda import (
    RLGymCudaEnv,
    VelocityBallToGoalReward,
)
from rlgym_cuda.common_values import (
    BLUE_GOAL_BACK,
    BLUE_TEAM,
    ORANGE_GOAL_BACK,
    ORANGE_TEAM,
)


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
