"""Black-box Phase 3 acceptance tests for RLGym-CUDA v0.2.0."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CUDA_DEVICE = torch.device("cuda:0")


def test_top_level_phase3_exports_resolve_at_runtime() -> None:
    import rlgym_cuda
    from rlgym_cuda import CUDAGraphEnvWrapper, is_triton_available, maybe_compile
    from rlgym_cuda.compile_utils import (
        is_triton_available as cu_triton,
        maybe_compile as cu_compile,
    )
    from rlgym_cuda.cuda_graph import CUDAGraphEnvWrapper as CGWrapper

    assert rlgym_cuda.__version__ == "0.2.0"
    assert CUDAGraphEnvWrapper is CGWrapper
    assert is_triton_available is cu_triton
    assert maybe_compile is cu_compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestPhase3AcceptanceGPU:
    def test_cuda_graph_static_buffer_aliasing_and_clone_contract(self) -> None:
        from rlgym_cuda import CUDAGraphEnvWrapper, DefaultObs, LookupTableAction, RLGymCudaEnv

        base_env = RLGymCudaEnv(
            num_envs=8,
            team_size=1,
            tick_skip=8,
            obs_builder=DefaultObs(zero_padding=None, device=CUDA_DEVICE),
            action_parser=LookupTableAction(device=CUDA_DEVICE),
            auto_reset=True,
            device=CUDA_DEVICE,
        )
        env = CUDAGraphEnvWrapper(base_env, warmup_steps=2)
        try:
            obs0, _ = env.reset()
            obs_ptr = obs0.data_ptr()

            actions1 = torch.zeros((8, 2), dtype=torch.int64, device=CUDA_DEVICE)
            obs1, rew1, term1, trunc1, _ = env.step(actions1)
            obs1_snapshot = obs1.clone()
            obs1_ptr = obs1.data_ptr()
            rew1_ptr = rew1.data_ptr()
            term1_ptr = term1.data_ptr()
            trunc1_ptr = trunc1.data_ptr()
            assert obs1_ptr == obs_ptr

            actions2 = torch.full((8, 2), 45, dtype=torch.int64, device=CUDA_DEVICE)
            obs2, rew2, term2, trunc2, _ = env.step(actions2)
            assert obs2.data_ptr() == obs1_ptr
            assert rew2.data_ptr() == rew1_ptr
            assert term2.data_ptr() == term1_ptr
            assert trunc2.data_ptr() == trunc1_ptr
            # Static replay buffer updates in place while cloned snapshot remains intact
            assert not torch.equal(obs1, obs1_snapshot)
        finally:
            env.close()

    @pytest.mark.parametrize(
        "script_rel,extra_args,expected_markers",
        [
            (
                "examples/bench_rollout_gpu.py",
                ["--num-envs", "8", "--team-size", "1", "--warmup-steps", "1", "--steps", "2", "--cuda-graph"],
                ("Mode           : cuda-graph", "Env Steps/s"),
            ),
            (
                "examples/bench_rollout_gpu.py",
                ["--num-envs", "8", "--team-size", "1", "--warmup-steps", "1", "--steps", "2", "--compile"],
                ("Mode           : compile:inductor", "Env Steps/s"),
            ),
            (
                "examples/profile_rollout_gpu.py",
                ["--num-envs", "8", "--team-size", "1", "--warmup-steps", "1", "--steps", "2", "--cuda-graph"],
                ("Mode        : cuda-graph", "TOTAL (5 phases)"),
            ),
        ],
    )
    def test_benchmark_and_profiler_phase3_cli_flags(
        self,
        script_rel: str,
        extra_args: list[str],
        expected_markers: tuple[str, ...],
    ) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script_rel), *extra_args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        for marker in expected_markers:
            assert marker in proc.stdout, f"Missing {marker!r} in output:\n{proc.stdout}"
