"""Black-box smoke and CLI contract tests for examples/train_ppo_gpu.py."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda PPO smoke tests",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "examples" / "train_ppo_gpu.py"

REQUIRED_METRIC_KEYS = (
    "sps_env",
    "sps_train",
    "mean_reward",
    "policy_loss",
    "value_loss",
    "entropy",
)


def _run_cli(args: List[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _parse_metric_line(stdout: str) -> Dict[str, float]:
    metric_lines = [line for line in stdout.splitlines() if "sps_train=" in line]
    assert metric_lines, f"Expected update metric lines in stdout:\n{stdout}"
    last = metric_lines[-1]
    parsed: Dict[str, float] = {}
    for key in REQUIRED_METRIC_KEYS:
        m = re.search(rf"\b{key}=\s*([+\-0-9.,]+)", last)
        assert m is not None, f"Missing {key!r} in metric line: {last!r}"
        parsed[key] = float(m.group(1).replace(",", ""))
    return parsed


def _assert_no_nan_inf(text: str) -> None:
    assert not re.search(r"\b(?:nan|inf|-inf)\b", text, flags=re.IGNORECASE), (
        f"Found NaN/Inf in output:\n{text}"
    )


class TestTrainPPOSmokeCLI:
    @pytest.mark.parametrize(
        "cli_args,expected_mode_tag",
        [
            (["--smoke"], "mode=1v1"),
            (["--mode", "1v0", "--smoke"], "mode=1v0"),
            (["--mode", "2v2", "--smoke"], "mode=2v2"),
        ],
    )
    def test_smoke_modes_exit_zero_and_report_finite_metrics(
        self, cli_args: List[str], expected_mode_tag: str
    ) -> None:
        proc = _run_cli(cli_args)
        assert proc.returncode == 0, (
            f"CLI {cli_args} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert expected_mode_tag in proc.stdout
        _assert_no_nan_inf(proc.stdout)

        metrics = _parse_metric_line(proc.stdout)
        for key in REQUIRED_METRIC_KEYS:
            assert math.isfinite(metrics[key]), f"{key} not finite: {metrics[key]}"
        assert metrics["sps_env"] > 0.0
        assert metrics["sps_train"] > 0.0
        assert metrics["entropy"] > 0.0

    def test_explicit_overrides_precedence_over_smoke_defaults(self) -> None:
        proc = _run_cli(["--mode", "1v0", "--smoke", "--num-envs", "32", "--total-steps", "1024"])
        assert proc.returncode == 0, (
            f"CLI override run failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        _assert_no_nan_inf(proc.stdout)
        assert "N=32, C=1, T=16, batch=512" in proc.stdout
        assert "updates=2" in proc.stdout
        assert "global_steps=     1024" in proc.stdout
        metrics = _parse_metric_line(proc.stdout)
        assert all(math.isfinite(v) for v in metrics.values())

    def test_invalid_cli_args_exit_nonzero(self) -> None:
        proc = _run_cli(["--num-envs", "0"])
        assert proc.returncode != 0
        assert "--num-envs" in proc.stderr or "--num-envs" in proc.stdout


class TestTrainPPOProgrammaticAPI:
    def test_run_training_returns_finite_summary_dict_with_overrides(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("train_ppo_gpu", str(SCRIPT_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        args = mod.parse_args(["--mode", "1v0", "--smoke", "--num-envs", "32", "--total-steps", "1024"])
        summary = mod.run_training(args)

        assert isinstance(summary, dict)
        expected_keys = {
            "updates",
            "global_steps",
            "env_steps",
            "sps_env",
            "sps_train",
            "mean_reward",
            "touches",
            "goals",
            "total_touches",
            "total_goals",
            "policy_loss",
            "value_loss",
            "entropy",
            "vram_mb",
            "peak_vram_mb",
        }
        assert expected_keys.issubset(summary.keys())
        for k, v in summary.items():
            assert isinstance(v, float), f"summary[{k!r}] expected float, got {type(v).__name__}"
            assert math.isfinite(v), f"summary[{k!r}] not finite: {v}"

        assert summary["updates"] == 2.0
        assert summary["global_steps"] == 1024.0
        assert summary["env_steps"] == 1024.0
        assert summary["sps_env"] > 0.0
        assert summary["sps_train"] > 0.0

        bad_args = mod.parse_args(["--num-envs", "0"])
        with pytest.raises(ValueError):
            mod.run_training(bad_args)
