"""Tests for PPO checkpointing, resume, rendering, compile fallback, and error guards."""

from __future__ import annotations

import importlib.util
import json
import math
import socket
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import torch

from rlgym_cuda.compile_utils import is_triton_available

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for rlgym-cuda PPO checkpoint/render tests",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "examples" / "train_ppo_gpu.py"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_ppo_gpu", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_all_tensors_finite(obj: Any) -> None:
    if isinstance(obj, torch.Tensor):
        assert torch.isfinite(obj).all(), f"Found non-finite tensor of shape {tuple(obj.shape)}"
    elif isinstance(obj, dict):
        for val in obj.values():
            _assert_all_tensors_finite(val)
    elif isinstance(obj, (list, tuple)):
        for val in obj:
            _assert_all_tensors_finite(val)


class TestTrainPPOCheckpointAndResume:
    def test_save_checkpoint_writes_weights_only_payload_and_finite_tensors(
        self, tmp_path: Path
    ) -> None:
        mod = _load_train_module()
        ckpt_path = tmp_path / "nested" / "dir" / "ppo_1v0.pt"

        args = mod.parse_args(
            [
                "--mode",
                "1v0",
                "--smoke",
                "--num-envs",
                "16",
                "--rollout-steps",
                "8",
                "--total-steps",
                "256",
                "--minibatch-size",
                "64",
                "--timeout-seconds",
                "20.0",
                "--hidden-dim",
                "128",
                "--save-checkpoint",
                str(ckpt_path),
            ]
        )
        summary = mod.run_training(args)

        assert ckpt_path.is_file()
        assert summary["updates"] == 2.0
        assert summary["global_steps"] == 256.0
        assert summary["env_steps"] == 256.0

        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        expected_keys = {
            "model_state_dict",
            "optimizer_state_dict",
            "update",
            "global_steps",
            "env_steps",
            "total_touches",
            "total_goals",
            "config",
        }
        assert expected_keys.issubset(loaded.keys())
        assert loaded["update"] == 2
        assert loaded["global_steps"] == 256
        assert loaded["env_steps"] == 256
        assert math.isclose(float(loaded["total_touches"]), summary["total_touches"])
        assert math.isclose(float(loaded["total_goals"]), summary["total_goals"])

        _assert_all_tensors_finite(loaded["model_state_dict"])
        _assert_all_tensors_finite(loaded["optimizer_state_dict"])

        cfg = loaded["config"]
        assert isinstance(cfg, dict)
        assert cfg["mode"] == "1v0"
        assert cfg["obs_dim"] == 64
        assert cfg["num_actions"] == 90
        assert cfg["hidden_dim"] == 128
        assert math.isclose(float(cfg["timeout_seconds"]), 20.0)
        for k, v in cfg.items():
            assert isinstance(v, (int, float, str, bool)), (
                f"config[{k!r}] must be primitive/string, got {type(v).__name__}"
            )

    def test_resume_restores_state_and_completes_cumulative_steps(
        self, tmp_path: Path
    ) -> None:
        mod = _load_train_module()
        ckpt1 = tmp_path / "stage1.pt"
        ckpt2 = tmp_path / "stage2.pt"

        args1 = mod.parse_args(
            [
                "--mode",
                "1v0",
                "--smoke",
                "--num-envs",
                "16",
                "--rollout-steps",
                "8",
                "--total-steps",
                "256",
                "--minibatch-size",
                "64",
                "--save-checkpoint",
                str(ckpt1),
            ]
        )
        summary1 = mod.run_training(args1)
        assert summary1["updates"] == 2.0
        assert summary1["global_steps"] == 256.0

        args2 = mod.parse_args(
            [
                "--mode",
                "1v0",
                "--smoke",
                "--num-envs",
                "16",
                "--rollout-steps",
                "8",
                "--total-steps",
                "512",
                "--minibatch-size",
                "64",
                "--resume",
                str(ckpt1),
                "--save-checkpoint",
                str(ckpt2),
            ]
        )
        summary2 = mod.run_training(args2)
        assert summary2["updates"] == 4.0
        assert summary2["global_steps"] == 512.0
        assert summary2["env_steps"] == 512.0
        assert summary2["total_touches"] >= summary1["total_touches"]
        assert summary2["total_goals"] >= summary1["total_goals"]
        for k, v in summary2.items():
            assert math.isfinite(v), f"Resumed summary[{k!r}] not finite: {v}"

        loaded1 = torch.load(ckpt1, map_location="cpu", weights_only=True)
        loaded2 = torch.load(ckpt2, map_location="cpu", weights_only=True)
        assert loaded2["update"] == 4
        assert loaded2["global_steps"] == 512
        # Verify weights actually updated during resumed training
        diffs = [
            (loaded2["model_state_dict"][k] - loaded1["model_state_dict"][k]).abs().max().item()
            for k in loaded1["model_state_dict"]
        ]
        assert max(diffs) > 0.0

    def test_resume_and_render_error_guards(self, tmp_path: Path) -> None:
        mod = _load_train_module()
        missing_path = tmp_path / "does_not_exist.pt"

        # 1. Missing --resume file -> FileNotFoundError
        with pytest.raises(FileNotFoundError):
            mod.run_training(
                mod.parse_args(
                    ["--mode", "1v0", "--smoke", "--resume", str(missing_path)]
                )
            )

        # Create a valid 1v0 checkpoint (global_steps=256)
        ckpt_path = tmp_path / "valid_1v0.pt"
        mod.run_training(
            mod.parse_args(
                [
                    "--mode",
                    "1v0",
                    "--smoke",
                    "--num-envs",
                    "16",
                    "--rollout-steps",
                    "8",
                    "--total-steps",
                    "256",
                    "--minibatch-size",
                    "64",
                    "--save-checkpoint",
                    str(ckpt_path),
                ]
            )
        )

        # 2. Mode mismatch -> ValueError
        with pytest.raises(ValueError, match="mode"):
            mod.run_training(
                mod.parse_args(
                    [
                        "--mode",
                        "1v1",
                        "--smoke",
                        "--num-envs",
                        "16",
                        "--rollout-steps",
                        "8",
                        "--total-steps",
                        "1024",
                        "--resume",
                        str(ckpt_path),
                    ]
                )
            )

        # 3. obs_dim mismatch -> ValueError
        bad_obs_ckpt = tmp_path / "bad_obs_dim.pt"
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        payload["config"]["obs_dim"] = 999
        torch.save(payload, bad_obs_ckpt)
        with pytest.raises(ValueError, match="obs_dim"):
            mod.run_training(
                mod.parse_args(
                    [
                        "--mode",
                        "1v0",
                        "--smoke",
                        "--num-envs",
                        "16",
                        "--rollout-steps",
                        "8",
                        "--total-steps",
                        "512",
                        "--resume",
                        str(bad_obs_ckpt),
                    ]
                )
            )

        # 4. --total-steps <= resumed_global_steps -> ValueError
        with pytest.raises(ValueError, match="total-steps"):
            mod.run_training(
                mod.parse_args(
                    [
                        "--mode",
                        "1v0",
                        "--smoke",
                        "--num-envs",
                        "16",
                        "--rollout-steps",
                        "8",
                        "--total-steps",
                        "256",
                        "--resume",
                        str(ckpt_path),
                    ]
                )
            )

        # 5. Remaining steps < batch_size -> ValueError
        with pytest.raises(ValueError, match="Remaining steps"):
            mod.run_training(
                mod.parse_args(
                    [
                        "--mode",
                        "1v0",
                        "--smoke",
                        "--num-envs",
                        "16",
                        "--rollout-steps",
                        "8",
                        "--total-steps",
                        "300",
                        "--resume",
                        str(ckpt_path),
                    ]
                )
            )

        # 6. Invalid --render-env (-1 and >= num_envs) -> ValueError
        for bad_idx in (-1, 16, 100):
            with pytest.raises(ValueError, match="render-env"):
                mod.run_training(
                    mod.parse_args(
                        [
                            "--mode",
                            "1v0",
                            "--smoke",
                            "--num-envs",
                            "16",
                            "--render-env",
                            str(bad_idx),
                        ]
                    )
                )

    def test_simplenamespace_backward_compatibility(self) -> None:
        mod = _load_train_module()
        legacy_ns = SimpleNamespace(
            mode="1v0",
            smoke=True,
            num_envs=16,
            total_steps=128,
            rollout_steps=8,
            tick_skip=8,
            seed=42,
            lr=3e-4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            update_epochs=1,
            minibatch_size=64,
            max_grad_norm=0.5,
            device="cuda:0",
        )
        summary = mod.run_training(legacy_ns)
        assert summary["updates"] == 1.0
        assert summary["global_steps"] == 128.0
        assert all(math.isfinite(v) for v in summary.values())


class TestTrainPPORenderAndCompile:
    def test_render_env_zero_sends_valid_udp_json_packets(self) -> None:
        mod = _load_train_module()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(2.0)
        try:
            port = int(sock.getsockname()[1])
            args = mod.parse_args(
                [
                    "--mode",
                    "1v1",
                    "--smoke",
                    "--num-envs",
                    "4",
                    "--rollout-steps",
                    "4",
                    "--total-steps",
                    "32",
                    "--minibatch-size",
                    "16",
                    "--render-env",
                    "0",
                    "--render-host",
                    "127.0.0.1",
                    "--render-port",
                    str(port),
                ]
            )
            summary = mod.run_training(args)
            assert summary["updates"] == 1.0
            assert summary["global_steps"] == 32.0

            packets: List[Dict[str, Any]] = []
            for _ in range(4):
                raw, _ = sock.recvfrom(65535)
                payload = json.loads(raw.decode("utf-8"))
                packets.append(payload)

            assert len(packets) == 4
            for pkt in packets:
                assert pkt["gamemode"] == "soccar"
                assert set(("pos", "vel", "ang_vel", "forward", "up")).issubset(
                    pkt["ball_phys"].keys()
                )
                assert len(pkt["cars"]) == 2
                assert len(pkt["boost_pad_states"]) == 34
        finally:
            sock.close()

    def test_render_disabled_by_default_zero_overhead(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mod = _load_train_module()

        def _forbid_renderer(*args, **kwargs):
            raise AssertionError("RocketSimVisRenderer must not be instantiated when --render-env is None")

        monkeypatch.setattr(mod, "RocketSimVisRenderer", _forbid_renderer)
        args = mod.parse_args(
            [
                "--mode",
                "1v0",
                "--smoke",
                "--num-envs",
                "16",
                "--rollout-steps",
                "8",
                "--total-steps",
                "128",
                "--minibatch-size",
                "64",
            ]
        )
        summary = mod.run_training(args)
        assert summary["updates"] == 1.0

    def test_compile_flag_safe_fallback_and_cli_roundtrip(self, tmp_path: Path) -> None:
        mod = _load_train_module()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            args = mod.parse_args(
                [
                    "--mode",
                    "1v0",
                    "--smoke",
                    "--num-envs",
                    "16",
                    "--rollout-steps",
                    "8",
                    "--total-steps",
                    "128",
                    "--minibatch-size",
                    "64",
                    "--compile",
                ]
            )
            summary = mod.run_training(args)
        assert summary["updates"] == 1.0
        assert all(math.isfinite(v) for v in summary.values())
        if not is_triton_available():
            assert any("TritonMissing" in str(w.message) for w in caught)

        # CLI subprocess check with --save-checkpoint and --compile
        ckpt_path = tmp_path / "cli_ckpt.pt"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--mode",
                "1v0",
                "--smoke",
                "--num-envs",
                "16",
                "--rollout-steps",
                "8",
                "--total-steps",
                "128",
                "--minibatch-size",
                "64",
                "--compile",
                "--save-checkpoint",
                str(ckpt_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert ckpt_path.is_file()
