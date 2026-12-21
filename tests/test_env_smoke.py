"""Black-box acceptance smoke tests for the RLGym-CUDA environment and oracle."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RLGYM_CUDA_DIR = Path(__file__).resolve().parents[1]
RLGYM_ORACLE_DIR = WORKSPACE_ROOT / "RLGym-Original"

EXPECTED_INFO_CUDA_KEYS = (
    "ball",
    "boost",
    "on_ground",
    "has_flip",
    "is_demoed",
    "is_supersonic",
    "ball_touched",
    "pad_is_active",
    "pad_cooldown",
    "step_touches",
    "total_goals",
)


def test_required_package_imports() -> None:
    """Verify core CUDA, physics, RLGym API, and rlgym_cuda packages import cleanly."""
    import rlgym
    import rlgym.api
    import rlgym_cuda
    import rocketsim_cuda
    from rocketsim_cuda import RocketSimBatchedEnv

    assert hasattr(torch, "__version__")
    assert hasattr(rocketsim_cuda, "__version__")
    assert RocketSimBatchedEnv is not None
    assert hasattr(rlgym, "__file__") or hasattr(rlgym, "__path__")
    assert hasattr(rlgym.api, "__file__") or hasattr(rlgym.api, "__path__")
    assert isinstance(rlgym_cuda.__version__, str) and rlgym_cuda.__version__


def test_cuda_availability() -> None:
    """Verify PyTorch CUDA runtime support and device availability on GPU hosts."""
    assert torch.version.cuda is not None, "Expected CUDA-enabled PyTorch build"
    cuda_available = torch.cuda.is_available()
    assert isinstance(cuda_available, bool)

    if cuda_available:
        assert torch.cuda.device_count() >= 1
        device_name = torch.cuda.get_device_name(0)
        assert isinstance(device_name, str) and len(device_name.strip()) > 0
    else:
        pytest.skip("No CUDA GPU detected on host")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for live env smoke test")
def test_rocketsim_batched_env_live_gpu_smoke() -> None:
    """Verify RocketSimBatchedEnv reset, step, reset_masked, and close return CUDA tensors."""
    from rocketsim_cuda import RocketSimBatchedEnv

    num_envs = 64
    cars_per_env = 2
    total_cars = num_envs * cars_per_env

    env = RocketSimBatchedEnv(
        num_envs=num_envs,
        cars_per_env=cars_per_env,
        tick_skip=8,
        use_torch=True,
    )
    try:
        reset_obs, reset_info = env.reset(return_info=True)
        assert isinstance(reset_obs, torch.Tensor) and reset_obs.is_cuda
        assert reset_obs.shape == (num_envs, cars_per_env, 14)
        for key in EXPECTED_INFO_CUDA_KEYS:
            assert key in reset_info, f"Missing key {key!r} in reset info"
            tensor = reset_info[key]
            assert isinstance(tensor, torch.Tensor), f"reset info[{key!r}] is not a torch.Tensor"
            assert tensor.is_cuda, f"reset info[{key!r}] is not on CUDA"

        actions = torch.zeros((total_cars, 8), device="cuda:0", dtype=torch.float32)
        actions[:, 0] = 1.0  # throttle forward

        obs, rewards, terminated, truncated, info = env.step(actions)

        for name, tensor in (
            ("obs", obs),
            ("rewards", rewards),
            ("terminated", terminated),
            ("truncated", truncated),
        ):
            assert isinstance(tensor, torch.Tensor), f"{name} is not a torch.Tensor"
            assert tensor.is_cuda, f"{name} is not on CUDA"

        assert obs.shape == (num_envs, cars_per_env, 14)
        assert rewards.shape == (num_envs, cars_per_env)
        assert terminated.shape == (num_envs,)
        assert truncated.shape == (num_envs,)

        for key in EXPECTED_INFO_CUDA_KEYS:
            assert key in info, f"Missing key {key!r} in step info"
            tensor = info[key]
            assert isinstance(tensor, torch.Tensor), f"step info[{key!r}] is not a torch.Tensor"
            assert tensor.is_cuda, f"step info[{key!r}] is not on CUDA"

        assert info["ball"].shape == (num_envs, 13)
        assert info["pad_is_active"].shape == (num_envs, 34)
        assert info["pad_cooldown"].shape == (num_envs, 34)

        mask = torch.zeros(num_envs, dtype=torch.uint8, device="cuda:0")
        mask[:4] = 1
        masked_obs = env.reset_masked(mask)
        assert isinstance(masked_obs, torch.Tensor)
        assert masked_obs.is_cuda
        assert masked_obs.shape == (num_envs, cars_per_env, 14)
    finally:
        env.close()

    assert env.sim is None


def test_rlgym_oracle_integrity() -> None:
    """Verify official RLGym v2 oracle clone exists intact and separate from RLGym-CUDA."""
    oracle_resolved = RLGYM_ORACLE_DIR.resolve()
    cuda_pkg_resolved = RLGYM_CUDA_DIR.resolve()

    assert oracle_resolved != cuda_pkg_resolved
    assert cuda_pkg_resolved not in oracle_resolved.parents
    assert oracle_resolved not in cuda_pkg_resolved.parents

    assert (oracle_resolved / ".git").exists(), f"Missing .git in {oracle_resolved}"
    assert (oracle_resolved / "rlgym" / "api").is_dir(), f"Missing rlgym/api in {oracle_resolved}"
