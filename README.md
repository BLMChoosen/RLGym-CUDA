# RLGym-CUDA

**Zero-copy GPU/CUDA modular RLGym v2 environment built on [`rocketsim-cuda`](../RocketSim) and PyTorch.**

`RLGym-CUDA` is an open-source, 100% Python + PyTorch GPU-native wrapper over [`RocketSimBatchedEnv`](../RocketSim/python/rocketsim_cuda/gym_env.py) that mirrors the modular composition of [RLGym v2](../RLGym-Original) (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `Renderer`, `SharedInfoProvider`, `TransitionEngine`) while keeping the entire rollout loop in GPU VRAM with **zero host-device transfers** (`cudaMemcpy = 0`) and without CPU-bound per-arena Python or NumPy objects.

> **Current Status (`v0.1.0` Base Workspace):** Package scaffold (`src/rlgym_cuda`), dedicated CUDA `.venv` (Python 3.14.7 + PyTorch `2.11.0+cu128` + `rocketsim-cuda 0.1.8` + `rlgym 2.0.1` / `rlgym-api 2.0.0`), local RLGym v2 oracle clone, project-scoped skills, smoke tests, and verified architecture/API documentation are in place. Full GPU-native modular runtime adapters are the next implementation phase.

---

## Architectural Thesis

Traditional RLGym v2 (`RLGym-Original`) steps physics through per-arena Python objects (`GameState`, `Car`, `PhysicsObject`) and NumPy arrays on CPU (`RocketSimEngine` in `rlgym/rocket_league/sim/rocketsim_engine.py`). Scaling to tens of thousands of concurrent environments saturates CPU cores and introduces PCIe Host↔Device copy bottlenecks.

`RLGym-CUDA` avoids that bottleneck by design:

1. **Zero-Copy GPU VRAM Execution:** Physics, 4-wheel suspension, arena SDF collisions, boost pads, and game-event tracking execute in C++20/CUDA inside `rocketsim_cuda.SimContext`, exposed via `RocketSimBatchedEnv` (`RocketSimEnv`) as DLPack zero-copy `torch.Tensor` views on `cuda:0`.
2. **RLGym v2 Modular Composition:** Preserves RLGym v2's clean separation of concerns (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) using batched PyTorch GPU tensor operations instead of per-agent Python/NumPy loops.
3. **No CUDA Recompilation Required:** `RLGym-CUDA` is pure Python + PyTorch on top of the prebuilt `rocketsim-cuda` extension, avoiding C++/NVCC builds during environment/reward/obs iteration.

---

## Workspace & Upstream References

| Component | Path / Source | Purpose |
| :--- | :--- | :--- |
| **RLGym-CUDA (this package)** | `.` | Open-source Python + PyTorch GPU-native RLGym v2 package |
| **RocketSim (CUDA Physics)** | `../RocketSim` | Upstream C++20/CUDA physics engine (`rocketsim-cuda` `0.1.9` source, local `0.1.8` `cp314` wheel in `RocketSim\dist\`) |
| **RLGym-Original (Oracle)** | `../RLGym-Original` | Clean, unmodified git clone of official RLGym v2 (`https://github.com/lucas-emery/rocket-league-gym.git`) used as API oracle |

---

## Quick Start

### 1. Activate the Dedicated Virtual Environment

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Verify Imports, CUDA, and `RocketSimBatchedEnv`

```powershell
.\.venv\Scripts\python.exe -c "import importlib.metadata as md, torch, rocketsim_cuda, rlgym, rlgym_cuda; from rocketsim_cuda import RocketSimBatchedEnv; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0)); print('rocketsim_cuda:', rocketsim_cuda.__version__, 'rlgym:', md.version('rlgym'), 'rlgym-api:', md.version('rlgym-api'), 'rlgym_cuda:', rlgym_cuda.__version__)"
```

### 3. Run the Live GPU Smoke Test Suite

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_env_smoke.py
```

The smoke suite (`tests/test_env_smoke.py`) verifies:
- Clean imports of `torch`, `rocketsim_cuda`, `RocketSimBatchedEnv`, `rlgym`, `rlgym.api`, and `rlgym_cuda`.
- CUDA runtime availability and GPU device detection.
- Live GPU execution of `RocketSimBatchedEnv(num_envs=64, cars_per_env=2, tick_skip=8, use_torch=True)` across `reset(return_info=True)`, `step(actions)`, `reset_masked(mask)`, and `close()`, asserting zero-copy CUDA tensors on `cuda:0`.
- Integrity and isolation of the `RLGym-Original` oracle clone.

### Minimal `RocketSimBatchedEnv` Zero-Copy Usage

```python
import torch
from rocketsim_cuda import RocketSimBatchedEnv

env = RocketSimBatchedEnv(num_envs=64, cars_per_env=2, tick_skip=8, use_torch=True)
obs, info = env.reset(return_info=True)  # obs: [64, 2, 14] float32 on cuda:0

# [total_cars, 8] -> [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
actions = torch.zeros((env.total_cars, 8), device="cuda:0", dtype=torch.float32)
actions[:, 0] = 1.0

obs, rewards, terminated, truncated, info = env.step(actions)
if terminated.any():
    env.reset_masked(terminated)

env.close()
```

---

## Documentation

- **[Environment Setup & Dependencies (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Python 3.14 `.venv` creation, CUDA 12.8 PyTorch install, prebuilt `rocketsim-cuda` wheel installation without recompiling CUDA, `rlgym-api` vs `rlgym[rl]` constraints, and verification commands.
- **[Installed Project Skills (`docs/SKILLS.md`)](docs/SKILLS.md)** — Complete inventory of all 14 project-scoped skills in `.agents/skills/` across Python, PyTorch/GPU, Reinforcement Learning, Software Architecture, and Documentation.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Exact, code-verified mapping between RLGym v2 interfaces (`RLGym-Original`) and `RocketSimBatchedEnv` zero-copy CUDA APIs (`RocketSim/python/rocketsim_cuda/gym_env.py`), plus the GPU-native adapter design.

---

## License

MIT License — see [LICENSE](LICENSE).
