<div align="center">

# RLGym-CUDA

**Zero-Copy GPU/CUDA Modular RLGym v2 Environment**

[![CUDA](https://img.shields.io/badge/CUDA-12.0%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B%20Zero--Copy-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-lightgrey.svg)]()

<br>

<img src="assets/banner.png" alt="RLGym-CUDA Banner" width="800"/>

<p align="center">
  An open-source, pure Python and PyTorch GPU-native wrapper over <a href="https://github.com/BLMChoosen/RocketSim-CUDA">RocketSim-CUDA</a> mirroring the modular composition of <a href="https://github.com/lucas-emery/rocket-league-gym">RLGym v2</a> (<code>ObsBuilder</code>, <code>RewardFunction</code>, <code>ActionParser</code>, <code>StateMutator</code>, <code>DoneCondition</code>, <code>SharedInfoProvider</code>, <code>TransitionEngine</code>, <code>Renderer</code>) while keeping the entire rollout loop in GPU VRAM (<code>cuda:0</code>) with <b>zero host-device transfers</b> (<code>cudaMemcpy = 0</code>).
</p>

</div>

> **Status (`v0.2.0` Phase 3):** Release-ready modular GPU environment featuring fused PyTorch hot-path ops, opt-in 3-segment CUDA Graph capture (`CUDAGraphEnvWrapper` up to **`5.08M` env steps/s** in `1v1` and **`2.53M` env steps/s** in `2v2` on RTX 5060), safe `torch.compile` fallback utilities (`maybe_compile`, `is_triton_available`), `RocketSimVisRenderer`, pure-GPU PPO with `--save-checkpoint` / `--resume` / `--render-env` (validated over `20.97M` steps on RTX 5060), GitHub Actions packaging CI, and CPU-safe packaging tests.

---

## Live Demo & 1v1 PPO Results

Trained end-to-end on a single **NVIDIA GeForce RTX 5060** with `rocketsim-cuda==0.1.10` and `rlgym-cuda==0.2.0` (`N=2048` parallel `1v1` arenas, `T=32`, `--no-touch-timeout 15`): **`10.49M` agent steps in `80s`**, **`31,005` ball touches**, **`2,386` goals**, avg **`811k` env SPS** (peak **`897k`**) / **`145k` train SPS** (peak **`157k`**), **`70.8 MB` VRAM**.

<p align="center">
  <img src="assets/demo_1v1.gif" alt="Trained 1v1 PPO bot rendered in RocketSimVis" width="640"/>
  <br/>
  <sub>Live 1v1 PPO policy replayed at 15 Hz through <code>RocketSimVisRenderer</code> (UDP <code>127.0.0.1:9273</code>).</sub>
</p>

<p align="center">
  <img src="assets/training_1v1_10m.svg" alt="1v1 PPO training metrics: throughput, ball touches, and goals" width="800"/>
</p>

---

## Architectural Design

Traditional RLGym v2 (`RLGym-Original`) steps physics through per-arena Python objects (`GameState`, `Car`, `PhysicsObject`) and NumPy arrays on CPU (`RocketSimEngine` in `rlgym/rocket_league/sim/rocketsim_engine.py`). Scaling to thousands of concurrent arenas saturates CPU cores and introduces PCIe host-device copy bottlenecks.

`RLGym-CUDA` eliminates those bottlenecks by design:

1. **Zero-copy GPU VRAM execution:** Physics, 4-wheel suspension, arena SDF collisions, boost pads, and game-event tracking execute in C++20/CUDA inside `rocketsim_cuda.SimContext`, exposed through `RocketSimBatchedEnv` as DLPack zero-copy `torch.Tensor` views on `cuda:0`.
2. **RLGym v2 modular composition:** Preserves RLGym v2's modular separation (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) using vectorized PyTorch GPU tensor operations and mask-based episode resets (`reset_masked`).
3. **Opt-in CUDA Graph capture (`CUDAGraphEnvWrapper`):** Captures the pure-PyTorch pre-step, post-step, and post-reset segments into three static-pointer `torch.cuda.CUDAGraph` instances interleaved with stream-0 `SimContext` physics calls, cutting 100-step CPU dispatch overhead by **88.4%** (`1v1`) and **83.2%** (`2v2`).
4. **No CUDA recompilation:** `RLGym-CUDA` is pure Python and PyTorch on top of the prebuilt `rocketsim-cuda` extension, so you can iterate on observations, rewards, mutators, and done conditions without C++ or NVCC builds.

---

## Workspace and Upstream References

| Component | Path / Source | Purpose |
| :--- | :--- | :--- |
| **RLGym-CUDA (this package)** | `.` | Open-source Python + PyTorch GPU-native RLGym v2 package (`v0.2.0`) |
| **RocketSim (CUDA Physics)** | `../RocketSim` | Upstream C++20/CUDA physics engine (`rocketsim-cuda` `0.1.9` source, local `0.1.8` `cp314` wheel in `RocketSim\dist\`) |
| **RLGym-Original (Oracle)** | `../RLGym-Original` | Unmodified git clone of official RLGym v2 (`https://github.com/lucas-emery/rocket-league-gym.git`) used as API oracle |

---

## Quick Start

All commands below assume PowerShell in the repository root with the dedicated `.venv` environment (see [Environment Setup & Dependencies](docs/ENVIRONMENT.md) for initial setup and [Usage Guide](docs/USAGE.md) for the full component catalog and release checklist).

### 1. Activate `.venv` and verify CUDA imports

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Verify package versions and GPU device availability:

```powershell
.\.venv\Scripts\python.exe -c "import importlib.metadata as md, torch, rocketsim_cuda, rlgym, rlgym_cuda; from rocketsim_cuda import RocketSimBatchedEnv; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0)); print('rocketsim_cuda:', rocketsim_cuda.__version__, 'rlgym:', md.version('rlgym'), 'rlgym-api:', md.version('rlgym-api'), 'rlgym_cuda:', rlgym_cuda.__version__)"
```

### 2. Run a minimal `RLGymCudaEnv` rollout (with optional CUDA Graphs)

Run 64 parallel `1v1` arenas with `DefaultObs`, the 90-action `LookupTableAction`, `CombinedReward`, `GoalCondition`, `TimeoutCondition`, and automatic masked GPU resets (`auto_reset=True`):

```python
import torch

from rlgym_cuda import (
    CUDAGraphEnvWrapper,
    CombinedReward,
    DefaultObs,
    GoalCondition,
    GoalReward,
    LookupTableAction,
    RLGymCudaEnv,
    TimeoutCondition,
    TouchReward,
    VelocityBallToGoalReward,
    VelocityPlayerToBallReward,
)

base_env = RLGymCudaEnv(
    num_envs=64,
    team_size=1,
    tick_skip=8,
    obs_builder=DefaultObs(zero_padding=None),
    action_parser=LookupTableAction(),
    reward_fn=CombinedReward(
        (GoalReward(), 10.0),
        (TouchReward(), 1.0),
        (VelocityBallToGoalReward(), 0.5),
        (VelocityPlayerToBallReward(), 0.1),
    ),
    termination_cond=GoalCondition(),
    truncation_cond=TimeoutCondition(timeout_seconds=300.0),
    auto_reset=True,
)

# Opt-in 3-segment CUDA Graph acceleration (clone tensors if storing multi-step history)
env = CUDAGraphEnvWrapper(base_env)

obs, info = env.reset()  # obs: [64, 2, 85] float32 on cuda:0
_, num_actions = env.action_space  # ("discrete", 90)

for _ in range(100):
    actions = torch.randint(
        0,
        num_actions,
        (env.num_envs, env.cars_per_env),
        device=env.device,
    )
    obs, reward, terminated, truncated, info = env.step(actions)

env.close()
```

### 3. Visualize an arena with `RocketSimVisRenderer`

Attach `RocketSimVisRenderer` to stream a single arena (`env_idx=0` by default) over UDP JSON to `RocketSimVis` (`127.0.0.1:9273`) while keeping all other `num_envs - 1` arenas untouched in GPU VRAM:

```python
import torch

from rlgym_cuda import LookupTableAction, RLGymCudaEnv, RocketSimVisRenderer

renderer = RocketSimVisRenderer(host="127.0.0.1", port=9273, env_idx=0)
env = RLGymCudaEnv(
    num_envs=64,
    team_size=1,
    action_parser=LookupTableAction(),
    renderer=renderer,
)

env.reset()
env.render()  # Sends initial kickoff UDP JSON packet for arena 0

for _ in range(100):
    actions = torch.randint(0, 90, (env.num_envs, env.cars_per_env), device=env.device)
    env.step(actions)
    env.render()

env.close()
```

### 4. Train, checkpoint, resume, and render pure-GPU PPO (`examples/train_ppo_gpu.py`)

Run a quick smoke check to verify the end-to-end GPU PPO pipeline:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --smoke
```

Train and save a checkpoint, then resume up to a higher cumulative `--total-steps` (optionally streaming arena `0` to `RocketSimVis`):

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 10485760 --save-checkpoint checkpoints/ppo_1v0.pt
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --resume checkpoints/ppo_1v0.pt --render-env 0
```

### 5. Run the test suite

Run the CPU-only packaging and metadata suite (no GPU or `torch` required):

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_packaging.py
```

Run the full CPU + CUDA GPU unit, integration, optimization, and PPO checkpointing suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

### 6. Benchmark and profile GPU rollout throughput

Run the rollout benchmark across 4,096 `1v1` or `2v2` arenas (`tick_skip=8`) in eager or `--cuda-graph` mode:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 500
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 500 --cuda-graph
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --steps 500 --cuda-graph
```

Inspect per-phase CPU and CUDA Event timing breakdowns with `torch.profiler`:

```powershell
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 100
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 100 --cuda-graph
```

---

## Documentation

- **[Usage Guide (`docs/USAGE.md`)](docs/USAGE.md)** — Quick start, full 39-symbol component catalog, opt-in CUDA Graph & `maybe_compile` guide, `RocketSimVisRenderer` & PPO checkpointing/resume, CPU vs. GPU test matrix, and PyPI release checklist.
- **[Benchmarks, Profiling & PPO Results (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** — Phase 3 before/after throughput (`5.08M` env/s `1v1`, `2.53M` env/s `2v2`), `torch.profiler` and CUDA Event breakdowns, Windows `cp314` `TritonMissing` & `SimContext` stream-0 findings, and the `20.97M`-step RTX 5060 PPO learning curve.
- **[Environment Setup & Dependencies (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Python 3.14 `.venv` setup, CUDA 12.8 PyTorch install, prebuilt `rocketsim-cuda` wheel installation without recompiling CUDA, `rlgym-api` vs `rlgym[rl]` constraints, and verification commands.
- **[Installed Project Skills (`docs/SKILLS.md`)](docs/SKILLS.md)** — Inventory of the 14 project-scoped skills in `.agents/skills/`.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Code-verified mapping between RLGym v2 interfaces (`RLGym-Original`) and `RocketSimBatchedEnv` zero-copy CUDA APIs (`RocketSim/python/rocketsim_cuda/gym_env.py`).

---

## License

MIT License — see [LICENSE](LICENSE).
