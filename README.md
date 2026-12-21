# RLGym-CUDA

**Zero-copy GPU/CUDA modular RLGym v2 environment built on [`rocketsim-cuda`](../RocketSim) and PyTorch.**

`RLGym-CUDA` is an open-source, pure Python and PyTorch GPU-native wrapper over [`RocketSimBatchedEnv`](../RocketSim/python/rocketsim_cuda/gym_env.py). It mirrors the modular composition of [RLGym v2](../RLGym-Original) (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) while keeping the entire rollout loop in GPU VRAM (`cuda:0`) with **zero host-device transfers** (`cudaMemcpy = 0`) and no per-arena Python or NumPy loops.

> **Status (`v0.1.0` MVP):** `RLGymCudaEnv`, `BatchedState`, `BatchedTransitionEngine`, `DefaultObs`, `ContinuousAction`, `LookupTableAction`, `CombinedReward`, core reward functions (`TouchReward`, `GoalReward`, `EventReward`, `VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `AlignBallGoalReward`), state mutators (`KickoffMutator`, `RandomStateMutator`), done conditions (`GoalCondition`, `TimeoutCondition`, `NoTouchTimeoutCondition`, `AnyCondition`), GPU tests, and the end-to-end rollout benchmark are implemented and verified on CUDA.

---

## Architectural design

Traditional RLGym v2 (`RLGym-Original`) steps physics through per-arena Python objects (`GameState`, `Car`, `PhysicsObject`) and NumPy arrays on CPU (`RocketSimEngine` in `rlgym/rocket_league/sim/rocketsim_engine.py`). Scaling to thousands of concurrent arenas saturates CPU cores and introduces PCIe host-device copy bottlenecks.

`RLGym-CUDA` eliminates those bottlenecks by design:

1. **Zero-copy GPU VRAM execution:** Physics, 4-wheel suspension, arena SDF collisions, boost pads, and game-event tracking execute in C++20/CUDA inside `rocketsim_cuda.SimContext`, exposed through `RocketSimBatchedEnv` as DLPack zero-copy `torch.Tensor` views on `cuda:0`.
2. **RLGym v2 modular composition:** Preserves RLGym v2's modular separation (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) using vectorized PyTorch GPU tensor operations and mask-based episode resets (`reset_masked`).
3. **No CUDA recompilation:** `RLGym-CUDA` is pure Python and PyTorch on top of the prebuilt `rocketsim-cuda` extension, so you can iterate on observations, rewards, mutators, and done conditions without C++ or NVCC builds.

---

## Workspace and upstream references

| Component | Path / Source | Purpose |
| :--- | :--- | :--- |
| **RLGym-CUDA (this package)** | `.` | Open-source Python + PyTorch GPU-native RLGym v2 package |
| **RocketSim (CUDA Physics)** | `../RocketSim` | Upstream C++20/CUDA physics engine (`rocketsim-cuda` `0.1.9` source, local `0.1.8` `cp314` wheel in `RocketSim\dist\`) |
| **RLGym-Original (Oracle)** | `../RLGym-Original` | Unmodified git clone of official RLGym v2 (`https://github.com/lucas-emery/rocket-league-gym.git`) used as API oracle |

---

## Quick start

All commands below assume PowerShell in the repository root with the dedicated `.venv` environment (see [Environment Setup & Dependencies](docs/ENVIRONMENT.md) for initial setup).

### 1. Activate `.venv` and verify CUDA imports

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Verify package versions and GPU device availability:

```powershell
.\.venv\Scripts\python.exe -c "import importlib.metadata as md, torch, rocketsim_cuda, rlgym, rlgym_cuda; from rocketsim_cuda import RocketSimBatchedEnv; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0)); print('rocketsim_cuda:', rocketsim_cuda.__version__, 'rlgym:', md.version('rlgym'), 'rlgym-api:', md.version('rlgym-api'), 'rlgym_cuda:', rlgym_cuda.__version__)"
```

### 2. Run a minimal `RLGymCudaEnv` rollout

Save or run the following snippet to step 64 parallel 1v1 arenas with `DefaultObs`, the 90-action `LookupTableAction`, `CombinedReward`, `GoalCondition`, `TimeoutCondition`, and automatic masked GPU resets (`auto_reset=True`):

```python
import torch

from rlgym_cuda import (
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

env = RLGymCudaEnv(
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

### 3. Run the test suite

Run the full GPU unit and integration test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

To run only the base environment and `RocketSimBatchedEnv` smoke checks (`tests/test_env_smoke.py`):

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_env_smoke.py
```

The test suite verifies:
- Public exports and imports across `rlgym_cuda`, `torch`, `rocketsim_cuda`, and `rlgym.api`.
- `ContinuousAction` clamping/binarization and `LookupTableAction` parity against `RLGym-Original`'s 90-action table.
- `DefaultObs` feature layouts, `zero_padding` modes, and Blue/Orange mirror symmetry.
- `CombinedReward` and individual GPU rewards, `KickoffMutator`, `RandomStateMutator`, and `DoneCondition` masked resets.
- `RLGymCudaEnv` `auto_reset=True` terminal `info` isolation, zero-copy `data_ptr()` stability, and `RLGym-Original` oracle integrity.

### 4. Benchmark end-to-end GPU rollout throughput

Run the rollout benchmark across 4,096 1v1 arenas (`tick_skip=8`, including physics, action parsing, observations, combined rewards, done checks, and masked auto-reset):

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py
```

Pass CLI flags to adjust arena count, team size, tick skip, warmup, or step count:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 500
```

---

## Documentation

- **[Environment Setup & Dependencies (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Python 3.14 `.venv` setup, CUDA 12.8 PyTorch install, prebuilt `rocketsim-cuda` wheel installation without recompiling CUDA, `rlgym-api` vs `rlgym[rl]` constraints, and verification commands.
- **[Installed Project Skills (`docs/SKILLS.md`)](docs/SKILLS.md)** — Inventory of the 14 project-scoped skills in `.agents/skills/` covering Python, PyTorch/GPU, Reinforcement Learning, Software Architecture, and Documentation.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Code-verified mapping between RLGym v2 interfaces (`RLGym-Original`) and `RocketSimBatchedEnv` zero-copy CUDA APIs (`RocketSim/python/rocketsim_cuda/gym_env.py`).

---

## License

MIT License — see [LICENSE](LICENSE).
