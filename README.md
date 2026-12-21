# RLGym-CUDA

**Zero-copy GPU/CUDA modular RLGym v2 environment built on [`rocketsim-cuda`](../RocketSim) and PyTorch.**

`RLGym-CUDA` is an open-source, pure Python and PyTorch GPU-native wrapper over [`RocketSimBatchedEnv`](../RocketSim/python/rocketsim_cuda/gym_env.py). It mirrors the modular composition of [RLGym v2](../RLGym-Original) (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) while keeping the entire rollout loop in GPU VRAM (`cuda:0`) with **zero host-device transfers** (`cudaMemcpy = 0`) and no per-arena Python or NumPy loops.

> **Status (`v0.1.0` Phase 2):** `RLGymCudaEnv`, `BatchedState`, `BatchedTransitionEngine`, `DefaultObs`, action parsers (`ContinuousAction`, `LookupTableAction`, `RepeatAction`), reward functions (`CombinedReward`, `TouchReward`, `GoalReward`, `EventReward`, `VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `AlignBallGoalReward`, `SaveBoostReward`, `DemoReward`, `FaceBallReward`, `ClipReward`), state mutators (`KickoffMutator`, `RandomStateMutator`), done conditions (`GoalCondition`, `TimeoutCondition`, `NoTouchTimeoutCondition`, `AnyCondition`, `AllCondition`), `RocketSimVisRenderer`, pure-GPU PPO (`examples/train_ppo_gpu.py`), and `torch.profiler` + rollout benchmarks (`1.58M` env steps/s `1v1`, `5.97M` agent steps/s `2v2` on RTX 5060) are implemented and verified (`119 passed`).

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

### 4. Train pure-GPU PPO (`examples/train_ppo_gpu.py`)

Run a quick smoke check to verify the end-to-end GPU PPO pipeline (environment stepping, rollout buffering, GAE, and mini-batch updates on `cuda:0` with zero host copies inside the rollout loop):

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --smoke
```

Launch training across `1v0`, `1v1`, or `2v2` arenas by passing `--mode`:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v0 --num-envs 2048 --total-steps 262144
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v1 --num-envs 1024 --total-steps 524288
```

### 5. Run the test suite

Run the full GPU unit and integration test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

To run only the base environment and `RocketSimBatchedEnv` smoke checks (`tests/test_env_smoke.py`):

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_env_smoke.py
```

The test suite verifies:
- Top-level public exports across `rlgym_cuda`, `torch`, `rocketsim_cuda`, and `rlgym.api`.
- `ContinuousAction`, `LookupTableAction` parity against `RLGym-Original`'s 90-action table, and `RepeatAction` masked repeat holding.
- `DefaultObs` feature layouts, `zero_padding` modes, and Blue/Orange mirror symmetry (`1v1` and `2v2`).
- `CombinedReward` and individual GPU rewards (`TouchReward`, `GoalReward`, `EventReward`, `VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `AlignBallGoalReward`, `SaveBoostReward`, `DemoReward`, `FaceBallReward`, `ClipReward`).
- `KickoffMutator`, `RandomStateMutator`, and `DoneCondition` masked resets (`GoalCondition`, `TimeoutCondition`, `NoTouchTimeoutCondition`, `AnyCondition`, `AllCondition`).
- `RocketSimVisRenderer` UDP JSON schema, boost-pad ordering, and `RLGymCudaEnv` `auto_reset=True` terminal `info` isolation + zero-copy `data_ptr()` stability.
- End-to-end pure-GPU PPO smoke execution across `1v0`, `1v1`, and `2v2`.

### 6. Benchmark and profile GPU rollout throughput

Run the rollout benchmark across 4,096 1v1 arenas (`tick_skip=8`, including physics, action parsing, observations, combined rewards, done checks, and masked auto-reset):

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py
```

Pass CLI flags to adjust arena count, team size, tick skip, warmup, or step count:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 500
```

To inspect per-phase CPU and CUDA Event timing breakdowns with `torch.profiler`, run:

```powershell
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 100
```

---

## Documentation

- **[Benchmarks, Profiling & PPO Results (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** — Before/after rollout throughput (`1v1` and `2v2`), `torch.profiler` and CUDA Event breakdowns, pure-GPU PPO runs on RTX 5060, `RocketSimVisRenderer` UDP JSON schema, and Phase 3 recommendations.
- **[Environment Setup & Dependencies (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Python 3.14 `.venv` setup, CUDA 12.8 PyTorch install, prebuilt `rocketsim-cuda` wheel installation without recompiling CUDA, `rlgym-api` vs `rlgym[rl]` constraints, and verification commands.
- **[Installed Project Skills (`docs/SKILLS.md`)](docs/SKILLS.md)** — Inventory of the 14 project-scoped skills in `.agents/skills/` covering Python, PyTorch/GPU, Reinforcement Learning, Software Architecture, and Documentation.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Code-verified mapping between RLGym v2 interfaces (`RLGym-Original`) and `RocketSimBatchedEnv` zero-copy CUDA APIs (`RocketSim/python/rocketsim_cuda/gym_env.py`).

---

## License

MIT License — see [LICENSE](LICENSE).
