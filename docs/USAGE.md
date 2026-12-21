# RLGym-CUDA Usage Guide (`v0.2.0`)

This guide explains how to install `rlgym-cuda`, compose GPU-native RLGym v2 environments, enable opt-in CUDA Graph acceleration and `torch.compile`, stream an arena to `RocketSimVis`, train and resume pure-GPU PPO policies, run the CPU and GPU test suites, and verify distributions before a PyPI release.

---

## 1. Prerequisites and Installation

`rlgym-cuda` keeps core package metadata pure Python (`rlgym-api>=2.0.0`) and places GPU runtime packages under the `[cuda]` extra (`torch>=2.0`, `rocketsim-cuda>=0.1.8`).

- **GPU runtime (Windows / Linux with NVIDIA CUDA):** Follow [Environment Setup & Dependencies](ENVIRONMENT.md) to configure the project `.venv` with CUDA PyTorch and the prebuilt `rocketsim-cuda` wheel without invoking `nvcc`, `cmake`, or `ninja`.
- **Editable install inside `.venv` (preserving existing `torch` and `rocketsim-cuda`):**

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
```

> **Note:** Do not install `rlgym[rl]` or `rlgym-rocket-league` in `.venv`. Those packages pin `numpy<2` and pull CPU-bound simulation dependencies.

---

## 2. Quick Start (`RLGymCudaEnv`)

Use `RLGymCudaEnv` to run thousands of parallel Rocket League arenas in GPU VRAM (`cuda:0`) with zero host-device transfers in `reset()` and `step()`:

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

### `auto_reset` and Terminal `info` Isolation

When `auto_reset=True` (default):

1. `RLGymCudaEnv.step()` evaluates `reward`, `terminated`, `truncated`, and snapshots pre-reset terminal fields (`is_goal`, `scoring_team`, `is_out_of_bounds`, `tick_count`, `ball`, `pad_is_active`, `pad_cooldown`, `delta_*`, `done_mask`) into pre-allocated GPU buffers returned in `info`.
2. `reset_masked(done_mask)` resets only finished arenas on GPU.
3. `obs_builder.build_obs(...)` builds `obs` from the fresh post-reset state so `obs[done_mask]` is ready for the next episode immediately.

When `auto_reset=False`, `step()` leaves terminal arenas untouched until you call `env.reset()` or `env.reset_masked(mask)`.

---

## 3. Component Catalog

All 39 public symbols exported by `rlgym_cuda.__all__` are grouped below by role.

### Core Environment, Engine, State, and Contracts (`rlgym_cuda.api` / `rlgym_cuda.env`)

| Symbol | Role |
| :--- | :--- |
| `RLGymCudaEnv` | Main zero-copy GPU orchestrator mirroring `rlgym.api.RLGym` |
| `BatchedTransitionEngine` | Wraps `RocketSimBatchedEnv` (`step`, `reset`, `reset_masked`, `set_*_state`) |
| `BatchedState` | Zero-copy DLPack GPU state container plus packed `step_*`, `delta_*`, and `total_*` event counters |
| `ObsBuilder` | Abstract base class for batched GPU observation builders |
| `ActionParser` | Abstract base class for GPU action parsers (`[N * C, 8]` `float32`) |
| `RewardFunction` | Abstract base class for GPU reward functions (`[N, C]` `float32`) |
| `StateMutator` | Abstract base class for GPU state mutators (`requires_custom_reset` flag) |
| `DoneCondition` | Abstract base class for termination/truncation conditions (`[N]` `bool`) |
| `SharedInfoProvider` | Abstract base class for shared cross-component metadata across steps/resets |
| `TransitionEngine` | Abstract base class for batched transition engines |
| `Renderer` | Abstract base class for environment renderers |

### Observation Builders (`rlgym_cuda.obs_builders`)

| Symbol | Output Shape & Behavior |
| :--- | :--- |
| `DefaultObs(zero_padding=3, cars_per_env=None, ..., device="cuda:0")` | Ego-centric `float32[N, C, obs_dim]` with Orange-team `[-1, -1, 1]` inversion and team-ordered 34 boost pads. Set `zero_padding=None` for exact `43 + 21 * cars_per_env` (`64` in `1v0`, `85` in `1v1`, `127` in `2v2`), or `zero_padding=3` for `169`. |

### Action Parsers (`rlgym_cuda.action_parsers`)

| Symbol | Action Space & Behavior |
| :--- | :--- |
| `ContinuousAction(binary_threshold=0.0, device="cuda:0")` | `("continuous", 8)` clamped to `[-1, 1]` for throttle/steer/pitch/yaw/roll and binarized via `> binary_threshold` for jump/boost/handbrake. |
| `LookupTableAction(device="cuda:0")` | `("discrete", 90)` matching RLGym's canonical 90-action discrete lookup table on GPU. |
| `RepeatAction(parser, repeats=8)` | Holds each parsed action for `repeats` steps using a GPU countdown reset cleanly by `env_mask`. |

### Reward Functions (`rlgym_cuda.reward_functions`)

| Symbol | Reward Signal (`[N, C]` `float32` on `cuda:0`) |
| :--- | :--- |
| `CombinedReward(*rewards_and_weights)` | Accepts `(RewardFunction, weight)` 2-tuples or bare `RewardFunction` instances (`weight=1.0`; rejects non-2-tuples with `ValueError`), skips `weight == 0.0` terms, and accumulates in-place. |
| `GoalReward()` | `+1.0` for scoring team and `-1.0` for conceding team when `state.is_goal != 0`. |
| `TouchReward()` | `+1.0` when `state.delta_touches > 0`. |
| `EventReward(touch=0.0, shot=0.0, save=0.0, goal=0.0, assist=0.0)` | Exact weighted sum over `state.delta_*` multi-tick counters. |
| `VelocityBallToGoalReward(own_goal=False, max_speed=BALL_MAX_SPEED)` | Ball velocity projected onto unit vector toward target goal center normalized by `max_speed`. |
| `VelocityPlayerToBallReward(max_speed=CAR_MAX_SPEED)` | Car velocity projected onto unit vector toward ball normalized by `max_speed`. |
| `AlignBallGoalReward(defense=1.0, offense=1.0)` | Weighted average of defense (`own-goal-to-car` · `car-to-ball`) and offense (`car-to-ball` · `ball-to-target-goal`) cosine alignments. |
| `SaveBoostReward(exponent=0.5)` | `(boost / 100.0) ** exponent` shaping reward (`exponent > 0`). |
| `DemoReward(demo_reward=1.0, demoed_penalty=1.0)` | Detects `0 -> 1` transitions in `state.is_demoed` (requires `reset()` before `get_rewards()`), adding `demo_reward` per opposing-team demolition and subtracting `demoed_penalty` for newly demoed victims. |
| `FaceBallReward()` | Dot product between car forward vector and unit direction to ball. |
| `ClipReward(reward_fn, min_reward=-1.0, max_reward=1.0)` | Clamps any child `RewardFunction` output to `[min_reward, max_reward]` (`min_reward` and `max_reward` must be numbers with `min_reward <= max_reward`; `None` raises `ValueError`). |

### State Mutators (`rlgym_cuda.state_mutators`)

| Symbol | Behavior |
| :--- | :--- |
| `KickoffMutator(randomize_positions=False)` | Standard Soccar kickoffs. Keeps `requires_custom_reset=False` when unrandomized for zero-overhead `SimContext.reset_masked`; randomly permutes the 5 kickoff slots per arena on GPU when `randomize_positions=True`. |
| `RandomStateMutator(..., device=None)` | Samples bounded ball/car positions, velocities, angular velocities, orientations, and boost on GPU (`requires_custom_reset=True`). |

### Done Conditions (`rlgym_cuda.done_conditions`)

| Symbol | Behavior |
| :--- | :--- |
| `GoalCondition()` | Terminates arenas where `state.is_goal != 0`. |
| `TimeoutCondition(timeout_seconds=300.0)` | Truncates arenas after `timeout_seconds` of simulation time (`120` ticks/s). |
| `NoTouchTimeoutCondition(timeout_seconds)` | Truncates arenas after `timeout_seconds` without a ball touch. |
| `AnyCondition(*conditions)` | Logical OR across child conditions (resets all children on `env_mask`). |
| `AllCondition(*conditions)` | Logical AND across child conditions (resets all children on `env_mask`). |

### Renderers, Acceleration Utilities, and Constants

| Symbol | Module / Role |
| :--- | :--- |
| `RocketSimVisRenderer(host="127.0.0.1", port=9273, env_idx=0, gamemode="soccar", send_boost_pads=True, send_rotation=True)` | `rlgym_cuda.renderers` — streams 1 arena over UDP JSON. |
| `CUDAGraphEnvWrapper(env, warmup_steps=3)` | `rlgym_cuda.cuda_graph` — opt-in 3-segment PyTorch CUDA Graph wrapper. |
| `is_triton_available()` | `rlgym_cuda.compile_utils` — checks whether `triton` is importable. |
| `maybe_compile(target, enabled=False, backend="inductor", mode="default")` | `rlgym_cuda.compile_utils` — opt-in `torch.compile` with safe `TritonMissing` fallback. |
| `common_values` | `rlgym_cuda.common_values` — Rocket League field dimensions, speeds, pad orders, and action indices (pure Python, zero GPU deps). |
| `__version__` | Package version string (`"0.2.0"`). |

---

## 4. Opt-In CUDA Graph Acceleration and `torch.compile`

### 3-Segment CUDA Graph Capture (`CUDAGraphEnvWrapper`)

Because `rocketsim_cuda.SimContext` launches C++/CUDA physics kernels on the legacy default CUDA stream (`stream 0`), PyTorch cannot capture `SimContext` calls inside a non-default capture stream. `CUDAGraphEnvWrapper` instead captures the three pure-PyTorch tensor segments surrounding `SimContext` into static-pointer `torch.cuda.CUDAGraph` graphs and replays them in strict stream-0 order:

1. `_graph_pre`: action parsing + `state.snapshot_totals()`
2. *(Eager stream 0)*: `tick_skip` calls to `sim.step_actions(_engine_actions)`
3. `_graph_post_step`: `state.update_deltas()` + done conditions + reward evaluation + terminal `info` snapshot + `uint8` reset mask
4. *(Eager stream 0)*: unconditional `sim.reset_masked(_mask_u8)` (safe no-op when all entries are `0`, avoiding host sync)
5. `_graph_post_reset`: `state.reset_deltas(...)` + stateful component resets + `obs_builder.build_obs_into(...)`

```python
import torch

from rlgym_cuda import CUDAGraphEnvWrapper, DefaultObs, LookupTableAction, RLGymCudaEnv

base_env = RLGymCudaEnv(
    num_envs=4096,
    team_size=1,
    tick_skip=8,
    obs_builder=DefaultObs(zero_padding=None),
    action_parser=LookupTableAction(),
    auto_reset=True,
)
env = CUDAGraphEnvWrapper(base_env, warmup_steps=3)

obs, info = env.reset()
actions = torch.zeros((env.num_envs, env.cars_per_env), dtype=torch.int64, device=env.device)

for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(actions)
    # Clone tensors before calling env.step() again if storing across steps!
    saved_obs = obs.clone()

env.close()
```

#### Preconditions and Static Replay-Buffer Aliasing Caveat

- **Required preconditions:** `env.auto_reset` must be `True`, `env.state_mutator.requires_custom_reset` must be `False` (such as `KickoffMutator(randomize_positions=False)`), `env.shared_info_provider` must be `None`, `observation_space` must be `("real", obs_dim > 0)`, and the active CUDA stream must be default stream `0`.
- **Static replay-buffer aliasing:** `obs`, `reward`, `terminated`, `truncated`, and the terminal snapshot tensors in `info` returned by `CUDAGraphEnvWrapper.step()` / `reset()` are **static GPU replay buffers** whose `data_ptr()` remains constant and whose contents are overwritten on the next `step()` / `reset()`. Always call `.clone()` (or copy into a rollout buffer such as `obs_buf[step] = obs`) before advancing the environment.

### Opt-In `torch.compile` (`maybe_compile` and `is_triton_available`)

Use `maybe_compile(target, enabled=True, backend="inductor", mode="default")` to compile modules or callables without breaking environments that lack Triton:

```python
from rlgym_cuda import is_triton_available, maybe_compile

print("Triton available:", is_triton_available())
compiled_fn = maybe_compile(fn, enabled=True, backend="inductor")
```

- **Windows + Python 3.14 (`cp314`) behavior:** `triton` is not available for `cp314` on Windows, so `torch.compile(..., backend="inductor")` raises `TritonMissing`. When `backend="inductor"` and `is_triton_available()` is `False`, `maybe_compile` emits a `RuntimeWarning` documenting `TritonMissing` and returns `target` uncompiled for eager execution.
- **`cudagraphs` backend:** `maybe_compile(fn, enabled=True, backend="cudagraphs")` works without Triton on static-shape workloads (invoke `torch.compiler.cudagraph_mark_step_begin()` before each step when using `backend="cudagraphs"`).

Both `examples/bench_rollout_gpu.py` and `examples/profile_rollout_gpu.py` expose `--cuda-graph`, `--compile`, and `--compile-backend`:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --cuda-graph
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --cuda-graph
```

---

## 5. Visualizing with `RocketSimVisRenderer`

`RocketSimVisRenderer` copies only a single arena (`env_idx`) from GPU VRAM to CPU and sends a UTF-8 JSON UDP packet to `RocketSimVis` (default `127.0.0.1:9273`), leaving all remaining `num_envs - 1` arenas on `cuda:0`.

### Standalone Usage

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
env.render()

for _ in range(200):
    actions = torch.randint(0, 90, (env.num_envs, env.cars_per_env), device=env.device)
    env.step(actions)
    env.render()

env.close()
```

### Live Rendering During PPO Training

Pass `--render-env <idx>` (plus optional `--render-host` and `--render-port`) to `examples/train_ppo_gpu.py`. When `--render-env` is omitted (`None`), `RocketSimVisRenderer` is never instantiated and adds zero overhead to the rollout loop:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v1 --num-envs 256 --total-steps 262144 --render-env 0 --render-host 127.0.0.1 --render-port 9273
```

---

## 6. Pure-GPU PPO Training, Checkpointing, and Resuming

`examples/train_ppo_gpu.py` executes policy sampling, rollout storage, GAE, and mini-batch PPO updates entirely on `cuda:0`.

### Smoke Check and Basic Training

Run the quick smoke check:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --smoke
```

Train a `1v0` agent with custom shaping and save a `weights_only=True`-compatible checkpoint:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py `
  --mode 1v0 `
  --num-envs 1024 `
  --rollout-steps 128 `
  --total-steps 10485760 `
  --minibatch-size 16384 `
  --update-epochs 3 `
  --lr 5e-4 `
  --ent-coef 0.003 `
  --timeout-seconds 8.53 `
  --goal-weight 10.0 `
  --touch-weight 1.0 `
  --ball-goal-weight 2.0 `
  --player-ball-weight 0.2 `
  --save-checkpoint checkpoints/ppo_1v0_10m.pt
```

### Resuming from a Checkpoint (`--resume`)

`--total-steps` is a **cumulative target** across the resumed training run. When resuming from a checkpoint saved at `10,485,760` steps, set `--total-steps` to a larger target (for example, `20,971,520`):

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py `
  --mode 1v0 `
  --num-envs 1024 `
  --rollout-steps 128 `
  --total-steps 20971520 `
  --minibatch-size 16384 `
  --update-epochs 3 `
  --lr 5e-4 `
  --ent-coef 0.003 `
  --timeout-seconds 8.53 `
  --goal-weight 10.0 `
  --touch-weight 1.0 `
  --ball-goal-weight 2.0 `
  --player-ball-weight 0.2 `
  --resume checkpoints/ppo_1v0_10m.pt `
  --save-checkpoint checkpoints/ppo_1v0_20m.pt
```

`--resume` validates that the file exists, loads safely with `weights_only=True`, verifies `mode`, `hidden_dim`, `obs_dim`, and `num_actions` match, and raises `ValueError` if `--total-steps` does not exceed the checkpoint's `global_steps` by at least one rollout batch (`num_envs * cars_per_env * rollout_steps`).

### Key `examples/train_ppo_gpu.py` Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `1v1` | Match mode (`1v0`, `1v1`, or `2v2`) |
| `--smoke` | `False` | Short verification run (`num_envs=64`, `rollout_steps=16`, `total_steps=4096`) |
| `--num-envs` | `2048` (`64` smoke) | Parallel GPU arenas |
| `--rollout-steps` | `32` (`16` smoke) | Horizon `T` per PPO update |
| `--total-steps` | `2000000` (`4096` smoke) | Cumulative agent-step target |
| `--hidden-dim` | `256` | MLP width for `ActorCritic` |
| `--timeout-seconds` | `300.0` | Episode timeout truncation in seconds |
| `--no-touch-timeout` | `0.0` | Optional `NoTouchTimeoutCondition` truncation when `> 0` |
| `--state-mutator` | `kickoff` | Reset mutator (`kickoff` or `random`) |
| `--goal-weight`, `--touch-weight`, `--ball-goal-weight`, `--player-ball-weight` | `10.0`, `1.0`, `0.5`, `0.1` | `CombinedReward` scalar weights |
| `--save-checkpoint` | `None` | Output `.pt` checkpoint path |
| `--resume` | `None` | Checkpoint path to resume from |
| `--render-env`, `--render-host`, `--render-port` | `None`, `127.0.0.1`, `9273` | Optional `RocketSimVisRenderer` target arena and UDP endpoint |
| `--compile`, `--compile-backend` | `False`, `inductor` | Opt-in `maybe_compile` for `obs_builder`, `reward_fn`, and `ActorCritic` |

---

## 7. Test Matrix (CPU vs. GPU)

| Test File | Hardware / Sibling Requirements | Coverage |
| :--- | :--- | :--- |
| `tests/test_packaging.py` | **CPU-only** (no `torch` or `rocketsim-cuda`) | PEP 621 metadata, `0.2.0` version parity, `__all__` AST/runtime exports, `common_values`, CI YAML structure, release docs |
| `tests/test_env_smoke.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` + `../RLGym-Original` | Base imports, `RLGym-Original` parity, `RocketSimBatchedEnv` smoke checks |
| `tests/test_env_integration.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Top-level exports, `RLGymCudaEnv` lifecycle, `auto_reset=True` terminal `info` isolation, DLPack `data_ptr()` stability |
| `tests/test_obs_builder.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | `DefaultObs` layout, `zero_padding`, Blue/Orange mirror symmetry |
| `tests/test_rewards_and_dones.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Reward functions and done conditions |
| `tests/test_action_parsers.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | `ContinuousAction`, `LookupTableAction`, `RepeatAction` |
| `tests/test_phase2_catalog.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Phase 2 rewards, mutators, and compound done conditions |
| `tests/test_rocketsimvis_renderer.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | `RocketSimVisRenderer` UDP JSON schema and pad ordering |
| `tests/test_train_ppo_smoke.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | End-to-end pure-GPU PPO smoke across `1v0`, `1v1`, and `2v2` |
| `tests/test_phase3_optimizations.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Fused kernel parity, masked reset safety, `compile_utils`, `CUDAGraphEnvWrapper` |
| `tests/test_train_ppo_checkpoint.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | `--save-checkpoint`, `--resume`, `--render-env`, `--compile`, error guards |
| `tests/test_phase3_acceptance.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Phase 3 black-box export parity, CUDA Graph buffer aliasing, benchmark/profiler CLI flags |
| `tests/test_phase3_regressions.py` | **NVIDIA CUDA GPU** + `rocketsim-cuda` | Phase 3 regression tests for CUDA Graph shape validation, masked resets, and compiled wrappers |

Run the CPU-only packaging tests:

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_packaging.py
```

Run the full CPU + GPU test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 8. PyPI Release Checklist

Follow this checklist when preparing a tagged release (do not run publish commands during local development):

1. Confirm all tests and dependency checks pass:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   .\.venv\Scripts\python.exe -m pip check
   ```
2. Verify `version` in `pyproject.toml`, `__version__` in `src/rlgym_cuda/__init__.py`, release docs, and `.github/workflows/ci.yml` match the target tag (for example, `0.2.0`).
3. Clean previous build artifacts and build pure-Python `sdist` and `wheel` distributions:
   ```powershell
   python -m pip install --upgrade build twine
   python -m build
   twine check dist/*
   ```
4. Test wheel installation in a fresh CPU virtual environment to confirm `rlgym-api` resolves without pulling `torch` or `rocketsim-cuda` unexpectedly:
   ```powershell
   python -m venv .venv-release-check
   .venv-release-check\Scripts\python.exe -m pip install dist\rlgym_cuda-0.2.0-py3-none-any.whl
   .venv-release-check\Scripts\python.exe -c "import rlgym_cuda, rlgym_cuda.common_values; assert rlgym_cuda.__version__ == '0.2.0'"
   ```
5. Optionally upload to TestPyPI first (`twine upload --repository testpypi dist/*`) and verify installation.
6. Create an annotated git tag and push tag/release to GitHub, then upload to PyPI:
   ```powershell
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   twine upload dist/*
   ```
