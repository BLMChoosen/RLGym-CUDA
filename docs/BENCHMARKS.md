# RLGym-CUDA Phase 2 Benchmarks, Profiling, and Training Results

This document records the reproducible GPU rollout benchmarks, `torch.profiler` and CUDA Event phase breakdowns, pure-GPU PPO training runs, `RocketSimVisRenderer` UDP packet schema, and Phase 3 optimization recommendations for `RLGym-CUDA`.

## Test environment

All measurements in this document were collected in a single idle session on the following hardware and software stack:

- **GPU:** NVIDIA GeForce RTX 5060 (8 GiB VRAM, `cuda:0`)
- **OS & Python:** Windows (`win_amd64`), Python `3.14.7` (`.venv`)
- **Packages:** `torch 2.11.0+cu128`, `rocketsim-cuda 0.1.8`, `rlgym-api 2.0.0`, `rlgym 2.0.1`, `rlgym-cuda 0.1.0`, `pytest 9.2.0`
- **Test suite:** `119 passed` in `31.59 s` (`.\.venv\Scripts\pytest.exe -v`)

---

## Rollout throughput benchmarks (`examples/bench_rollout_gpu.py`)

Both before and after measurements use `examples/bench_rollout_gpu.py` with `num_envs=4096`, `tick_skip=8`, `warmup_steps=50`, `steps=500`, `DefaultObs(zero_padding=None)`, `LookupTableAction`, `CombinedReward((GoalReward(), 10.0), (TouchReward(), 1.0), (VelocityBallToGoalReward(), 0.5), (VelocityPlayerToBallReward(), 0.1))`, `GoalCondition()`, `TimeoutCondition(timeout_seconds=300.0)`, and `auto_reset=True`.

To reproduce the rollout benchmarks, run:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 500
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 500
```

| Configuration | Phase | Elapsed (500 steps) | Env Steps/s | Agent Steps/s | Physics Ticks/s | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1v1`** (`cars_per_env=2`, `obs_dim=85`) | Pre-optimization | `2.0469 s` | `1,000,529` | `2,001,058` | `8,004,234` | — |
| **`1v1`** (`cars_per_env=2`, `obs_dim=85`) | Post-optimization | `1.2987 s` | `1,577,016` | `3,154,031` | `12,616,125` | **+57.6%** |
| **`2v2`** (`cars_per_env=4`, `obs_dim=127`) | Pre-optimization | `2.1158 s` | `967,963` | `3,871,851` | `7,743,702` | — |
| **`2v2`** (`cars_per_env=4`, `obs_dim=127`) | Post-optimization | `1.3712 s` | `1,493,605` | `5,974,418` | `11,948,837` | **+54.3%** |

---

## Rollout profiler analysis (`examples/profile_rollout_gpu.py`)

`examples/profile_rollout_gpu.py` profiles `RLGymCudaEnv.step()` across six `torch.profiler.record_function` scopes (`action_parser`, `rocketsim_cuda.step`, `done_conditions`, `reward_fn`, `auto_reset`, `obs_builder`) without adding profiling overhead to production `RLGymCudaEnv.step()` calls. Because Windows non-administrator sessions return `CUPTI_ERROR_INVALID_DEVICE` during Kineto GPU counter initialization, `examples/profile_rollout_gpu.py` runs a second pass using `torch.cuda.Event(enable_timing=True)` pairs per phase to measure GPU stream execution time accurately alongside the `torch.profiler` CPU dispatch breakdown.

To run the profiler for `1v1` and `2v2`, run:

```powershell
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 100
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 100
```

### Bottleneck diagnosis (pre-optimization)

The baseline profiler revealed that `RLGymCudaEnv.step()` was **CPU op-launch bound**, not GPU-compute bound:

1. Total CPU dispatch time across the 6 phases (`539.3 ms` in `1v1`, `582.7 ms` in `2v2` over 100 steps) exceeded GPU stream execution time (`440.1 ms` in `1v1`, `413.3 ms` in `2v2`).
2. `obs_builder` (`33.8%` CPU in `1v1`), `reward_fn` (`23.9%`), `auto_reset` (`22.2%`), and `rocketsim_cuda.step` (`14.8%`) launched dozens of tiny PyTorch elementwise/copy ops per step (`3,800` `aten::copy_`, `3,200` `aten::mul`, `1,800` `aten::to`, `1,200` `aten::sub`, `900` `aten::where`, and `500` `aten::index` calls per 100 steps in `1v1`).
3. `BatchedTransitionEngine.step()` and `reset_masked()` re-wrapped 26–30 static `GpuTensorView` pointers via `torch.from_dlpack` on every step even though `RocketSimBatchedEnv` allocates monolithic VRAM buffers once.

### Per-phase breakdown (`1v1`, `num_envs=4096`, `tick_skip=8`, `100` steps)

| Phase | Pre CPU (ms) | Pre CPU % | Pre CUDA Ev (ms) | Post CPU (ms) | Post CPU % | Post CUDA Ev (ms) | CPU Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `action_parser` | `9.364` | `1.7%` | `8.568` | `9.111` | `2.6%` | `8.004` | `-2.7%` |
| `rocketsim_cuda.step` | `79.967` | `14.8%` | `85.955` | `37.403` | `10.6%` | `77.050` | **`-53.2%`** |
| `done_conditions` | `19.136` | `3.5%` | `7.915` | `15.295` | `4.4%` | `6.609` | `-20.1%` |
| `reward_fn` | `128.937` | `23.9%` | `100.780` | `117.405` | `33.4%` | `58.763` | `-8.9%` |
| `auto_reset` | `119.821` | `22.2%` | `101.439` | `54.059` | `15.4%` | `42.864` | **`-54.9%`** |
| `obs_builder` | `182.042` | `33.8%` | `135.447` | `118.029` | `33.6%` | `86.041` | **`-35.2%`** |
| **Total (6 phases)** | **`539.269`** | `100.0%` | **`440.103`** | **`351.301`** | `100.0%` | **`279.330`** | **`-34.9%`** |

### Per-phase breakdown (`2v2`, `num_envs=4096`, `tick_skip=8`, `100` steps)

| Phase | Pre CPU (ms) | Pre CPU % | Pre CUDA Ev (ms) | Post CPU (ms) | Post CPU % | Post CUDA Ev (ms) | CPU Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `action_parser` | `9.749` | `1.7%` | `7.941` | `9.560` | `2.5%` | `7.764` | `-1.9%` |
| `rocketsim_cuda.step` | `81.975` | `14.1%` | `152.880` | `39.034` | `10.2%` | `149.485` | **`-52.4%`** |
| `done_conditions` | `17.217` | `3.0%` | `1.991` | `15.502` | `4.1%` | `7.005` | `-10.0%` |
| `reward_fn` | `136.984` | `23.5%` | `31.138` | `114.161` | `29.9%` | `25.069` | `-16.7%` |
| `auto_reset` | `130.686` | `22.4%` | `91.016` | `69.925` | `18.3%` | `20.706` | **`-46.5%`** |
| `obs_builder` | `206.134` | `35.4%` | `128.324` | `133.513` | `35.0%` | `81.038` | **`-35.2%`** |
| **Total (6 phases)** | **`582.745`** | `100.0%` | **`413.289`** | **`381.695`** | `100.0%` | **`291.066`** | **`-34.5%`** |

### Implemented optimizations

The following zero-sync, backward-compatible optimizations produced the gains above without changing public contracts or `data_ptr()` stability:

1. **Packed 5-event buffers (`src/rlgym_cuda/api/state.py`):** Replaced 5-element Python loops over `touches`, `shots`, `saves`, `goals`, and `assists` with contiguous `[5, N, C]` `int64` tensors (`_prev_totals`, `_scratch_totals`, `_deltas_buf`), cutting `snapshot_totals`, `update_deltas`, and `reset_deltas` from 30 kernel launches per step down to 6.
2. **Packed terminal delta snapshots (`src/rlgym_cuda/env.py`):** Pre-allocated a single `[5, N, C]` `_delta_snapshot` buffer so `_snapshot_terminal_info` copies all 5 `delta_*` tensors in 1 `copy_` instead of 5 while keeping `_terminal_snapshots` isolated across `auto_reset=True`.
3. **Eliminated redundant DLPack re-wrapping (`src/rlgym_cuda/api/engine.py`):** In `BatchedTransitionEngine.step()` and `reset_masked()`, when backed directly by `RocketSimBatchedEnv`, calls `sim.step_actions` and `sim.reset_masked` directly without re-wrapping 26–30 static `GpuTensorView` pointers via `torch.from_dlpack` on every step.
4. **Fused `DefaultObs` kernels and `1v1` fast path (`src/rlgym_cuda/obs_builders/default_obs.py`):**
   - Precomputed `_pad_order_per_car` (`[C, 34]`) to gather team-ordered boost pads in 1 `aten::index` op instead of 3.
   - Precomputed `_ball_scale_inv`, `_car_scale`, `_self_car_scale_inv`, and `_orange_car_scale_inv` to fuse normalization coefficients and team inversion into single multiplications.
   - Stacked the 4 boolean/uint8 car flags before casting once to `float32`, and halved quaternion scalar multiplies.
   - Added a `c == 2` (`1v1`, `zero_padding=None`) fast path using `torch.stack((cars_blue[:, 1, :], cars_orange[:, 0, :]), dim=1)` instead of 2D fancy indexing, verified by `test_1v1_blue_orange_mirror_symmetry_and_opponent_frame` in `tests/test_obs_builder.py`.

In `1v1`, these changes reduced `aten::copy_` calls per 100 steps from `3,800` to `1,600` (`-57.9%`), `aten::mul` from `3,200` to `2,100` (`-34.4%`), `aten::index` from `500` to `200` (`-60.0%`), and `aten::masked_fill_` from `500` to `100` (`-80.0%`).

---

## Pure-GPU PPO training runs (`examples/train_ppo_gpu.py`)

Both runs executed end-to-end on `cuda:0` (actor-critic inference, `RLGymCudaEnv` stepping, rollout buffering, GAE, and mini-batch PPO updates) with zero host-device copies inside the rollout loop and zero `NaN`/`Inf` occurrences. Note that update `1` includes initial CUDA/cuBLAS context warmup; updates `2+` reflect steady-state training throughput.

### `1v0` run (`--mode 1v0 --num-envs 2048 --rollout-steps 32 --total-steps 262144`)

Command:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v0 --num-envs 2048 --rollout-steps 32 --total-steps 262144
```

| Update | Global Steps | `sps_env` (agent/s) | `sps_train` (agent/s) | Mean Reward | Touches | Goals | Policy Loss | Value Loss | Entropy | VRAM (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1/4` | `65,536` | `50,675` | `28,315` | `+0.02021` | `0` | `0` | `-0.01037` | `0.03130` | `4.4934` | `40.2` |
| `2/4` | `131,072` | `423,729` | `129,740` | `+0.00986` | `74` | `0` | `-0.00585` | `0.04391` | `4.4876` | `40.2` |
| `3/4` | `196,608` | `440,360` | `134,045` | `-0.00920` | `67` | `0` | `-0.00627` | `0.04639` | `4.4819` | `40.2` |
| `4/4` | `262,144` | `463,010` | `134,476` | `-0.00447` | `48` | `0` | `-0.00650` | `0.02814` | `4.4694` | `40.2` |

### `1v1` run (`--mode 1v1 --num-envs 1024 --rollout-steps 32 --total-steps 524288`)

Command:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v1 --num-envs 1024 --rollout-steps 32 --total-steps 524288
```

| Update | Global Steps | `sps_env` (agent/s) | `sps_train` (agent/s) | Mean Reward | Touches | Goals | Policy Loss | Value Loss | Entropy | VRAM (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1/8` | `65,536` | `50,399` | `28,693` | `+0.02024` | `0` | `0` | `-0.01029` | `0.02701` | `4.4928` | `46.3` |
| `2/8` | `131,072` | `451,440` | `131,909` | `+0.00933` | `88` | `0` | `-0.00622` | `0.05628` | `4.4892` | `46.3` |
| `3/8` | `196,608` | `452,349` | `135,394` | `-0.01150` | `55` | `0` | `-0.00745` | `0.05642` | `4.4844` | `46.3` |
| `4/8` | `262,144` | `422,767` | `128,074` | `-0.00668` | `15` | `0` | `-0.00780` | `0.03204` | `4.4765` | `46.3` |
| `5/8` | `327,680` | `434,753` | `132,077` | `-0.00312` | `25` | `0` | `-0.00734` | `0.03000` | `4.4685` | `46.3` |
| `6/8` | `393,216` | `471,168` | `137,883` | `-0.00224` | `38` | `0` | `-0.00778` | `0.02749` | `4.4608` | `46.3` |
| `7/8` | `458,752` | `438,456` | `134,176` | `-0.00108` | `123` | `0` | `-0.00725` | `0.03119` | `4.4533` | `46.3` |
| `8/8` | `524,288` | `431,403` | `132,724` | `-0.00038` | `36` | `0` | `-0.00855` | `0.02470` | `4.4461` | `46.3` |

---

## `RocketSimVisRenderer` UDP JSON schema

`RocketSimVisRenderer` (`src/rlgym_cuda/renderers/rocketsimvis_renderer.py`) slices only the single arena at `env_idx` from GPU VRAM to host memory (leaving all `num_envs - 1` remaining arenas on `cuda:0`) and transmits a UTF-8 JSON packet over UDP (`socket.SOCK_DGRAM`) to `(host, port)` (default `127.0.0.1:9273`):

```json
{
  "gamemode": "soccar",
  "ball_phys": {
    "pos": [x, y, z],
    "vel": [vx, vy, vz],
    "ang_vel": [wx, wy, wz],
    "forward": [fx, fy, fz],
    "up": [ux, uy, uz]
  },
  "cars": [
    {
      "team_num": 0,
      "phys": {
        "pos": [x, y, z],
        "vel": [vx, vy, vz],
        "ang_vel": [wx, wy, wz],
        "forward": [fx, fy, fz],
        "up": [ux, uy, uz]
      },
      "boost_amount": 33.333332,
      "on_ground": true,
      "is_demoed": false,
      "has_flipped_or_double_jumped": false
    }
  ],
  "boost_pad_states": [true, false]
}
```

Field notes:

- `forward` and `up` are unit vectors derived from normalized `(w, x, y, z)` quaternions; both keys are omitted when `send_rotation=False`.
- `boost_amount` is in `[0.0, 100.0]` directly from `car_obs[..., 13]`.
- `boost_pad_states` contains `34` booleans reordered from RocketSim pad order into RLGym `BOOST_LOCATIONS` order via `BLUE_TO_RLGYM_PAD_ORDER`; omitted when `send_boost_pads=False`.

---

## Phase 3 recommendations

Because profiling confirms that `RLGymCudaEnv` is still CPU op-launch bound (`obs_builder`, `reward_fn`, and `auto_reset` together account for ~83% of CPU dispatch time), Phase 3 should target kernel fusion and launch-overhead elimination:

1. **`torch.compile` for modular PyTorch components:** Compile `DefaultObs.build_obs`, `CombinedReward.get_rewards`, and `ActorCritic` forward passes (`mode="reduce-overhead"` or `"default"`) to fuse elementwise quaternion math, scaling, and reward reductions into a handful of Triton/Inductor kernels.
2. **CUDA Graphs for static-shape rollout + PPO loops:** Because tensor shapes (`[N, C, obs_dim]`, `[N, C, 8]`) and `SimContext` buffer addresses (`data_ptr()`) are static across steps, capturing the PyTorch portions of `RLGymCudaEnv.step()` (or an entire `T`-step rollout + actor inference segment) into a CUDA Graph can eliminate Python/ATen CPU dispatch overhead almost entirely.
3. **Reward-kernel consolidation:** In `CombinedReward` and individual rewards (`VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `TouchReward`, `GoalReward`), pre-combining static scalar weights or fusing vector norm/dot-product chains can further reduce `reward_fn` CPU launch overhead (`33.4%` of post-opt CPU time in `1v1`).
4. **CI, multi-platform packaging, and PyPI release:** Add automated GitHub Actions GPU/lint/type-check workflows (`mypy`/`pyright`, `pytest`), publish `rlgym-cuda` wheels/sdists to PyPI with clean optional `[cuda]` dependency markers, and add `SharedInfoProvider` / `StateMutator` examples (such as weighted ball/car state setters and curriculum mutators).
