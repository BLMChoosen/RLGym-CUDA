# RLGym-CUDA Benchmarks, Profiling, and Training Results (`v0.2.0`)

This document records reproducible GPU rollout benchmarks, `torch.profiler` and CUDA Event phase breakdowns, `torch.compile` and CUDA Graph findings, the real `20,971,520`-step PPO learning run on RTX 5060, and Phase 2 historical baselines for `RLGym-CUDA`.

## Test Environment

All Phase 3 measurements were collected on the following hardware and software stack:

- **GPU:** NVIDIA GeForce RTX 5060 (8 GiB VRAM, `cuda:0`)
- **OS & Python:** Windows (`win_amd64`), Python `3.14.7` (`.venv`)
- **Packages:** `torch 2.11.0+cu128`, `rocketsim-cuda 0.1.8`, `rlgym-api 2.0.0`, `rlgym 2.0.1`, `rlgym-cuda 0.2.0`, `pytest 9.2.0`

---

## Phase 3 Rollout Throughput (`examples/bench_rollout_gpu.py`)

All benchmarks use `num_envs=4096`, `tick_skip=8`, `warmup_steps=50`, `steps=500`, `DefaultObs(zero_padding=None)`, `LookupTableAction`, `CombinedReward((GoalReward(), 10.0), (TouchReward(), 1.0), (VelocityBallToGoalReward(), 0.5), (VelocityPlayerToBallReward(), 0.1))`, `GoalCondition()`, `TimeoutCondition(timeout_seconds=300.0)`, and `auto_reset=True`.

To reproduce the Phase 3 rollout benchmarks, run:

```powershell
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 500
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 500
.\.venv\Scripts\python.exe examples/bench_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

| Configuration | Mode | Elapsed (500 steps) | Env Steps/s | Agent Steps/s | Physics Ticks/s | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`1v1`** (`C=2`, `obs_dim=85`) | Phase 2 baseline | `1.2987 s` | `1,577,016` | `3,154,031` | `12,616,125` | Phase 2 post-opt reference |
| **`1v1`** (`C=2`, `obs_dim=85`) | Pre-Phase 3 session eager | `1.7538 s` | `1,167,726` | `2,335,452` | `9,341,810` | Session baseline before M1 |
| **`1v1`** (`C=2`, `obs_dim=85`) | Post-Phase 3 eager (fused ops) | `1.2316 s`–`1.3737 s` | `1,490,903`–`1,662,884` | `2,981,806`–`3,325,767` | `11.93M`–`13.30M` | Manual PyTorch fusion |
| **`1v1`** (`C=2`, `obs_dim=85`) | `--compile` (`inductor`) | `1.2213 s` | `1,676,834` | `3,353,668` | `13,414,672` | `TritonMissing` warning -> safe eager fallback |
| **`1v1`** (`C=2`, `obs_dim=85`) | `--compile --compile-backend cudagraphs` | `0.7618 s` | `2,688,251` | `5,376,502` | `21,506,008` | Dynamo `cudagraphs` backend |
| **`1v1`** (`C=2`, `obs_dim=85`) | **`--cuda-graph` (`CUDAGraphEnvWrapper`)** | **`0.4032 s`–`0.4267 s`** | **`4,799,534`–`5,079,856`** | **`9,599,068`–`10,159,713`** | **`38.40M`–`40.64M`** | **3.0x–3.2x** vs Phase 2 (`1.58M`) |
| **`2v2`** (`C=4`, `obs_dim=127`) | Phase 2 baseline | `1.3712 s` | `1,493,605` | `5,974,418` | `11,948,837` | Phase 2 post-opt reference |
| **`2v2`** (`C=4`, `obs_dim=127`) | Pre-Phase 3 session eager | `1.4876 s` | `1,376,754` | `5,507,018` | `11,014,035` | Session baseline before M1 |
| **`2v2`** (`C=4`, `obs_dim=127`) | Post-Phase 3 eager (fused ops) | `1.2418 s`–`1.3519 s` | `1,514,945`–`1,649,169` | `6,059,778`–`6,596,675` | `12.12M`–`13.19M` | Manual PyTorch fusion |
| **`2v2`** (`C=4`, `obs_dim=127`) | `--compile --compile-backend cudagraphs` | `0.9964 s` | `2,055,398` | `8,221,592` | `16,443,184` | Dynamo `cudagraphs` backend |
| **`2v2`** (`C=4`, `obs_dim=127`) | **`--cuda-graph` (`CUDAGraphEnvWrapper`)** | **`0.8092 s`–`0.8362 s`** | **`2,449,117`–`2,530,995`** | **`9,796,466`–`10,123,982`** | **`19.59M`–`20.25M`** | **1.64x–1.69x** vs Phase 2 (`1.49M`) |

---

## Phase 3 Profiler Breakdown (`examples/profile_rollout_gpu.py`)

To run the profiler for `1v1` and `2v2` (both eager and `--cuda-graph`), run:

```powershell
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 100
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --warmup-steps 50 --steps 100 --cuda-graph
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 100
.\.venv\Scripts\python.exe examples/profile_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --warmup-steps 50 --steps 100 --cuda-graph
```

### Eager 6-Phase Comparison (`warmup=50`, `steps=100`)

#### `1v1` (`num_envs=4096`, `cars_per_env=2`, `tick_skip=8`)

| Phase | Pre-M1 CPU (ms) | Post-M1 CPU (ms) | CPU Change | Pre-M1 CUDA Ev (ms) | Post-M1 CUDA Ev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `action_parser` | `9.105` | `9.002` | `-1.1%` | — | — |
| `rocketsim_cuda.step` | `37.094` | `37.199` | `+0.3%` | — | — |
| `done_conditions` | `15.310` | `13.275` | **`-13.3%`** | — | — |
| `reward_fn` | `118.417` | `95.717` | **`-19.2%`** | — | — |
| `auto_reset` | `52.808` | `52.834` | `+0.0%` | — | — |
| `obs_builder` | `118.910` | `109.387` | **`-8.0%`** | — | — |
| **Total (6 phases)** | **`351.644`** | **`317.415`** | **`-9.7%`** | **`271.015`** | **`251.595`** (`-7.2%`) |

#### `2v2` (`num_envs=4096`, `cars_per_env=4`, `tick_skip=8`)

| Phase | Pre-M1 CPU (ms) | Post-M1 CPU (ms) | CPU Change | Pre-M1 CUDA Ev (ms) | Post-M1 CUDA Ev (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `action_parser` | `11.378` | `8.901` | **`-21.8%`** | — | — |
| `rocketsim_cuda.step` | `49.020` | `37.731` | **`-23.0%`** | — | — |
| `done_conditions` | `19.429` | `13.426` | **`-30.9%`** | — | — |
| `reward_fn` | `149.467` | `85.584` | **`-42.7%`** | — | — |
| `auto_reset` | `78.964` | `75.663` | `-4.2%` | — | — |
| `obs_builder` | `167.720` | `117.909` | **`-29.7%`** | — | — |
| **Total (6 phases)** | **`475.978`** | **`339.214`** | **`-28.7%`** | **`310.527`** | **`265.658`** (`-14.4%`) |

### CUDA Graph 5-Phase Replay (`--cuda-graph`, `warmup=50`, `steps=100`)

| Phase | `1v1` CPU (ms) | `2v2` CPU (ms) |
| :--- | :---: | :---: |
| `graph_pre` | `9.830` | `10.934` |
| `rocketsim_cuda.step` | `19.193` | `53.496` |
| `graph_post_step` | `3.846` | `2.976` |
| `sim.reset_masked` | `4.406` | `6.821` |
| `graph_post_reset` | `3.543` | `5.898` |
| **Total (5 phases)** | **`40.817`** (**`-88.4%`** vs `351.644`) | **`80.126`** (**`-83.2%`** vs `475.978`) |
| **Total CUDA Events** | **`80.284`** | **`160.809`** |

---

## Phase 3 Technical Findings & Constraints

1. **Manual PyTorch kernel fusion & dispatch pruning (eager path):**
   - `VelocityBallToGoalReward` and `VelocityPlayerToBallReward` now cache static `team_ids` target goals and replace `[N, C, 3]` normalized direction tensors and divisions with fused `dot * rsqrt(dot_sq.clamp_min(1e-16)) * (1 / max_speed)`.
   - `GoalReward` eliminates redundant `ones_like`/`neg_ones`/`zeros_like` tensor allocations; `CombinedReward` initializes from the first active term and accumulates in-place via `.add_(..., alpha=weight)`.
   - `DefaultObs` consolidates scratch buffers and adds `build_obs_into` for zero-copy static output writes while keeping standard `build_obs` safe from output aliasing.
   - `TimeoutCondition` caches `int64` tick buffers, and `RLGymCudaEnv._apply_masked_reset` skips stateless built-in masked resets when verified by exact method identity (`type(comp).reset is <Builtin>.reset`).
2. **`torch.compile` on Windows + Python 3.14 (`cp314`):**
   - `triton` is unavailable on Windows `cp314-win_amd64`, so `torch.compile(..., backend="inductor")` raises `torch._inductor.exc.TritonMissing`.
   - Rather than forcing fragile compiler workarounds, `rlgym_cuda.compile_utils.maybe_compile` checks `is_triton_available()`, emits a clear `RuntimeWarning`, and safely falls back to eager execution when `backend="inductor"` is requested without Triton.
   - `torch.compile(..., backend="cudagraphs")` succeeds without Triton (`2.69M` env/s `1v1`, `2.06M` env/s `2v2`), though explicit 3-segment capture in `CUDAGraphEnvWrapper` outperforms Dynamo `cudagraphs` (`5.08M` vs `2.69M` env/s `1v1`).
3. **`SimContext` Stream 0 vs. PyTorch Capture Stream:**
   - `RocketSimBatchedEnv.sim.get_stream()` returns `0` (legacy CUDA default stream), whereas `torch.cuda.graph()` captures on a dedicated non-default capture stream. Attempting monolithic capture emits `UserWarning: The CUDA Graph is empty`.
   - `CUDAGraphEnvWrapper` resolves this cleanly without recompiling `rocketsim-cuda` by capturing the three pure-PyTorch tensor segments around stream-0 `SimContext` calls (`_graph_pre`, `sim.step_actions`, `_graph_post_step`, `sim.reset_masked`, `_graph_post_reset`).

---

## Real RTX 5060 PPO Learning Run (`1v0`, `20,971,520` Steps)

Command:

```powershell
.\.venv\Scripts\python.exe examples/train_ppo_gpu.py --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --update-epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2
```

Configuration header:
`RLGym-CUDA Pure-GPU PPO | device=NVIDIA GeForce RTX 5060 (cuda:0) | mode=1v0 (N=1024, C=1, T=128, batch=131072, mb=16384, epochs=3, updates=160, obs_dim=64, actions=90)` (wall-clock duration: `2m03s`).

### Learning Trajectory (Sampled Milestones Across All 160 Updates)

| Update | Global Steps | `sps_env` (agent/s) | `sps_train` (agent/s) | Mean Reward | Touches | Goals | Policy Loss | Value Loss | Entropy | VRAM (MiB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1/160` | `131,072` | `86,638` | `53,072` | `+0.00869` | `88` | `0` | `-0.00383` | `0.28093` | `4.4975` | `58.5` |
| `5/160` | `655,360` | `219,920` | `170,963` | `+0.00944` | `106` | `0` | `-0.00253` | `0.52502` | `4.4562` | `58.5` |
| `10/160` | `1,310,720` | `221,973` | `170,991` | `+0.01630` | `228` | `0` | `-0.00251` | `0.83298` | `4.4053` | `58.5` |
| `15/160` | `1,966,080` | `237,788` | `184,298` | `+0.02621` | `260` | `0` | `-0.00296` | `0.95520` | `4.2910` | `58.5` |
| `20/160` | `2,621,440` | `239,915` | `186,041` | `+0.03920` | `302` | `0` | `-0.00306` | `1.00696` | `4.1068` | `58.5` |
| `25/160` | `3,276,800` | `245,119` | `187,922` | `+0.07133` | `403` | `0` | `-0.00216` | `1.98652` | `3.8965` | `58.5` |
| `30/160` | `3,932,160` | `239,852` | `185,778` | `+0.12643` | `699` | `0` | `-0.00186` | `3.17364` | `3.7572` | `58.5` |
| `40/160` | `5,242,880` | `231,798` | `180,371` | `+0.18222` | `970` | `0` | `-0.00180` | `1.57204` | `3.5728` | `58.5` |
| `50/160` | `6,553,600` | `237,035` | `183,990` | `+0.22169` | `1,028` | `0` | `-0.00249` | `0.66103` | `3.3786` | `58.5` |
| `60/160` | `7,864,320` | `229,129` | `177,777` | `+0.24034` | `1,118` | `0` | `-0.00197` | `0.40869` | `3.2600` | `58.5` |
| `70/160` | `9,175,040` | `231,677` | `179,619` | `+0.25118` | `1,061` | `0` | `-0.00164` | `0.27451` | `3.1748` | `58.5` |
| `80/160` | `10,485,760` | `245,478` | `189,948` | `+0.25666` | `1,113` | `0` | `-0.00184` | `0.19503` | `3.1292` | `58.5` |
| `90/160` | `11,796,480` | `236,246` | `182,668` | `+0.26459` | `1,089` | `0` | `-0.00175` | `0.13362` | `3.0440` | `58.5` |
| `100/160` | `13,107,200` | `235,112` | `180,386` | `+0.26769` | `1,069` | `0` | `-0.00152` | `0.11423` | `2.8446` | `58.5` |
| `110/160` | `14,417,920` | `235,964` | `183,973` | `+0.26973` | `1,133` | `0` | `-0.00066` | `0.10522` | `2.6893` | `58.5` |
| `120/160` | `15,728,640` | `232,838` | `180,598` | `+0.27213` | `1,163` | `0` | `-0.00119` | `0.07503` | `2.5959` | `58.5` |
| `130/160` | `17,039,360` | `241,790` | `186,702` | `+0.27652` | `1,204` | `0` | `-0.00108` | `0.05246` | `2.5121` | `58.5` |
| `140/160` | `18,350,080` | `201,249` | `160,769` | `+0.27746` | `1,257` | `0` | `-0.00132` | `0.05320` | `2.4908` | `58.5` |
| `146/160` | `19,136,512` | `227,118` | `175,080` | `+0.27831` | **`1,331`** | `0` | `-0.00098` | `0.05080` | `2.4830` | `58.5` |
| `150/160` | `19,660,800` | `215,097` | `167,490` | `+0.27832` | `1,298` | `0` | `-0.00127` | `0.04206` | `2.4662` | `58.5` |
| `154/160` | `20,185,088` | `231,243` | `179,094` | **`+0.28072`** | `1,284` | `0` | `+0.00134` | **`0.03335`** | `2.4735` | `58.5` |
| `160/160` | `20,971,520` | `231,069` | `179,851` | `+0.27981` | `1,247` | `0` | `-0.00162` | `0.04189` | `2.4408` | `58.5` |

**Learning progression summary:**
- **`mean_reward`:** `+0.00869` (update 1) to **`+0.28072`** (peak at update 154, `+0.27981` at update 160 — **32x** improvement).
- **`touches` per rollout:** `88` (update 1) to **`1,331`** (peak at update 146, `1,247` at update 160 — **15x** increase in ball hits).
- **Policy & value convergence:** Policy entropy decreased smoothly from `4.4975` to `2.4408`, value loss converged from `0.28–3.17` down to `0.033–0.042`, and VRAM stayed flat at `58.5 MiB` across all 160 updates with zero `NaN`/`Inf`.

> **Upstream `rocketsim-cuda 0.1.8` Physics Note (`goals=0` Root Cause):**
> Direct inspection of `RocketSim/include/rocketsim_cuda/physics/arena_sdf.cuh` (lines 77–135) and `contact_solver.cuh` (lines 407–420) plus live GPU ball-launch verification confirms why `goals=0` occurs from interior play in `rocketsim-cuda 0.1.8`: `arena_sdf_and_normal` only enters the goal-cavity branch when `y_abs >= SDF_ARENA_EXTENT_Y` (`5120.0`), while `resolve_ball_arena_collision` triggers whenever `dist < ball_radius` (`92.75`), which occurs at `y_abs = 5120.0 - 92.75 = 5027.25` against the `arena_sdf_2d_wall` back wall (`d_back = 5120 - y_abs`). Because `rlgym-cuda` does not modify or recompile `RocketSim`, interior shots bounce at `y_abs ~ 5024` and `is_goal` triggers only when the ball is placed past `|y| > 5215.5`.

---

## Phase 2 Historical Reference (`v0.1.0`)

For historical comparison, Phase 2 introduced packed 5-event `BatchedState` buffers, direct `SimContext` calls in `BatchedTransitionEngine`, and vectorized `DefaultObs`:

- **Phase 2 Rollout Throughput (`num_envs=4096`, `tick_skip=8`, `steps=500`):**
  - `1v1` (`obs_dim=85`): `1,000,529` -> `1,577,016` env/s (`+57.6%`)
  - `2v2` (`obs_dim=127`): `967,963` -> `1,493,605` env/s (`+54.3%`)
- **Phase 2 Profiler (`100` steps):**
  - `1v1`: `539.269 ms` -> `351.301 ms` CPU (`-34.9%`); `440.103 ms` -> `279.330 ms` CUDA Events
  - `2v2`: `582.745 ms` -> `381.695 ms` CPU (`-34.5%`); `413.289 ms` -> `291.066 ms` CUDA Events

### `RocketSimVisRenderer` UDP JSON Schema

`RocketSimVisRenderer` (`src/rlgym_cuda/renderers/rocketsimvis_renderer.py`) slices only `env_idx` from GPU VRAM to host memory and sends UTF-8 JSON over `socket.SOCK_DGRAM` to `(host, port)` (default `127.0.0.1:9273`):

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
