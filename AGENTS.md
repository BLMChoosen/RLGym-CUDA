# AGENTS.md — RLGym-CUDA

Universal instructions for AI coding agents working in `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`.

## Project Overview

- **Package:** `rlgym-cuda` (`src/` layout, MIT license, Python `>=3.10`, verified on `Python 3.14.7` Windows `win_amd64`).
- **Goal:** Open-source, zero-copy GPU/CUDA modular RLGym v2 environment built in **pure Python + PyTorch** on top of `rocketsim-cuda` (`RocketSimBatchedEnv`).
- **Design thesis:** Mirror RLGym v2's modular contracts (`ObsBuilder`, `RewardFunction`, `ActionParser`, `StateMutator`, `DoneCondition`, `SharedInfoProvider`, `TransitionEngine`, `Renderer`) using batched `torch.Tensor` operations on `cuda:0` — never CPU-bound per-arena Python/NumPy loops.

## Sibling Reference Repositories (Read-Only Oracles)

| Repository | Path | Rule |
| :--- | :--- | :--- |
| **RLGym v2 Oracle** | `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-Original` (`commit 2fc8d43`) | **Read-only.** Consult `rlgym/api/` and `rlgym/rocket_league/` for contracts and semantics. Never modify files here. |
| **RocketSim-CUDA** | `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim` (`0.1.9` source, local `0.1.8` `cp314` wheel in `dist\`) | **Read-only** from this workspace. Consult `python/rocketsim_cuda/gym_env.py` for exact `RocketSimBatchedEnv` APIs. |

Always inspect the real files in `RLGym-Original` or `RocketSim` before referencing any class, method, tensor shape, dtype, or `get_info()` key.

## Core Architectural Invariants

1. **Zero-copy GPU VRAM loop:** Observations, actions, rewards, terminations, truncations, and state mutations operate on `cuda:0` tensors (`torch.from_dlpack` views from `RocketSimBatchedEnv`). Do not add `.cpu()`, `.numpy()`, `torch.tensor(...)` host copies, or per-arena Python `for` loops in `step()`/`reset()` hot paths.
2. **No CUDA recompilation:** `rlgym-cuda` is pure Python + PyTorch. Do not invoke `nvcc`, `cmake`, `ninja`, or `pip install C:\Users\Choosen\Documents\Estudo-Executor\RocketSim`.
3. **Python 3.14 / `rlgym-api` dependency discipline:**
   - Depend only on `rlgym-api>=2.0.0` in `[project].dependencies`.
   - Keep `torch>=2.0` and `rocketsim-cuda>=0.1.8` under `[project.optional-dependencies].cuda`.
   - **Never** install `rlgym[rl]` or `rlgym-rocket-league` in `.venv` (they pin `numpy<2`, which breaks on `cp314` and defeats the GPU-only design).
4. **Type safety & modular contracts:** Preserve `rlgym.api` `Generic[AgentID, ObsType, ActionType, EngineActionType, RewardType, StateType, ObsSpaceType, ActionSpaceType]` structure and type annotations across public APIs.
5. **Pre-allocated / mask-based resets:** Use `RocketSimBatchedEnv.reset_masked(mask)` for selective GPU episode resets without CPU barriers.
6. **Public API docs:** Keep docstrings accurate and update `docs/` whenever public interfaces or environment requirements change.

## Environment & Commands (Windows PowerShell)

Always use the dedicated virtual environment at `.\.venv`:

```powershell
# Activate (optional)
.\.venv\Scripts\Activate.ps1

# Run smoke / test suite
.\.venv\Scripts\pytest.exe -v tests/test_env_smoke.py

# Verify installed versions and CUDA availability
.\.venv\Scripts\python.exe -c "import importlib.metadata as md, torch, rocketsim_cuda, rlgym, rlgym_cuda; from rocketsim_cuda import RocketSimBatchedEnv; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0)); print('rocketsim_cuda:', rocketsim_cuda.__version__, 'rlgym:', md.version('rlgym'), 'rlgym-api:', md.version('rlgym-api'), 'rlgym_cuda:', rlgym_cuda.__version__)"

# Reinstall package in editable mode without breaking torch+cu128 or rocketsim-cuda
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e .

# Check dependency health
.\.venv\Scripts\python.exe -m pip check
```

Notes:
- Verified runtime baseline: `Python 3.14.7`, `NVIDIA GeForce RTX 5060`, `torch 2.11.0+cu128`, `rocketsim-cuda 0.1.8`, `rlgym 2.0.1`, `rlgym-api 2.0.0`, `rlgym-cuda 0.1.0`, `pytest 9.2.0`.
- When installing `rocketsim-cuda` fresh on `cp314`, use `--no-deps` with the local prebuilt wheel: `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim\dist\rocketsim_cuda-0.1.8-cp314-cp314-win_amd64.whl`.

## Repository Layout

- `src/rlgym_cuda/` — Package source code.
- `tests/` — `pytest` suites (GPU smoke tests and future parity/contract tests).
- `docs/ENVIRONMENT.md` — Reproducible `.venv`, CUDA 12.8 PyTorch, and `rocketsim-cuda` setup.
- `docs/ARCHITECTURE_MAPPING.md` — Verified 1:1 symbol mapping between `RLGym-Original` and `RocketSimBatchedEnv`.
- `docs/SKILLS.md` — Inventory of the 14 project-scoped skills in `.agents/skills/`.
- `.agents/skills/` & `skills-lock.json` — Tracked project-scoped agent skills (do not gitignore or delete).

## Verification Before Finishing

1. Run `.\.venv\Scripts\pytest.exe -v` for all affected tests (at minimum `tests/test_env_smoke.py`).
2. Confirm no unintended edits inside `RLGym-Original` or `RocketSim` (`git status --porcelain`).
3. Confirm new GPU hot-path code keeps tensors on `cuda:0` without host-device transfers or Python per-arena loops.
