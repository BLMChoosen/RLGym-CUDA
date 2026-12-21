# Environment Setup & Verification

This document describes the dedicated Python virtual environment for `RLGym-CUDA`, its exact package versions, why specific installation flags are required on Python 3.14 (Windows), and how to verify everything without triggering a CUDA/C++ rebuild.

---

## Hardware & Runtime Baseline

Verified on the target workstation:

| Component | Verified Value |
| :--- | :--- |
| **OS** | Windows (`win_amd64`) |
| **Python** | `Python 3.14.7` (`py -3.14`, ABI `cp314-cp314-win_amd64`) |
| **GPU** | `NVIDIA GeForce RTX 5060` (8 GiB VRAM) |
| **PyTorch** | `2.11.0+cu128` (CUDA `12.8`, `torch.cuda.is_available() == True`) |
| **Physics Engine** | `rocketsim-cuda 0.1.8` (local prebuilt `cp314` wheel from `RocketSim\dist\`) |
| **RLGym API** | `rlgym-api 2.0.0`, `rlgym 2.0.1` |
| **Local Package** | `rlgym-cuda 0.2.0` (editable install at `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`) |

---

## Virtual Environment Location & Activation

The dedicated virtual environment lives at:

```text
C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.venv
```

Activate it in PowerShell from `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or invoke executables directly without shell activation:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\pytest.exe --version
```

---

## Exact Reproducible Installation Sequence

Run the following steps in order from `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`:

### 1. Create the Virtual Environment and Upgrade Build Tooling

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=68"
```

### 2. Install PyTorch with CUDA 12.8 Support

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

This installs `torch-2.11.0+cu128` (`cp314-cp314-win_amd64`) from the official PyTorch CUDA 12.8 wheel index rather than the CPU-only default wheel.

### 3. Install `rocketsim-cuda` from the Prebuilt Local Wheel (No CUDA Recompile)

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps C:\Users\Choosen\Documents\Estudo-Executor\RocketSim\dist\rocketsim_cuda-0.1.8-cp314-cp314-win_amd64.whl
```

**Why `--no-deps` and the local wheel path are required:**
- **Repo `0.1.9` vs Local Wheel `0.1.8`:** The sibling repository `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim` has `version = "0.1.9"` in `RocketSim\pyproject.toml`, while its prebuilt Python 3.14 wheel at `RocketSim\dist\rocketsim_cuda-0.1.8-cp314-cp314-win_amd64.whl` is version `0.1.8`. Commits between `0.1.8` and `0.1.9` only touched CI workflows, `ROCKETSIM_BUILD_TESTS` CMake gating, and the version bump—the runtime `gym_env.py` and CUDA kernel APIs match.
- **PyPI `cp310`–`cp313` Wheel-Only Behavior:** PyPI `rocketsim-cuda` (`0.1.9`) publishes prebuilt wheels only for Python `cp310`–`cp313` and publishes no source distribution (`sdist`). Running `pip install rocketsim-cuda` on Python 3.14 fails with `No matching distribution found`.
- **Avoiding CUDA Recompilation:** Running `pip install C:\Users\Choosen\Documents\Estudo-Executor\RocketSim` from source invokes `scikit-build-core`, CMake, Ninja, MSVC, and `nvcc` to recompile the C++20/CUDA extension. Installing the prebuilt `.whl` with `--no-deps` links directly to the compiled `_rocketsim_cuda.cp314-win_amd64.pyd` binary without touching `nvcc` or `torch` dependencies.

### 4. Install `rlgym` and `pytest`

```powershell
.\.venv\Scripts\python.exe -m pip install "rlgym>=2.0.0" pytest
```

> **CRITICAL — Do NOT install `rlgym[rl]` or `rlgym-rocket-league` on Python 3.14:**
> - `rlgym 2.0.1` is an installation wrapper whose package metadata states: *"DO NOT specify this package as a dependency, this is an installation only package... depend directly on rlgym-api"*. Installing `rlgym>=2.0.0` (without extras) pulls `rlgym-api==2.0.0` (`requires-python >=3.7`, zero dependencies), making both `import rlgym` and `import rlgym.api` work cleanly.
> - Installing `rlgym[rl]` pulls `rlgym-rocket-league==2.0.1`, which pins `numpy<2`. Because `numpy<2` has no `cp314` wheels on PyPI, installing `rlgym[rl]` on Python 3.14 fails or attempts a legacy C source build.
> - `RLGym-CUDA` intentionally replaces CPU-bound `rlgym-rocket-league` / NumPy wrappers with GPU-native PyTorch tensors over `rocketsim-cuda`, so `numpy` is not required at runtime (PyTorch prints a benign `Failed to initialize NumPy: No module named 'numpy'` warning if NumPy is absent; pure CUDA tensor execution is unaffected).

### 5. Install `rlgym-cuda` in Editable Mode

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e .
```

**Why `pyproject.toml` separates `dependencies` and `[project.optional-dependencies].cuda`:**
- `[project].dependencies` declares only `"rlgym-api>=2.0.0"`.
- `[project.optional-dependencies].cuda` declares `["torch>=2.0", "rocketsim-cuda>=0.1.8"]`.
- Keeping `torch` and `rocketsim-cuda` under the optional `cuda` extra ensures `pip install --no-build-isolation -e .` resolves cleanly on `cp314` without overwriting `torch+cu128` with a CPU wheel or failing to locate a `cp314` `rocketsim-cuda` wheel on PyPI.

---

## Installed Packages Snapshot (`.venv`)

Verified via `.\.venv\Scripts\python.exe -m pip list`:

| Package | Version | Notes |
| :--- | :--- | :--- |
| `rlgym-cuda` | `0.2.0` | Editable (`C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`) |
| `rocketsim-cuda` | `0.1.8` | Local `cp314` CUDA wheel (`RocketSim\dist\`) |
| `torch` | `2.11.0+cu128` | PyTorch CUDA 12.8 (`cu128` index) |
| `rlgym` | `2.0.1` | Top-level installation package |
| `rlgym-api` | `2.0.0` | Core RLGym v2 interfaces (`rlgym.api`) |
| `pytest` | `9.2.0` | Test runner |
| `pip` | `26.3.1` | Package installer |
| `setuptools` | `78.1.0` | PEP 517/660 build backend |

Supporting transitive packages installed in `.venv`: `colorama 0.4.6`, `filelock 4.6.1`, `fsspec 2026.9.0`, `iniconfig 2.3.1`, `Jinja2 3.1.6`, `MarkupSafe 3.0.3`, `mpmath 1.3.0`, `networkx 3.7`, `packaging 26.4`, `pluggy 1.7.0`, `Pygments 2.21.0`, `sympy 1.14.0`, `typing_extensions 4.16.0`.

---

## Verification Commands

### 1. Package Import, Metadata & CUDA Availability Check

```powershell
C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.venv\Scripts\python.exe -c "import importlib.metadata as md, torch, rocketsim_cuda, rlgym, rlgym_cuda; from rocketsim_cuda import RocketSimBatchedEnv; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0)); print('rocketsim_cuda:', rocketsim_cuda.__version__, 'rlgym:', getattr(rlgym, '__version__', md.version('rlgym')), 'rlgym-api:', md.version('rlgym-api'), 'rlgym_cuda:', rlgym_cuda.__version__)"
```

Expected output confirms:
- `torch: 2.11.0+cu128 cuda: True device: NVIDIA GeForce RTX 5060`
- `rocketsim_cuda: 0.1.8 rlgym: 2.0.1 rlgym-api: 2.0.0 rlgym_cuda: 0.2.0`

### 2. Live GPU `RocketSimBatchedEnv` Smoke Test

```powershell
C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.venv\Scripts\pytest.exe -v C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\tests\test_env_smoke.py
```

All 4 tests in `tests/test_env_smoke.py` (`test_required_package_imports`, `test_cuda_availability`, `test_rocketsim_batched_env_live_gpu_smoke`, `test_rlgym_oracle_integrity`) pass with zero compilation and zero host-device copies.

### 3. Oracle Repository Integrity Check

```powershell
git -C C:\Users\Choosen\Documents\Estudo-Executor\RLGym-Original remote -v
git -C C:\Users\Choosen\Documents\Estudo-Executor\RLGym-Original status --porcelain
```

Expected: `origin` points to `https://github.com/lucas-emery/rocket-league-gym.git` (commit `2fc8d43`), and `git status --porcelain` is empty.
