---
description: Antigravity / Gemini workspace rules for RLGym-CUDA (pure Python + PyTorch zero-copy GPU wrapper over rocketsim-cuda).
---

# GEMINI.md — RLGym-CUDA

Workspace-level rules for **Google Antigravity** operating in `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA`.

## Relationship to `AGENTS.md`

Follow all architectural invariants, sibling oracle rules, dependency constraints, and verification commands defined in [AGENTS.md](AGENTS.md). This file adds Antigravity-specific workflow rules without duplicating `AGENTS.md`.

## Antigravity Workflow Rules

1. **Shell environment:** Use Windows PowerShell 5.1 syntax (do not use `&&`, `||`, or POSIX-only commands like `grep`/`head`/`tail`/`rm -rf`). Use `;` and check `$LASTEXITCODE` / `$?`.
2. **Use project-scoped skills progressively:** Load the relevant `SKILL.md` under `.agents/skills/` before implementing work in that domain (see [docs/SKILLS.md](docs/SKILLS.md)):
   - Packaging / `pyproject.toml`: `.agents/skills/python-packaging/SKILL.md`
   - Generic typing / `rlgym.api` contracts: `.agents/skills/python-type-safety/SKILL.md`
   - PyTorch tensors / GPU pipelines: `.agents/skills/pytorch-patterns/SKILL.md`, `.agents/skills/cuda-python/SKILL.md`
   - Performance / profiling: `.agents/skills/python-performance-optimization/SKILL.md`, `.agents/skills/profile-model/SKILL.md`
   - Vectorized RL design: `.agents/skills/pufferlib/SKILL.md`, `.agents/skills/stable-baselines3/SKILL.md`
   - Architecture & ADRs: `.agents/skills/architecture-patterns/SKILL.md`, `.agents/skills/architecture-decision-records/SKILL.md`
   - Testing & docs: `.agents/skills/python-testing-patterns/SKILL.md`, `.agents/skills/documentation/SKILL.md`, `.agents/skills/technical-documentation/SKILL.md`, `.agents/skills/document-public-apis/SKILL.md`
3. **Preserve `skills-lock.json` and `.agents/skills/`:** Never gitignore, overwrite, or delete installed skills without updating both `skills-lock.json` and `docs/SKILLS.md`.
4. **Verify against disk before citing APIs:** Before documenting or coding against `RLGym-Original` (`rlgym/api/`, `rlgym/rocket_league/`) or `RocketSim` (`python/rocketsim_cuda/gym_env.py`), read the actual source file or consult [docs/ARCHITECTURE_MAPPING.md](docs/ARCHITECTURE_MAPPING.md).
5. **Respect read-only boundaries:** Do not edit files in `..\RLGym-Original` or `..\RocketSim` when working on `RLGym-CUDA`.
6. **Zero-copy & no-CUDA-build discipline:** Keep implementations pure Python + PyTorch on `cuda:0`. Verify with `.\.venv\Scripts\pytest.exe -v tests/test_env_smoke.py` (never CPU-only fallback claims or skipped CUDA checks).

## Quick Reference Index

- Setup & pinned versions: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)
- Verified RLGym v2 ↔ `RocketSimBatchedEnv` mapping: [docs/ARCHITECTURE_MAPPING.md](docs/ARCHITECTURE_MAPPING.md)
- Installed skills inventory: [docs/SKILLS.md](docs/SKILLS.md)
- Project overview & quick start: [README.md](README.md)
