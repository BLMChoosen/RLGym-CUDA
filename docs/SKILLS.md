# Project-Scoped Skills Inventory

All 14 project-scoped skills are installed directly inside `RLGym-CUDA` under `.agents/skills/<skill-name>/SKILL.md` and tracked in [`skills-lock.json`](../skills-lock.json) (lockfile `version: 2`). Both `.agents/skills/` and `skills-lock.json` remain tracked by git (`.gitignore` does not exclude them) so agent workflows and skill provenance stay auditable.

---

## Domain Summary

| Domain | Count | Installed Skills |
| :--- | :---: | :--- |
| **Python** | 4 | `python-packaging`, `python-type-safety`, `python-testing-patterns`, `python-performance-optimization` |
| **PyTorch / GPU** | 3 | `pytorch-patterns`, `cuda-python`, `profile-model` |
| **Reinforcement Learning** | 2 | `stable-baselines3`, `pufferlib` |
| **Software Architecture** | 2 | `architecture-patterns`, `architecture-decision-records` |
| **Documentation** | 3 | `documentation`, `technical-documentation`, `document-public-apis` |

---

## Complete Skill Inventory

### 1. Python

| Skill | Upstream Source (`owner/repo@skill`) | Local Path | Concrete Purpose in `RLGym-CUDA` |
| :--- | :--- | :--- | :--- |
| `python-packaging` | `wshobson/agents@python-packaging` (`plugins/python-development/skills/python-packaging/SKILL.md`) | `.agents/skills/python-packaging/SKILL.md` | Structure `pyproject.toml`, PEP 621 metadata, `src/` layout, optional `[cuda]`/`[test]` extras, and PyPI-ready distribution. |
| `python-type-safety` | `wshobson/agents@python-type-safety` (`plugins/python-development/skills/python-type-safety/SKILL.md`) | `.agents/skills/python-type-safety/SKILL.md` | Preserve RLGym v2 `Generic[...]` type parameters (`AgentID`, `ObsType`, `ActionType`, `EngineActionType`, `RewardType`, `StateType`, `ObsSpaceType`, `ActionSpaceType`) and strict static typing (`mypy`/`pyright`). |
| `python-testing-patterns` | `wshobson/agents@python-testing-patterns` (`plugins/python-development/skills/python-testing-patterns/SKILL.md`) | `.agents/skills/python-testing-patterns/SKILL.md` | Design `pytest` fixtures, GPU/CUDA smoke tests, parametrized tensor-shape invariants, and parity assertions against `RLGym-Original`. |
| `python-performance-optimization` | `wshobson/agents@python-performance-optimization` (`plugins/python-development/skills/python-performance-optimization/SKILL.md`) | `.agents/skills/python-performance-optimization/SKILL.md` | Eliminate Python loop overhead, host-side allocations, and accidental CPU synchronizations in the step/reset hot path. |

### 2. PyTorch / GPU

| Skill | Upstream Source (`owner/repo@skill`) | Local Path | Concrete Purpose in `RLGym-CUDA` |
| :--- | :--- | :--- | :--- |
| `pytorch-patterns` | `affaan-m/ECC@pytorch-patterns` (`skills/pytorch-patterns/SKILL.md`) | `.agents/skills/pytorch-patterns/SKILL.md` | Idiomatic vectorized PyTorch tensor operations, device/dtype discipline, pre-allocated buffers, and reproducible GPU training pipelines. |
| `cuda-python` | `NVIDIA/skills@cuda-python` (`skills/cuda-python/SKILL.md`) | `.agents/skills/cuda-python/SKILL.md` | Stream synchronization, DLPack pointer/buffer interop (`cuda.core` / `cuda.bindings` / PyTorch CUDA streams) when coordinating with `SimContext.get_stream()`. |
| `profile-model` | `meta-pytorch/skills@profile-model` (`skills/profile-model/SKILL.md`) | `.agents/skills/profile-model/SKILL.md` | Analyze PyTorch profiler traces (`.json`/`.json.gz`) to detect GPU idle gaps, Python dispatch overhead, or unexpected `cudaMemcpy` calls in rollouts. |

### 3. Reinforcement Learning

| Skill | Upstream Source (`owner/repo@skill`) | Local Path | Concrete Purpose in `RLGym-CUDA` |
| :--- | :--- | :--- | :--- |
| `stable-baselines3` | `K-Dense-AI/scientific-agent-skills@stable-baselines3` (`skills/stable-baselines3/SKILL.md`) | `.agents/skills/stable-baselines3/SKILL.md` | Guide Gymnasium / vectorized `VecEnv` adapter ergonomics and PPO/policy rollout compatibility patterns. |
| `pufferlib` | `davila7/claude-code-templates@pufferlib` (`cli-tool/components/skills/scientific/pufferlib/SKILL.md`) | `.agents/skills/pufferlib/SKILL.md` | Guide high-throughput vectorized multi-agent environment design (`PufferEnv`-style contiguous GPU buffers, zero-copy rollouts, and PPO integration). |

### 4. Software Architecture

| Skill | Upstream Source (`owner/repo@skill`) | Local Path | Concrete Purpose in `RLGym-CUDA` |
| :--- | :--- | :--- | :--- |
| `architecture-patterns` | `wshobson/agents@architecture-patterns` (`plugins/backend-development/skills/architecture-patterns/SKILL.md`) | `.agents/skills/architecture-patterns/SKILL.md` | Enforce clean boundaries between the pure `rlgym.api` contracts, batched tensor adapters, and `RocketSimBatchedEnv` backend. |
| `architecture-decision-records` | `wshobson/agents@architecture-decision-records` (`plugins/documentation-generation/skills/architecture-decision-records/SKILL.md`) | `.agents/skills/architecture-decision-records/SKILL.md` | Record key design trade-offs (e.g., Batched SoA tensor `StateType` vs per-arena `GameState`, optional CPU fallback for `Renderer`). |

### 5. Documentation

| Skill | Upstream Source (`owner/repo@skill`) | Local Path | Concrete Purpose in `RLGym-CUDA` |
| :--- | :--- | :--- | :--- |
| `documentation` | `anthropics/knowledge-work-plugins@documentation` (`engineering/skills/documentation/SKILL.md`) | `.agents/skills/documentation/SKILL.md` | Structure project README, onboarding guides, architecture docs, and operational runbooks. |
| `technical-documentation` | `wondelai/skills@technical-documentation` (`technical-documentation/SKILL.md`) | `.agents/skills/technical-documentation/SKILL.md` | Apply Google Developer Documentation Style principles—verify every fact against code, use clear procedures and tables. |
| `document-public-apis` | `pytorch/pytorch@document-public-apis` (`.agents/skills/document-public-apis/SKILL.md`) | `.agents/skills/document-public-apis/SKILL.md` | Maintain accurate docstring coverage and Sphinx/autodoc conventions when documenting public Python/PyTorch APIs. |

---

## Verification Command

```powershell
Get-ChildItem C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.agents\skills -Filter SKILL.md -Recurse | Select-Object FullName, Length
```

All 14 `SKILL.md` files exist on disk and match [`skills-lock.json`](../skills-lock.json) 1:1.
