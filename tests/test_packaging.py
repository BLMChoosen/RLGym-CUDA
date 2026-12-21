"""CPU-safe packaging, metadata, export-parity, and CI workflow tests.

This test module must execute cleanly on CPU-only runners with only core
dependencies installed (``rlgym-api`` + ``pytest``) and must NEVER import
``torch`` or ``rocketsim_cuda``.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "rlgym_cuda"

EXPECTED_LEGACY_EXPORTS: Tuple[str, ...] = (
    "__version__",
    "RLGymCudaEnv",
    "BatchedState",
    "BatchedTransitionEngine",
    "ObsBuilder",
    "RewardFunction",
    "ActionParser",
    "StateMutator",
    "DoneCondition",
    "SharedInfoProvider",
    "Renderer",
    "TransitionEngine",
    "ContinuousAction",
    "LookupTableAction",
    "RepeatAction",
    "DefaultObs",
    "CombinedReward",
    "TouchReward",
    "GoalReward",
    "EventReward",
    "VelocityBallToGoalReward",
    "VelocityPlayerToBallReward",
    "AlignBallGoalReward",
    "SaveBoostReward",
    "DemoReward",
    "FaceBallReward",
    "ClipReward",
    "KickoffMutator",
    "RandomStateMutator",
    "GoalCondition",
    "TimeoutCondition",
    "NoTouchTimeoutCondition",
    "AnyCondition",
    "AllCondition",
    "RocketSimVisRenderer",
    "common_values",
)

EXPECTED_PHASE3_EXPORTS: Tuple[str, ...] = (
    "CUDAGraphEnvWrapper",
    "is_triton_available",
    "maybe_compile",
)

EXPECTED_ALL_EXPORTS: Tuple[str, ...] = EXPECTED_LEGACY_EXPORTS + EXPECTED_PHASE3_EXPORTS

EXPECTED_GPU_TEST_FILES: Tuple[str, ...] = (
    "test_env_smoke.py",
    "test_env_integration.py",
    "test_obs_builder.py",
    "test_rewards_and_dones.py",
    "test_action_parsers.py",
    "test_phase2_catalog.py",
    "test_rocketsimvis_renderer.py",
    "test_train_ppo_smoke.py",
    "test_phase3_optimizations.py",
    "test_train_ppo_checkpoint.py",
    "test_phase3_acceptance.py",
    "test_phase3_regressions.py",
)


def _load_toml(path: Path) -> Dict[str, Any]:
    """Load TOML using stdlib tomllib (3.11+) with Python 3.10 fallback."""
    for mod_name in ("tomllib", "tomli", "pip._vendor.tomli"):
        try:
            mod = importlib.import_module(mod_name)
            with path.open("rb") as f:
                data = mod.load(f)
            assert isinstance(data, dict)
            return data
        except ModuleNotFoundError:
            continue
    raise RuntimeError("No TOML parser available (expected tomllib, tomli, or pip._vendor.tomli).")


def _parse_module_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _extract_top_level_assign(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                return ast.literal_eval(node.value)
    raise AssertionError(f"Top-level assignment {name!r} not found.")


def test_pyproject_metadata_and_optional_cuda_dependencies() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = _load_toml(pyproject_path)

    build_sys = data["build-system"]
    assert build_sys["build-backend"] == "setuptools.build_meta"

    proj = data["project"]
    assert proj["name"] == "rlgym-cuda"
    assert proj["version"] == "0.2.0"
    assert proj["readme"] == "README.md"
    assert proj["license"] == {"file": "LICENSE"}
    assert proj["requires-python"] == ">=3.10"
    assert len(proj["description"].strip()) > 10
    assert proj["authors"]
    assert proj["classifiers"]
    assert "License :: OSI Approved :: MIT License" in proj["classifiers"]
    assert "Environment :: GPU :: NVIDIA CUDA" in proj["classifiers"]

    deps: List[str] = proj["dependencies"]
    assert deps == ["rlgym-api>=2.0.0"]
    assert all("torch" not in d.lower() for d in deps)
    assert all("rocketsim" not in d.lower() for d in deps)

    opt_deps: Dict[str, List[str]] = proj["optional-dependencies"]
    assert "cuda" in opt_deps
    assert "torch>=2.0" in opt_deps["cuda"]
    assert "rocketsim-cuda>=0.1.10" in opt_deps["cuda"]
    assert "test" in opt_deps
    assert any(d.startswith("pytest") for d in opt_deps["test"])

    urls = proj["urls"]
    for key in ("Homepage", "Repository", "Issues"):
        assert key in urls and urls[key].startswith("https://")

    pkg_find = data["tool"]["setuptools"]["packages"]["find"]
    assert pkg_find["where"] == ["src"]


def test_init_version_and_all_exports_ast_and_runtime() -> None:
    init_path = SRC_ROOT / "__init__.py"
    assert init_path.is_file()
    tree = _parse_module_ast(init_path)

    ast_version = _extract_top_level_assign(tree, "__version__")
    ast_all = _extract_top_level_assign(tree, "__all__")
    lazy_exports: Dict[str, Tuple[str, str]] = _extract_top_level_assign(tree, "_LAZY_EXPORTS")

    assert ast_version == "0.2.0"
    assert len(ast_all) == len(set(ast_all)), "Duplicate entries in rlgym_cuda.__all__"
    assert set(ast_all) == set(EXPECTED_ALL_EXPORTS)
    assert len(ast_all) == len(EXPECTED_ALL_EXPORTS)

    # Every lazy export key matches __all__ minus eagerly bound names
    assert set(lazy_exports.keys()) == set(ast_all) - {"__version__", "common_values"}

    # Verify each lazy export target resolves to an actual symbol in the package AST
    for export_name, (rel_mod, attr_name) in lazy_exports.items():
        assert rel_mod.startswith(".")
        mod_rel_path = rel_mod.lstrip(".").replace(".", "/")
        candidate_file = SRC_ROOT / f"{mod_rel_path}.py"
        candidate_pkg_init = SRC_ROOT / mod_rel_path / "__init__.py"
        target_path = candidate_file if candidate_file.is_file() else candidate_pkg_init
        assert target_path.is_file(), f"Missing target module for {export_name!r}: {rel_mod!r}"

        mod_tree = _parse_module_ast(target_path)
        mod_all = _extract_top_level_assign(mod_tree, "__all__")
        assert attr_name in mod_all, f"{attr_name!r} missing from {target_path} __all__"

    # Verify runtime import of top-level package succeeds on CPU-only (no torch/rocketsim_cuda)
    import rlgym_cuda

    assert rlgym_cuda.__version__ == "0.2.0"
    assert set(rlgym_cuda.__all__) == set(EXPECTED_ALL_EXPORTS)
    assert "RLGymCudaEnv" in dir(rlgym_cuda)
    assert "CUDAGraphEnvWrapper" in dir(rlgym_cuda)


def test_pure_python_submodules_and_ast_syntax() -> None:
    # common_values is strictly pure-Python and must import cleanly without CUDA or torch
    import rlgym_cuda.common_values as cv

    assert cv.NUM_ACTIONS == 8
    assert cv.BLUE_TEAM == 0
    assert cv.ORANGE_TEAM == 1
    assert cv.MAX_BOOST_PADS == 34
    assert len(cv.BOOST_LOCATIONS) == 34
    assert len(cv.BLUE_TO_RLGYM_PAD_ORDER) == 34
    assert len(cv.ORANGE_TO_RLGYM_PAD_ORDER) == 34

    # Validate syntax of every source file in src/rlgym_cuda without importing GPU deps
    py_files = sorted(SRC_ROOT.rglob("*.py"))
    assert len(py_files) >= 25
    for py_file in py_files:
        _parse_module_ast(py_file)

    # Validate rlgym_cuda.api.typing exports via AST (module imports torch at runtime)
    typing_tree = _parse_module_ast(SRC_ROOT / "api" / "typing.py")
    typing_all: Set[str] = set(_extract_top_level_assign(typing_tree, "__all__"))
    assert {
        "ActionSpaceType",
        "ActionType",
        "AgentID",
        "EngineActionType",
        "ObsSpaceType",
        "ObsType",
        "RewardType",
        "SharedInfo",
        "SpaceType",
        "StateType",
        "Tensor",
    }.issubset(typing_all)


def test_ci_workflow_structure_and_gpu_documentation() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    text = ci_path.read_text(encoding="utf-8")

    # Basic structural YAML sanity checks (no external pyyaml dependency required)
    assert "\t" not in text, "YAML must not contain tab characters"
    lines = text.splitlines()
    assert any(line.strip().startswith("on:") for line in lines)
    assert any(line.strip() == "jobs:" for line in lines)
    assert "push:" in text and "pull_request:" in text
    assert "  package:" in text
    assert "  cpu-tests:" in text
    assert "ubuntu-latest" in text
    assert "python -m build" in text
    assert "twine check dist/*" in text
    assert "pytest -v tests/test_packaging.py" in text

    for gpu_test in EXPECTED_GPU_TEST_FILES:
        assert gpu_test in text, f"CI workflow should document GPU test file {gpu_test}"
    assert "RLGym-Original" in text


def test_release_documentation_files_present() -> None:
    license_path = REPO_ROOT / "LICENSE"
    readme_path = REPO_ROOT / "README.md"
    usage_path = REPO_ROOT / "docs" / "USAGE.md"
    benchmarks_path = REPO_ROOT / "docs" / "BENCHMARKS.md"

    for path in (license_path, readme_path, usage_path, benchmarks_path):
        assert path.is_file(), f"Missing release documentation file: {path}"

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "0.2.0" in readme_text
    assert "CUDAGraphEnvWrapper" in readme_text
    assert "docs/USAGE.md" in readme_text
    assert "docs/BENCHMARKS.md" in readme_text

    usage_text = usage_path.read_text(encoding="utf-8")
    assert "RLGymCudaEnv" in usage_text
    assert "CUDAGraphEnvWrapper" in usage_text
    assert "RocketSimVisRenderer" in usage_text
    assert "--save-checkpoint" in usage_text
    assert "--resume" in usage_text

    benchmarks_text = benchmarks_path.read_text(encoding="utf-8")
    assert "5,079,856" in benchmarks_text
    assert "2,530,995" in benchmarks_text
    assert "20,971,520" in benchmarks_text
