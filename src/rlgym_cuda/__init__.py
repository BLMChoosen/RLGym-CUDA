"""RLGym-CUDA: Zero-copy GPU/CUDA modular RLGym v2 environment.

``rlgym-cuda`` provides a pure Python + PyTorch modular Reinforcement Learning
environment built on top of ``rocketsim-cuda`` (``RocketSimBatchedEnv``). All
physics state views, observations, action parsing, rewards, done conditions,
state mutations, and selective episode resets (``reset_masked``) execute on
GPU tensors in VRAM with zero host-device transfers in the ``step()``/``reset()``
hot path.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

from . import common_values

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .action_parsers import ContinuousAction, LookupTableAction, RepeatAction
    from .api import (
        ActionParser,
        BatchedState,
        BatchedTransitionEngine,
        DoneCondition,
        ObsBuilder,
        Renderer,
        RewardFunction,
        SharedInfoProvider,
        StateMutator,
        TransitionEngine,
    )
    from .compile_utils import is_triton_available, maybe_compile
    from .cuda_graph import CUDAGraphEnvWrapper
    from .done_conditions import (
        AllCondition,
        AnyCondition,
        GoalCondition,
        NoTouchTimeoutCondition,
        TimeoutCondition,
    )
    from .env import RLGymCudaEnv
    from .obs_builders import DefaultObs
    from .renderers import RocketSimVisRenderer
    from .reward_functions import (
        AlignBallGoalReward,
        ClipReward,
        CombinedReward,
        DemoReward,
        EventReward,
        FaceBallReward,
        GoalReward,
        SaveBoostReward,
        TouchReward,
        VelocityBallToGoalReward,
        VelocityPlayerToBallReward,
    )
    from .state_mutators import KickoffMutator, RandomStateMutator

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Core API contracts, state, engine, and env
    "ActionParser": (".api", "ActionParser"),
    "BatchedState": (".api", "BatchedState"),
    "BatchedTransitionEngine": (".api", "BatchedTransitionEngine"),
    "DoneCondition": (".api", "DoneCondition"),
    "ObsBuilder": (".api", "ObsBuilder"),
    "RLGymCudaEnv": (".env", "RLGymCudaEnv"),
    "Renderer": (".api", "Renderer"),
    "RewardFunction": (".api", "RewardFunction"),
    "SharedInfoProvider": (".api", "SharedInfoProvider"),
    "StateMutator": (".api", "StateMutator"),
    "TransitionEngine": (".api", "TransitionEngine"),
    # Action parsers
    "ContinuousAction": (".action_parsers", "ContinuousAction"),
    "LookupTableAction": (".action_parsers", "LookupTableAction"),
    "RepeatAction": (".action_parsers", "RepeatAction"),
    # Observation builders
    "DefaultObs": (".obs_builders", "DefaultObs"),
    # Reward functions
    "AlignBallGoalReward": (".reward_functions", "AlignBallGoalReward"),
    "ClipReward": (".reward_functions", "ClipReward"),
    "CombinedReward": (".reward_functions", "CombinedReward"),
    "DemoReward": (".reward_functions", "DemoReward"),
    "EventReward": (".reward_functions", "EventReward"),
    "FaceBallReward": (".reward_functions", "FaceBallReward"),
    "GoalReward": (".reward_functions", "GoalReward"),
    "SaveBoostReward": (".reward_functions", "SaveBoostReward"),
    "TouchReward": (".reward_functions", "TouchReward"),
    "VelocityBallToGoalReward": (".reward_functions", "VelocityBallToGoalReward"),
    "VelocityPlayerToBallReward": (".reward_functions", "VelocityPlayerToBallReward"),
    # State mutators
    "KickoffMutator": (".state_mutators", "KickoffMutator"),
    "RandomStateMutator": (".state_mutators", "RandomStateMutator"),
    # Done conditions
    "AllCondition": (".done_conditions", "AllCondition"),
    "AnyCondition": (".done_conditions", "AnyCondition"),
    "GoalCondition": (".done_conditions", "GoalCondition"),
    "NoTouchTimeoutCondition": (".done_conditions", "NoTouchTimeoutCondition"),
    "TimeoutCondition": (".done_conditions", "TimeoutCondition"),
    # Renderers
    "RocketSimVisRenderer": (".renderers", "RocketSimVisRenderer"),
    # Phase 3 CUDA Graph & torch.compile helpers
    "CUDAGraphEnvWrapper": (".cuda_graph", "CUDAGraphEnvWrapper"),
    "is_triton_available": (".compile_utils", "is_triton_available"),
    "maybe_compile": (".compile_utils", "maybe_compile"),
}

__all__ = [
    "__version__",
    "ActionParser",
    "AlignBallGoalReward",
    "AllCondition",
    "AnyCondition",
    "BatchedState",
    "BatchedTransitionEngine",
    "CUDAGraphEnvWrapper",
    "ClipReward",
    "CombinedReward",
    "ContinuousAction",
    "DefaultObs",
    "DemoReward",
    "DoneCondition",
    "EventReward",
    "FaceBallReward",
    "GoalCondition",
    "GoalReward",
    "KickoffMutator",
    "LookupTableAction",
    "NoTouchTimeoutCondition",
    "ObsBuilder",
    "RLGymCudaEnv",
    "RandomStateMutator",
    "Renderer",
    "RepeatAction",
    "RewardFunction",
    "RocketSimVisRenderer",
    "SaveBoostReward",
    "SharedInfoProvider",
    "StateMutator",
    "TimeoutCondition",
    "TouchReward",
    "TransitionEngine",
    "VelocityBallToGoalReward",
    "VelocityPlayerToBallReward",
    "common_values",
    "is_triton_available",
    "maybe_compile",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
