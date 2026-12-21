"""RLGym-CUDA: Zero-copy GPU/CUDA modular RLGym v2 environment.

``rlgym-cuda`` provides a pure Python + PyTorch modular Reinforcement Learning
environment built on top of ``rocketsim-cuda`` (``RocketSimBatchedEnv``). All
physics state views, observations, action parsing, rewards, done conditions,
state mutations, and selective episode resets (``reset_masked``) execute on
GPU tensors in VRAM with zero host-device transfers in the ``step()``/``reset()``
hot path.
"""

from . import common_values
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ActionParser",
    "AlignBallGoalReward",
    "AllCondition",
    "AnyCondition",
    "BatchedState",
    "BatchedTransitionEngine",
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
]
