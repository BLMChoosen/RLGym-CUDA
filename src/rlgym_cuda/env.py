"""Modular zero-copy GPU orchestrator mirroring ``rlgym.api.RLGym``."""

from __future__ import annotations

from typing import Any, Dict, Generic, List, Optional, Tuple, Union

import torch
from rocketsim_cuda import RocketSimBatchedEnv

from .api.contracts import (
    ActionParser,
    DoneCondition,
    ObsBuilder,
    Renderer,
    RewardFunction,
    SharedInfoProvider,
    StateMutator,
)
from .api.engine import BatchedTransitionEngine
from .api.state import BatchedState
from .api.typing import (
    ActionSpaceType,
    ActionType,
    AgentID,
    EngineActionType,
    ObsSpaceType,
    ObsType,
    RewardType,
)


def _needs_masked_reset(component: Any) -> bool:
    """Return True unless ``component`` is a known built-in whose masked reset is a no-op."""
    from .action_parsers.lookup_table_action import LookupTableAction
    from .done_conditions.all_condition import AllCondition
    from .done_conditions.any_condition import AnyCondition
    from .done_conditions.goal_condition import GoalCondition
    from .obs_builders.default_obs import DefaultObs
    from .reward_functions.clip_reward import ClipReward
    from .reward_functions.combined_reward import CombinedReward
    from .reward_functions.velocity_rewards import VelocityBallToGoalReward

    if "reset" in getattr(component, "__dict__", {}):
        return True

    comp_type = type(component)
    reset_fn = comp_type.reset

    if comp_type is DefaultObs:
        return reset_fn is not DefaultObs.reset
    if comp_type is LookupTableAction:
        return reset_fn is not LookupTableAction.reset
    if comp_type is GoalCondition:
        return reset_fn is not GoalCondition.reset
    if comp_type is VelocityBallToGoalReward:
        return reset_fn is not VelocityBallToGoalReward.reset
    if isinstance(component, CombinedReward):
        if reset_fn is not CombinedReward.reset:
            return True
        return any(_needs_masked_reset(fn) for fn in component.reward_fns)
    if isinstance(component, ClipReward):
        if reset_fn is not ClipReward.reset:
            return True
        return _needs_masked_reset(component.reward_fn)
    if isinstance(component, AnyCondition):
        if reset_fn is not AnyCondition.reset:
            return True
        return any(_needs_masked_reset(cond) for cond in component.conditions)
    if isinstance(component, AllCondition):
        if reset_fn is not AllCondition.reset:
            return True
        return any(_needs_masked_reset(cond) for cond in component.conditions)
    if isinstance(component, ActionParser):
        return reset_fn is not ActionParser.reset
    if isinstance(component, DoneCondition):
        return reset_fn is not DoneCondition.reset
    if isinstance(component, RewardFunction):
        return reset_fn is not RewardFunction.reset
    return True


class RLGymCudaEnv(
    Generic[AgentID, ObsType, ActionType, EngineActionType, RewardType, ObsSpaceType, ActionSpaceType]
):
    """Zero-copy GPU/CUDA modular RLGym v2 environment built on ``RocketSimBatchedEnv``."""

    def __init__(
        self,
        num_envs: int,
        team_size: int = 1,
        cars_per_env: Optional[int] = None,
        tick_skip: int = 8,
        obs_builder: Optional[ObsBuilder[Any, Any, BatchedState, Any]] = None,
        action_parser: Optional[ActionParser[Any, Any, Any, BatchedState, Any]] = None,
        reward_fn: Optional[RewardFunction[Any, BatchedState, Any]] = None,
        state_mutator: Optional[StateMutator[BatchedState]] = None,
        termination_cond: Optional[DoneCondition[Any, BatchedState]] = None,
        truncation_cond: Optional[DoneCondition[Any, BatchedState]] = None,
        shared_info_provider: Optional[SharedInfoProvider[Any, BatchedState]] = None,
        renderer: Optional[Renderer[BatchedState]] = None,
        auto_reset: bool = True,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        if cars_per_env is None:
            cars_per_env = 2 * team_size
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
        if team_size < 1:
            raise ValueError(f"team_size must be >= 1, got {team_size}.")
        if not (1 <= cars_per_env <= 8):
            raise ValueError(f"cars_per_env must be in [1, 8], got {cars_per_env}.")
        if tick_skip < 1:
            raise ValueError(f"tick_skip must be >= 1, got {tick_skip}.")

        self.transition_engine = BatchedTransitionEngine(
            num_envs=num_envs,
            cars_per_env=cars_per_env,
            team_size=team_size,
            tick_skip=tick_skip,
            device=device,
        )

        # Lazy-import default M2/M3 components so rlgym_cuda.env can be imported independently.
        if obs_builder is None:
            from .obs_builders.default_obs import DefaultObs

            obs_builder = DefaultObs(zero_padding=None, device=self.transition_engine.device)
        if action_parser is None:
            from .action_parsers.continuous_action import ContinuousAction

            action_parser = ContinuousAction(device=self.transition_engine.device)
        if reward_fn is None:
            from .reward_functions.goal_reward import GoalReward

            reward_fn = GoalReward()
        if state_mutator is None:
            from .state_mutators.kickoff_mutator import KickoffMutator

            state_mutator = KickoffMutator()
        if termination_cond is None:
            from .done_conditions.goal_condition import GoalCondition

            termination_cond = GoalCondition()
        if truncation_cond is None:
            from .done_conditions.timeout_condition import TimeoutCondition

            truncation_cond = TimeoutCondition(timeout_seconds=300.0)

        self.obs_builder = obs_builder
        self.action_parser = action_parser
        self.reward_fn = reward_fn
        self.state_mutator = state_mutator
        self.termination_cond = termination_cond
        self.truncation_cond = truncation_cond
        self.shared_info_provider = shared_info_provider
        self.renderer = renderer
        self.auto_reset = bool(auto_reset)

        state = self.transition_engine.state
        self.shared_info: Dict[str, Any] = (
            self.shared_info_provider.create({}) if self.shared_info_provider is not None else {}
        )
        if self.shared_info_provider is not None:
            self.shared_info = self.shared_info_provider.set_state(state, self.shared_info, env_mask=None)

        # Initialize components immediately so spaces and stateful conditions are valid before reset().
        self.obs_builder.reset(state, self.shared_info)
        self.action_parser.reset(state, self.shared_info)
        if self.termination_cond is not None:
            self.termination_cond.reset(state, self.shared_info)
        if self.truncation_cond is not None:
            self.truncation_cond.reset(state, self.shared_info)
        self.reward_fn.reset(state, self.shared_info)

        self._terminal_snapshots: Optional[Dict[str, torch.Tensor]] = None
        self._delta_snapshot: Optional[torch.Tensor] = None
        self._terminal_info_template: Optional[Dict[str, Any]] = None
        self._false_mask: torch.Tensor = torch.zeros(
            (self.num_envs,), dtype=torch.bool, device=state.device
        )
        if self.auto_reset:
            dev = state.device
            self._delta_snapshot = torch.empty(
                (5, self.num_envs, self.cars_per_env), dtype=torch.int64, device=dev
            )
            self._terminal_snapshots = {
                "is_goal": torch.empty_like(state.is_goal),
                "scoring_team": torch.empty_like(state.scoring_team),
                "is_out_of_bounds": torch.empty_like(state.is_out_of_bounds),
                "tick_count": torch.empty_like(state.tick_count),
                "ball": torch.empty((self.num_envs, 13), dtype=torch.float32, device=dev),
                "pad_is_active": torch.empty_like(state.pad_is_active),
                "pad_cooldown": torch.empty_like(state.pad_cooldown),
                "delta_touches": self._delta_snapshot[0],
                "delta_shots": self._delta_snapshot[1],
                "delta_saves": self._delta_snapshot[2],
                "delta_goals": self._delta_snapshot[3],
                "delta_assists": self._delta_snapshot[4],
                "done_mask": torch.empty((self.num_envs,), dtype=torch.bool, device=dev),
            }
            self._terminal_info_template = {
                "is_goal": self._terminal_snapshots["is_goal"],
                "scoring_team": self._terminal_snapshots["scoring_team"],
                "is_out_of_bounds": self._terminal_snapshots["is_out_of_bounds"],
                "tick_count": self._terminal_snapshots["tick_count"],
                "ball": self._terminal_snapshots["ball"],
                "pad_is_active": self._terminal_snapshots["pad_is_active"],
                "pad_cooldown": self._terminal_snapshots["pad_cooldown"],
                "delta_touches": self._terminal_snapshots["delta_touches"],
                "delta_shots": self._terminal_snapshots["delta_shots"],
                "delta_saves": self._terminal_snapshots["delta_saves"],
                "delta_goals": self._terminal_snapshots["delta_goals"],
                "delta_assists": self._terminal_snapshots["delta_assists"],
                "done_mask": self._terminal_snapshots["done_mask"],
                "total_touches": state.total_touches,
                "total_shots": state.total_shots,
                "total_saves": state.total_saves,
                "total_goals": state.total_goals,
                "total_assists": state.total_assists,
                "team_ids": state.team_ids,
            }

    @property
    def num_envs(self) -> int:
        return self.transition_engine.num_envs

    @property
    def cars_per_env(self) -> int:
        return self.transition_engine.cars_per_env

    @property
    def total_cars(self) -> int:
        return self.transition_engine.total_cars

    @property
    def device(self) -> torch.device:
        return self.transition_engine.device

    @property
    def agents(self) -> List[int]:
        return self.transition_engine.agents

    @property
    def state(self) -> BatchedState:
        return self.transition_engine.state

    @property
    def sim_env(self) -> Optional[RocketSimBatchedEnv]:
        return self.transition_engine.sim_env

    @property
    def observation_space(self) -> ObsSpaceType:
        return self.obs_builder.get_obs_space(0)

    @property
    def action_space(self) -> ActionSpaceType:
        return self.action_parser.get_action_space(0)

    @property
    def observation_spaces(self) -> Dict[int, ObsSpaceType]:
        return {agent: self.obs_builder.get_obs_space(agent) for agent in self.agents}

    @property
    def action_spaces(self) -> Dict[int, ActionSpaceType]:
        return {agent: self.action_parser.get_action_space(agent) for agent in self.agents}

    def _live_info(self, done_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        state = self.transition_engine.state
        info: Dict[str, Any] = {
            "ball": state.ball_obs,
            "tick_count": state.tick_count,
            "is_goal": state.is_goal,
            "scoring_team": state.scoring_team,
            "is_out_of_bounds": state.is_out_of_bounds,
            "pad_is_active": state.pad_is_active,
            "pad_cooldown": state.pad_cooldown,
            "boost": state.boost,
            "on_ground": state.on_ground,
            "has_flip": state.has_flip,
            "has_flipped": state.has_flipped,
            "is_demoed": state.is_demoed,
            "demo_respawn_timer": state.demo_respawn_timer,
            "is_supersonic": state.is_supersonic,
            "ball_touched": state.ball_touched,
            "ball_hit_is_valid": state.ball_hit_is_valid,
            "step_touches": state.step_touches,
            "step_shots": state.step_shots,
            "step_saves": state.step_saves,
            "step_goals": state.step_goals,
            "step_assists": state.step_assists,
            "delta_touches": state.delta_touches,
            "delta_shots": state.delta_shots,
            "delta_saves": state.delta_saves,
            "delta_goals": state.delta_goals,
            "delta_assists": state.delta_assists,
            "total_touches": state.total_touches,
            "total_shots": state.total_shots,
            "total_saves": state.total_saves,
            "total_goals": state.total_goals,
            "total_assists": state.total_assists,
            "team_ids": state.team_ids,
        }
        if done_mask is not None:
            info["done_mask"] = done_mask
        return info

    def _snapshot_terminal_info(self, state: BatchedState, done_mask: torch.Tensor) -> Dict[str, Any]:
        assert self._terminal_snapshots is not None
        assert self._terminal_info_template is not None
        snap = self._terminal_snapshots
        snap["is_goal"].copy_(state.is_goal)
        snap["scoring_team"].copy_(state.scoring_team)
        snap["is_out_of_bounds"].copy_(state.is_out_of_bounds)
        snap["tick_count"].copy_(state.tick_count)
        snap["ball"].copy_(state.ball_obs)
        snap["pad_is_active"].copy_(state.pad_is_active)
        snap["pad_cooldown"].copy_(state.pad_cooldown)
        if self._delta_snapshot is not None and state._deltas_buf is not None:
            self._delta_snapshot.copy_(state._deltas_buf)
        else:
            snap["delta_touches"].copy_(state.delta_touches)
            snap["delta_shots"].copy_(state.delta_shots)
            snap["delta_saves"].copy_(state.delta_saves)
            snap["delta_goals"].copy_(state.delta_goals)
            snap["delta_assists"].copy_(state.delta_assists)
        snap["done_mask"].copy_(done_mask)
        return self._terminal_info_template.copy()

    def _reset_components_masked(self, mask_bool: torch.Tensor) -> None:
        state = self.transition_engine.state
        if self.state_mutator.requires_custom_reset:
            self.state_mutator.apply(self.transition_engine, state, self.shared_info, env_mask=mask_bool)
        if self.shared_info_provider is not None:
            self.shared_info = self.shared_info_provider.set_state(state, self.shared_info, env_mask=mask_bool)
        if _needs_masked_reset(self.obs_builder):
            self.obs_builder.reset(state, self.shared_info, env_mask=mask_bool)
        if _needs_masked_reset(self.action_parser):
            self.action_parser.reset(state, self.shared_info, env_mask=mask_bool)
        if self.termination_cond is not None and _needs_masked_reset(self.termination_cond):
            self.termination_cond.reset(state, self.shared_info, env_mask=mask_bool)
        if self.truncation_cond is not None and _needs_masked_reset(self.truncation_cond):
            self.truncation_cond.reset(state, self.shared_info, env_mask=mask_bool)
        if _needs_masked_reset(self.reward_fn):
            self.reward_fn.reset(state, self.shared_info, env_mask=mask_bool)

    def _apply_masked_reset(self, mask_bool: torch.Tensor) -> BatchedState:
        state = self.transition_engine.reset_masked(mask_bool, self.shared_info)
        self._reset_components_masked(mask_bool)
        return state

    def reset(self) -> Tuple[ObsType, Dict[str, Any]]:
        """Reset all arenas and return initial GPU observations and live info."""
        if self.shared_info_provider is not None:
            self.shared_info = self.shared_info_provider.create(self.shared_info)
        state = self.transition_engine.reset(self.shared_info)
        if self.state_mutator.requires_custom_reset:
            self.state_mutator.apply(self.transition_engine, state, self.shared_info, env_mask=None)
        if self.shared_info_provider is not None:
            self.shared_info = self.shared_info_provider.set_state(state, self.shared_info, env_mask=None)
        self.obs_builder.reset(state, self.shared_info)
        self.action_parser.reset(state, self.shared_info)
        if self.termination_cond is not None:
            self.termination_cond.reset(state, self.shared_info)
        if self.truncation_cond is not None:
            self.truncation_cond.reset(state, self.shared_info)
        self.reward_fn.reset(state, self.shared_info)

        obs = self.obs_builder.build_obs(state, self.shared_info)
        return obs, self._live_info()

    def reset_masked(self, mask: torch.Tensor) -> Tuple[ObsType, Dict[str, Any]]:
        """Selectively reset arenas where ``mask`` is truthy and return observations and live info."""
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}.")
        if mask.device != self.device:
            raise ValueError(f"mask must be on {self.device}, got {mask.device}.")
        if mask.shape != (self.num_envs,):
            raise ValueError(f"mask must have shape ({self.num_envs},), got {tuple(mask.shape)}.")

        mask_bool = mask.to(dtype=torch.bool)
        state = self._apply_masked_reset(mask_bool)
        obs = self.obs_builder.build_obs(state, self.shared_info)
        return obs, self._live_info(done_mask=mask_bool)

    def step(
        self, actions: ActionType
    ) -> Tuple[ObsType, RewardType, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Step all arenas forward on GPU, compute rewards/dones, and optionally auto-reset."""
        engine_actions = self.action_parser.parse_actions(actions, self.state, self.shared_info)
        state = self.transition_engine.step(engine_actions, self.shared_info)
        if self.shared_info_provider is not None:
            self.shared_info = self.shared_info_provider.step(state, self.shared_info)

        terminated = (
            self.termination_cond.is_done(state, self.shared_info)
            if self.termination_cond is not None
            else self._false_mask
        )
        truncated = (
            self.truncation_cond.is_done(state, self.shared_info)
            if self.truncation_cond is not None
            else self._false_mask
        )
        reward = self.reward_fn.get_rewards(state, terminated, truncated, self.shared_info)
        done_mask = terminated | truncated

        if self.auto_reset:
            info = self._snapshot_terminal_info(state, done_mask)
            self._apply_masked_reset(done_mask)
            obs = self.obs_builder.build_obs(self.state, self.shared_info)
            return obs, reward, terminated, truncated, info

        obs = self.obs_builder.build_obs(state, self.shared_info)
        return obs, reward, terminated, truncated, self._live_info(done_mask=done_mask)

    def render(self) -> Any:
        """Render current state via the configured renderer."""
        if self.renderer is None:
            raise RuntimeError("No renderer configured")
        return self.renderer.render(self.state, self.shared_info)

    def close(self) -> None:
        """Release physics engine and renderer resources."""
        self.transition_engine.close()
        if self.renderer is not None:
            self.renderer.close()


__all__ = ["RLGymCudaEnv"]
