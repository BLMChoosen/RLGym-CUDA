# Architecture & Verified Symbol Mapping: RLGym v2 ↔ RocketSim-CUDA

This document provides a code-verified technical mapping between:
1. **RLGym v2's modular interfaces** in `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-Original` (git commit `2fc8d43`, remote `https://github.com/lucas-emery/rocket-league-gym.git`).
2. **`RocketSimBatchedEnv` zero-copy GPU VRAM APIs** in `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim\python\rocketsim_cuda\gym_env.py` (backed by `SimContext` in `RocketSim/src/bindings/nanobind_module.cpp`, commit `423964db`).
3. **The GPU-native adapter strategy** for implementing `RLGym-CUDA` in pure Python + PyTorch on `cuda:0` without CPU/NumPy per-arena overhead or CUDA recompilation.

Every class, generic parameter, method signature, tensor shape, dtype, and `get_info()` key below has been verified directly against the files on disk and live execution in `.venv`.

---

## 1. RLGym v2 Modular Architecture (`RLGym-Original`)

### 1.1 Generic Type Variables (`rlgym/api/typing.py`)

`RLGym-Original/rlgym/api/typing.py` defines 8 `TypeVar`s that parameterize the entire modular pipeline:

```python
AgentID = TypeVar("AgentID")
ObsType = TypeVar("ObsType")
ActionType = TypeVar("ActionType")
EngineActionType = TypeVar("EngineActionType")
RewardType = TypeVar("RewardType")
StateType = TypeVar("StateType")
ObsSpaceType = TypeVar("ObsSpaceType")
ActionSpaceType = TypeVar("ActionSpaceType")
```

### 1.2 Orchestrator Class: `RLGym` (`rlgym/api/rlgym.py`)

```python
class RLGym(Generic[AgentID, ObsType, ActionType, EngineActionType, RewardType, StateType, ObsSpaceType, ActionSpaceType]):
    def __init__(
        self,
        state_mutator: StateMutator[StateType],
        obs_builder: ObsBuilder[AgentID, ObsType, StateType, ObsSpaceType],
        action_parser: ActionParser[AgentID, ActionType, EngineActionType, StateType, ActionSpaceType],
        reward_fn: RewardFunction[AgentID, StateType, RewardType],
        transition_engine: TransitionEngine[AgentID, StateType, EngineActionType],
        termination_cond: Optional[DoneCondition[AgentID, StateType]] = None,
        truncation_cond: Optional[DoneCondition[AgentID, StateType]] = None,
        shared_info_provider: Optional[SharedInfoProvider[AgentID, StateType]] = None,
        renderer: Optional[Renderer[StateType]] = None,
    ): ...
```

Key properties and lifecycle methods on `RLGym`:
- Properties: `agents -> List[AgentID]`, `action_spaces -> Dict[AgentID, ActionSpaceType]`, `observation_spaces -> Dict[AgentID, ObsSpaceType]`, `state -> StateType`.
- Methods:
  - `action_space(agent: AgentID) -> ActionSpaceType`
  - `observation_space(agent: AgentID) -> ObsSpaceType`
  - `set_state(desired_state: StateType) -> Dict[AgentID, ObsType]`
  - `reset() -> Dict[AgentID, ObsType]`: creates base state via `transition_engine.create_base_state()`, mutates via `state_mutator.apply(desired_state, self.shared_info)`, commits via `transition_engine.set_state(desired_state, self.shared_info)`, resets `shared_info_provider`, `obs_builder`, `action_parser`, `termination_cond`, `truncation_cond`, and `reward_fn`, then returns `obs_builder.build_obs(agents, state, self.shared_info)`.
  - `step(actions: Dict[AgentID, ActionType]) -> Tuple[Dict[AgentID, ObsType], Dict[AgentID, RewardType], Dict[AgentID, bool], Dict[AgentID, bool]]`: parses actions (`action_parser.parse_actions`), steps engine (`transition_engine.step`), updates `shared_info_provider.step`, builds obs (`obs_builder.build_obs`), evaluates `termination_cond.is_done` and `truncation_cond.is_done`, and computes `reward_fn.get_rewards`.
  - `render() -> Any`
  - `close() -> None`

### 1.3 Modular Config Interfaces (`rlgym/api/config/`)

| Interface | File Path (`RLGym-Original/rlgym/api/config/`) | Generic Signature | Abstract Methods / Properties |
| :--- | :--- | :--- | :--- |
| **`TransitionEngine`** | `transition_engine.py` | `Generic[AgentID, StateType, EngineActionType]` | Properties: `agents -> List[AgentID]`, `max_num_agents -> int`, `state -> StateType`, `config -> Dict[str, Any]` (getter/setter). Methods: `step(actions, shared_info) -> StateType`, `create_base_state() -> StateType`, `set_state(desired_state, shared_info) -> StateType`, `close() -> None`. |
| **`SharedInfoProvider`** | `shared_info_provider.py` | `Generic[AgentID, StateType]` | `create(shared_info) -> Dict[str, Any]`, `set_state(agents, initial_state, shared_info) -> Dict[str, Any]`, `step(agents, state, shared_info) -> Dict[str, Any]`. |
| **`StateMutator`** | `state_mutator.py` | `Generic[StateType]` | `apply(state: StateType, shared_info: Dict[str, Any]) -> None`. |
| **`ObsBuilder`** | `obs_builder.py` | `Generic[AgentID, ObsType, StateType, ObsSpaceType]` | `get_obs_space(agent) -> ObsSpaceType`, `reset(agents, initial_state, shared_info) -> None`, `build_obs(agents, state, shared_info) -> Dict[AgentID, ObsType]`. |
| **`ActionParser`** | `action_parser.py` | `Generic[AgentID, ActionType, EngineActionType, StateType, ActionSpaceType]` | `get_action_space(agent) -> ActionSpaceType`, `reset(agents, initial_state, shared_info) -> None`, `parse_actions(actions, state, shared_info) -> Dict[AgentID, EngineActionType]`. |
| **`DoneCondition`** | `done_condition.py` | `Generic[AgentID, StateType]` | `reset(agents, initial_state, shared_info) -> None`, `is_done(agents, state, shared_info) -> Dict[AgentID, bool]`. |
| **`RewardFunction`** | `reward_function.py` | `Generic[AgentID, StateType, RewardType]` | `reset(agents, initial_state, shared_info) -> None`, `get_rewards(agents, state, is_terminated, is_truncated, shared_info) -> Dict[AgentID, RewardType]`. |
| **`Renderer`** | `renderer.py` | `Generic[StateType]` | `render(state: StateType, shared_info: Dict[str, Any]) -> Any`, `close()`. |

### 1.4 Why `RLGym-Original` Rocket League Defaults Are CPU-Bound

In `RLGym-Original/rlgym/rocket_league/`:
- `sim/rocketsim_engine.py` (`RocketSimEngine(TransitionEngine[AgentID, GameState, np.ndarray])`) wraps a **single** CPU `RocketSim.Arena` instance and builds a Python `GameState` (`api/game_state.py`) with a `Dict[AgentID, Car[AgentID]]`, per-car `PhysicsObject`s (`api/physics_object.py`), and `np.ndarray` arrays every step.
- `obs_builders/default_obs.py` (`DefaultObs`), `reward_functions/goal_reward.py` (`GoalReward`), `done_conditions/goal_condition.py` (`GoalCondition`), `action_parsers/lookup_table_action.py` (`LookupTableAction`), `action_parsers/repeat_action.py` (`RepeatAction`), and `state_mutators/kickoff_mutator.py` (`KickoffMutator`) all iterate over Python `agents` dicts and NumPy arrays for one arena at a time.

---

## 2. `RocketSimBatchedEnv` Zero-Copy GPU APIs (`RocketSim/python/rocketsim_cuda/gym_env.py`)

`RocketSim/python/rocketsim_cuda/__init__.py` exports:
- `RocketSimBatchedEnv` (and alias `RocketSimEnv = RocketSimBatchedEnv`)
- `BallPredTracker`
- `GameEventTracker`
- `SimContext`, `GpuTensorView`, `GpuEvent`, `Event`, `GameEventTrackerConfig`, `is_ball_probably_going_in`, `zeros`, `get_vram_info`, `TICK_RATE`, `DELTA_TIME`

When `use_torch=True` and `torch.cuda.is_available()` is `True`, `RocketSimBatchedEnv._wrap(view)` converts every native `GpuTensorView` into a PyTorch CUDA tensor via `torch.from_dlpack(view)` on `cuda:0` with **zero host-device memory copies**.

### 2.1 `RocketSimBatchedEnv` Constructor & Core Lifecycle

```python
RocketSimBatchedEnv(
    num_envs: int,
    cars_per_env: int = 1,
    team_size: int = 1,
    tick_skip: int = 1,
    use_torch: bool = True,
)
```

Attributes: `num_envs`, `cars_per_env`, `team_size`, `tick_skip`, `total_cars = num_envs * cars_per_env`, `use_torch`, `sim: SimContext`.

Lifecycle methods:
- `step(actions: Optional[Any] = None) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]`
  - Loops `self.tick_skip` times calling `self.sim.step_actions(actions)` (if `actions` is provided) or `self.sim.step(0)`.
  - `actions` shape: `[total_cars, 8]`, `float32` on `cuda:0`, columns: `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`.
  - Returns `(obs, rewards, terminated, truncated, info)` where `obs = self.get_car_observations()`, `rewards = self.get_rewards()`, `terminated = self.get_terminated()`, `truncated = self.get_truncated()`, `info = self.get_info()`.
- `reset(env_ids: Optional[Any] = None, return_info: bool = False) -> Union[Any, Tuple[Any, Dict[str, Any]]]`
  - Calls `self.sim.reset_to_default()` when `env_ids is None`, else `self.sim.reset_batch(env_ids)`.
  - Returns `obs` or `(obs, self.get_info())`.
- `reset_masked(mask: Any) -> Any`
  - Calls `self.sim.reset_masked(mask)` using a GPU `uint8`/boolean mask (`[num_envs]`), returning `self.get_car_observations()`.
- `close()`
  - Clears cached `GpuTensorView` references and sets `self.sim = None`.

### 2.2 State Observation Views, Telemetry Getters, and `get_info()` Keys

Every tensor below resides in GPU VRAM on `cuda:0` (verified live against `RocketSimBatchedEnv` on `torch 2.11.0+cu128` + `rocketsim-cuda 0.1.8` and `nanobind_module.cpp`):

| Method / Property | `get_info()` Key | Shape | Dtype | Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `get_car_observations()` / `observations["cars"]` | *(returned as `obs`)* | `[num_envs, cars_per_env, 14]` | `float32` | Car rigid body + boost (strided `[cars_per_env, 1, car_pitch_floats]`). Columns `0..13`: `pos(x,y,z)`, `vel(x,y,z)`, `quat(w,x,y,z)`, `ang_vel(x,y,z)`, `boost`. |
| `get_ball_observations()` / `observations["ball"]` | `"ball"` | `[num_envs, 13]` | `float32` | Ball rigid body (strided `[1, ball_pitch_floats]`). Columns `0..12`: `pos(x,y,z)`, `vel(x,y,z)`, `quat(w,x,y,z)`, `ang_vel(x,y,z)`. |
| `get_rewards()` | — | `[num_envs, cars_per_env]` | `float32` | Engine-side reward buffer. |
| `get_terminated()` | — | `[num_envs]` | `uint8` | Engine-side termination flags. |
| `get_truncated()` | — | `[num_envs]` | `uint8` | Engine-side truncation flags. |
| `get_is_goal()` | `"is_goal"` | `[num_envs]` | `uint8` | Goal scored flag per arena. |
| `get_scoring_team()` | `"scoring_team"` | `[num_envs]` | `uint8` | Scoring team index per arena. |
| `get_is_out_of_bounds()` | `"is_out_of_bounds"` | `[num_envs]` | `uint8` | Out-of-bounds flag per arena. |
| `get_tick_count()` | `"tick_count"` | `[num_envs]` | `uint32` | Episode physics tick count per arena. |
| `get_pad_is_active()` | `"pad_is_active"` | `[num_envs, 34]` | `uint8` | Active flags for all 34 Soccar boost pads (`0..5` big, `6..33` small). |
| `get_pad_cooldown()` | `"pad_cooldown"` | `[num_envs, 34]` | `float32` | Remaining cooldown timers (s) for all 34 boost pads. |
| `get_ball_hit_is_valid()` | `"ball_hit_is_valid"` | `[num_envs, cars_per_env]` | `uint8` | Valid ball-hit info flag per car. |
| `get_ball_touched()` | `"ball_touched"` | `[num_envs, cars_per_env]` | `uint8` | Car touched the ball flag. |
| `get_is_supersonic()` | `"is_supersonic"` | `[num_envs, cars_per_env]` | `uint8` | Supersonic state flag per car. |
| `get_is_demoed()` | `"is_demoed"` | `[num_envs, cars_per_env]` | `uint8` | Demolished state flag per car. |
| `get_demo_respawn_timer()` | `"demo_respawn_timer"` | `[num_envs, cars_per_env]` | `float32` | Remaining respawn timer (s) per car. |
| `get_has_flipped()` / `get_has_flip()` | `"has_flipped"` / `"has_flip"` | `[num_envs, cars_per_env]` | `uint8` | Exposes `CarStateSoA.has_flipped` (see semantic note in §3.2). |
| `get_boost()` | `"boost"` | `[num_envs, cars_per_env]` | `float32` | Car boost amount `[0, 100]`. |
| `get_is_on_ground()` / `get_on_ground()` | `"on_ground"` | `[num_envs, cars_per_env]` | `uint8` | Car ground contact flag (`is_on_ground`). |

> Note: `RocketSimBatchedEnv.observations` property returns `{"cars": self.get_car_observations(), "ball": self.get_ball_observations()}`.

### 2.3 Game Event Trackers (`GameEventTracker` & `RocketSimBatchedEnv` Methods)

`RocketSimBatchedEnv` exposes per-step (`uint8`) and cumulative (`uint32`) event counters in GPU VRAM, all included in `get_info()` and `get_game_events()`:

| Method | `get_info()` / `get_game_events()` Key | Shape | Dtype |
| :--- | :--- | :--- | :--- |
| `get_step_touches()` | `"step_touches"` | `[num_envs, cars_per_env]` | `uint8` |
| `get_step_shots()` | `"step_shots"` | `[num_envs, cars_per_env]` | `uint8` |
| `get_step_saves()` | `"step_saves"` | `[num_envs, cars_per_env]` | `uint8` |
| `get_step_goals()` | `"step_goals"` | `[num_envs, cars_per_env]` | `uint8` |
| `get_step_assists()` | `"step_assists"` | `[num_envs, cars_per_env]` | `uint8` |
| `get_total_touches()` | `"total_touches"` | `[num_envs, cars_per_env]` | `uint32` |
| `get_total_shots()` | `"total_shots"` | `[num_envs, cars_per_env]` | `uint32` |
| `get_total_saves()` | `"total_saves"` | `[num_envs, cars_per_env]` | `uint32` |
| `get_total_goals()` | `"total_goals"` | `[num_envs, cars_per_env]` | `uint32` |
| `get_total_assists()` | `"total_assists"` | `[num_envs, cars_per_env]` | `uint32` |
| `get_ball_shot()` | — | `[num_envs]` | `uint8` |
| `get_ball_shot_goal_team()` | — | `[num_envs]` | `uint8` |
| `get_game_events()` | *(returns dict of the 10 keys above)* | — | — |
| `reset_game_events(env_idx: int = -1)` | — | — | Resets event tracker (`-1` = all arenas). |

Standalone `GameEventTracker(sim_or_env=None, env=None, config=None)` additionally wraps `set_shot_callback`, `set_goal_callback`, `set_save_callback`, `update(delta_time=1.0/120.0, delta_ticks=1)`, `reset_persistent_info(env_idx=-1)`, `get_step_events()`, and `get_totals()`.

### 2.4 Ball Prediction & GPU State Mutators

- **Goal Prediction:**
  `is_ball_probably_going_in(max_time: float = 2.0, extra_margin: float = 0.0) -> Tuple[Any, Any]`
  Returns `(is_going_in: uint8[num_envs], goal_team: int32[num_envs])` on `cuda:0`.
- **Trajectory Prediction:**
  `predict_ball_trajectory(num_ticks: int = 120, initial_ball_state: Optional[Any] = None, out_tensor: Optional[Any] = None) -> Any`
  Returns `float32[num_envs, num_ticks, 6]` on `cuda:0` (`pos.xyz`, `vel.xyz`).
  `BallPredTracker(sim_or_env=None, num_pred_ticks=120, env=None, num_ticks=None)` caches the output tensor across calls via `update()`, `predict()`, `get_trajectory()`, and `get_ball_state_for_time(pred_time, env_idx=0)`.
- **Direct VRAM State Mutators (Zero Host Copies when given CUDA tensors):**
  - `set_ball_state(state: Any, env_start: int = 0, indices: Optional[Any] = None)` — accepts `[N, D]` (`D in {3, 6, 9, 13}`).
  - `set_car_state(state: Any, car_start: int = 0, indices: Optional[Any] = None)` — accepts `[total_cars, D]` or `[num_envs, cars_per_env, D]` (`D in {6, 9, 13, 14}`).
  - `set_pad_state(pad_is_active: Optional[Any] = None, pad_cooldown: Optional[Any] = None, env_start: int = 0, indices: Optional[Any] = None)` — accepts `uint8[num_envs, 34]` and `float32[num_envs, 34]`.

---

## 3. GPU-Native Zero-Copy Adapter Strategy (`RLGym-CUDA`)

To mirror RLGym v2's modular composition without reintroducing CPU/NumPy bottlenecks, `RLGym-CUDA` parameterizes RLGym v2's generics with batched CUDA tensor containers (`StateType = BatchedState` holding zero-copy `torch.Tensor` views from `RocketSimBatchedEnv` instead of per-arena `GameState` dataclasses).

### 3.1 Component-by-Component Mapping Table

| RLGym v2 Component | `RLGym-Original` Role | `RLGym-CUDA` Batched GPU Design | Underlying `RocketSimBatchedEnv` APIs |
| :--- | :--- | :--- | :--- |
| **`TransitionEngine`** | Steps 1 `Arena`, builds `GameState`, manages `agents` list | `BatchedTransitionEngine` wrapping `RocketSimBatchedEnv` (`num_envs`, `cars_per_env`, `tick_skip`); `state` is a zero-copy `BatchedState` dataclass referencing CUDA tensors in VRAM. Supports `reset_masked(mask)` for partial arena resets without stopping active arenas. | `step(actions)`, `reset()`, `reset_masked(mask)`, `observations`, `get_info()` |
| **`SharedInfoProvider`** | Shares cross-component episode dict (`shared_info`) | Holds batched GPU scratch tensors (e.g., team-symmetric/inverted caches, previous-step state deltas, `BallPredTracker` trajectory buffers) keyed by string in `shared_info` without CPU serialization. | `predict_ball_trajectory()`, `is_ball_probably_going_in()`, `get_game_events()` |
| **`StateMutator`** | Mutates `GameState` in place before `set_state` | `BatchedStateMutator` generates initial ball, car, and boost-pad tensors directly on `cuda:0` for either all arenas or only masked resetting arenas (`env_mask`), writing directly via `set_*_state`. | `set_ball_state(state, indices=...)`, `set_car_state(state, indices=...)`, `set_pad_state(...)`, `reset_game_events()` |
| **`ObsBuilder`** | Iterates `agents` to return `Dict[AgentID, np.ndarray]` | `BatchedObsBuilder` computes vectorized `torch.Tensor` observations `[num_envs, cars_per_env, obs_dim]` (or flattened `[total_cars, obs_dim]`) on `cuda:0` using batched quaternion/rotation math, team inversion (`y -> -y`, `x -> -x`), and pad sorting. | `get_car_observations()`, `get_ball_observations()`, `get_pad_cooldown()`, `get_pad_is_active()`, `get_is_on_ground()`, `get_has_flipped()`, `get_is_demoed()`, `get_is_supersonic()` |
| **`ActionParser`** | Converts discrete/continuous agent actions to `(ticks, 8)` NumPy arrays | `BatchedActionParser` maps policy tensors (e.g., discrete lookup indices `[total_cars]` via `lookup_table[indices]` on `cuda:0`, or continuous `[total_cars, 8]`) directly into a pre-allocated `[total_cars, 8]` `float32` CUDA tensor passed to `env.step(actions)`. | `step(actions)` (`actions` `[total_cars, 8]` on `cuda:0`) |
| **`DoneCondition`** | Returns `Dict[AgentID, bool]` per arena | `BatchedDoneCondition` evaluates boolean/uint8 tensors `[num_envs]` on `cuda:0` (e.g., `info["is_goal"]`, `info["tick_count"] >= max_ticks`, no-touch timeout via `step_touches` / `ball_touched`). | `get_is_goal()`, `get_tick_count()`, `get_is_out_of_bounds()`, `get_step_touches()`, `get_ball_touched()` |
| **`RewardFunction`** | Returns `Dict[AgentID, float]` per agent | `BatchedRewardFunction` computes vectorized `torch.Tensor` rewards `[num_envs, cars_per_env]` on `cuda:0` from `BatchedState` tensors and `is_terminated`/`is_truncated` masks (e.g., goal reward via `scoring_team`, touch/shot/save/assist rewards via `step_*` event tensors, velocity-to-ball via `car_obs` & `ball_obs`). | `get_is_goal()`, `get_scoring_team()`, `get_step_touches()`, `get_step_shots()`, `get_step_saves()`, `get_step_goals()`, `get_step_assists()`, `get_is_demoed()`, `get_boost()`, `get_car_observations()`, `get_ball_observations()` |
| **`Renderer`** | Renders 1 `GameState` via `RLViserRenderer` | **Intentional CPU/visualizer fallback:** slices a single `env_idx` (default `0`) from the CUDA tensors to host only when `render()` is explicitly invoked, keeping normal training loops 100% on GPU. | Slice `env_idx` from `car_obs`, `ball_obs`, `pad_is_active` |

### 3.2 Critical Semantic Differences & Edge Cases to Handle in `RLGym-CUDA`

1. **`has_flipped` vs `RLGym-Original` `Car.has_flip`:**
   In `RocketSim/src/bindings/nanobind_module.cpp`, both `get_has_flipped()` and `get_has_flip()` return `CarStateSoA.has_flipped` (`uint8`, `1` if the car has flipped since leaving the ground). In `RLGym-Original` (`rlgym/rocket_league/api/car.py`), `Car.has_flip` is a derived property (`not has_double_jumped and not has_flipped and air_time_since_jump < DOUBLEJUMP_MAX_DELAY`). Adapters must invert/track flip availability appropriately rather than assuming `info["has_flip"] == 1` means "flip available".
2. **`ActionParser` Column Order & `tick_skip`:**
   `RLGym-Original`'s `ActionParser.parse_actions` docstring (`action_parser.py:39`) writes `throttle, steer, yaw, pitch, roll, jump, boost, handbrake`, whereas `RocketSimEngine` (`rocketsim_engine.py:85-92`), `LookupTableAction.make_lookup_table()` (`lookup_table_action.py:38-62`; Ground loop `40-47`, Aerial loop `49-60`), and `RocketSimBatchedEnv.step()` (`gym_env.py:325-351`, action columns docstring at line `333`) all use **`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`** (pitch at index 2, yaw at index 3). Additionally, `RocketSimBatchedEnv.step(actions)` repeats a single `[total_cars, 8]` control tensor across `tick_skip` 120 Hz substeps rather than taking a `(ticks, 8)` sequence per step (unless a `RepeatAction`-style outer loop steps with `tick_skip=1`).
3. **Selective GPU Reset (`reset_masked`) vs Full-Episode `RLGym.reset()`:**
   `RLGym.reset()` assumes a single episode resets synchronously. In batched GPU RL, individual arenas terminate asynchronously; calling `env.reset_masked(done_mask)` resets only finished arenas in VRAM, so `ObsBuilder.reset`, `RewardFunction.reset`, and `DoneCondition.reset` in `RLGym-CUDA` should accept an optional `env_mask` (`torch.Tensor` of shape `[num_envs]`) to reset stateful per-arena buffers selectively without touching active arenas.
4. **Quaternion Representation in `RocketSim-CUDA`:**
   `car_obs[:, :, 6:10]` and `ball_obs[:, 6:10]` store `(q_w, q_x, q_y, q_z)` unit quaternions (`CarStateSoA` / `BallStateSoA`), whereas `RLGym-Original`'s `DefaultObs` builds `forward` (`rotation_mtx[:, 0]`) and `up` (`rotation_mtx[:, 2]`) 3D basis vectors. `BatchedObsBuilder` can convert `(w, x, y, z)` quaternions directly to forward/up vectors on `cuda:0` with a few fused tensor ops.
5. **Observation Tensor Strides:**
   `get_car_observations()` and `get_ball_observations()` are strided SoA views (`[cars_per_env, 1, car_pitch_floats]` and `[1, ball_pitch_floats]`) directly over `SimContext` VRAM buffers. Read-only tensor ops in PyTorch consume them with zero copy; if contiguous layout is needed for a downstream linear layer or `set_*_state`, `.contiguous()` or batched indexing handles it in VRAM.
6. **Event Counters (`step_*` vs `total_*`) vs `RLGym-Original` `GameState`:**
   `RLGym-Original`'s `GameState` only exposes `Car.ball_touches` and `GameState.goal_scored`, lacking built-in shot/save/assist tracking. `RocketSimBatchedEnv` provides GPU-native `step_touches`, `step_shots`, `step_saves`, `step_goals`, `step_assists`, and `total_*` equivalents via `GameEventTracker`, enabling zero-copy event-based rewards directly from `info`. Remember to call `reset_game_events(env_idx)` (or reset selectively) when arenas reset if using `total_*` counters.
