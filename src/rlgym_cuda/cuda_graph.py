"""Opt-in 3-segment PyTorch CUDA Graph wrapper for ``RLGymCudaEnv``."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .common_values import NUM_ACTIONS
from .env import RLGymCudaEnv
from .obs_builders.default_obs import DefaultObs

_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


class CUDAGraphEnvWrapper:
    """Opt-in CUDA Graph accelerator for static-shape ``RLGymCudaEnv`` rollouts.

    Because ``rocketsim_cuda.SimContext`` launches C++/CUDA physics kernels on
    the legacy CUDA default stream (stream ``0``), it cannot be captured inside
    a PyTorch non-default capture stream. Instead, this wrapper captures the
    surrounding pure-PyTorch tensor pipelines into **three** static-pointer
    ``torch.cuda.CUDAGraph`` segments interleaved with eager stream-0
    ``SimContext`` calls:

    1. ``_graph_pre``: ``action_parser.parse_actions`` -> ``state.snapshot_totals()``
    2. *(Eager stream 0)*: ``tick_skip`` calls to ``sim.step_actions(_engine_actions)``
    3. ``_graph_post_step``: ``state.update_deltas()`` -> ``termination_cond`` ->
       ``truncation_cond`` -> ``reward_fn`` -> ``_snapshot_terminal_info`` ->
       ``_mask_u8``
    4. *(Eager stream 0)*: unconditional ``sim.reset_masked(_mask_u8)`` (no-op
       when all entries are ``0``, avoiding host sync)
    5. ``_graph_post_reset``: ``state.reset_deltas(env_mask=...)`` ->
       ``_reset_components_masked`` -> ``obs_builder`` into static ``_obs_out``

    .. warning::
       **Static Replay-Buffer Aliasing:** In CUDA Graph mode, the tensors
       returned by :meth:`step` (``obs``, ``reward``, ``terminated``,
       ``truncated``, and the terminal snapshot tensors inside ``info``) and
       ``obs`` returned by :meth:`reset` are **static GPU replay buffers** whose
       ``data_ptr()`` addresses remain constant and whose contents are
       overwritten on subsequent :meth:`step` / :meth:`reset` calls. Callers
       that retain multi-step history (e.g., replay buffers) must ``.clone()``
       returned tensors before advancing the environment.
    """

    def __init__(self, env: RLGymCudaEnv, warmup_steps: int = 3) -> None:
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 1:
            raise ValueError(f"warmup_steps must be an int >= 1, got {warmup_steps!r}.")
        if not isinstance(env, RLGymCudaEnv):
            raise TypeError(f"env must be an RLGymCudaEnv, got {type(env).__name__}.")
        if not env.auto_reset:
            raise ValueError("CUDAGraphEnvWrapper requires env.auto_reset=True.")
        if env.state_mutator.requires_custom_reset:
            raise ValueError(
                "CUDAGraphEnvWrapper requires env.state_mutator.requires_custom_reset=False "
                "(e.g., default KickoffMutator(randomize_positions=False))."
            )
        if env.shared_info_provider is not None:
            raise ValueError("CUDAGraphEnvWrapper requires env.shared_info_provider=None.")

        sim_env = env.sim_env
        sim = getattr(sim_env, "sim", None) if sim_env is not None else None
        if sim_env is None or sim is None:
            raise RuntimeError(
                "CUDAGraphEnvWrapper requires an open RLGymCudaEnv backed by RocketSimBatchedEnv.sim."
            )

        current_stream = torch.cuda.current_stream(env.device)
        if current_stream.cuda_stream != 0:
            raise RuntimeError(
                f"CUDAGraphEnvWrapper requires CUDA default stream (0) to match SimContext stream 0, "
                f"got stream {current_stream.cuda_stream}."
            )
        if hasattr(sim, "get_stream") and int(sim.get_stream()) != 0:
            raise RuntimeError(
                f"CUDAGraphEnvWrapper requires SimContext.get_stream() == 0, got {sim.get_stream()}."
            )

        obs_space = env.observation_space
        if not (isinstance(obs_space, tuple) and len(obs_space) == 2 and obs_space[0] == "real" and int(obs_space[1]) > 0):
            raise ValueError(
                f"CUDAGraphEnvWrapper requires static observation_space=('real', obs_dim > 0), got {obs_space!r}."
            )
        obs_dim = int(obs_space[1])

        self.env: RLGymCudaEnv = env
        self.warmup_steps: int = warmup_steps
        self._sim: Any = sim
        self._tick_skip: int = env.transition_engine.tick_skip
        self._closed: bool = False
        self._is_captured: bool = False

        n = env.num_envs
        c = env.cars_per_env
        total_cars = env.total_cars
        dev = env.device

        act_space = env.action_space
        self._is_discrete_action: bool = (
            isinstance(act_space, tuple) and len(act_space) == 2 and act_space[0] == "discrete"
        )
        if self._is_discrete_action:
            self._actions_in: torch.Tensor = torch.zeros((n, c), dtype=torch.int64, device=dev)
            self._allowed_action_shapes: Tuple[Tuple[int, ...], ...] = (
                (n, c),
                (n, c, 1),
                (total_cars,),
                (total_cars, 1),
            )
        elif isinstance(act_space, tuple) and len(act_space) == 2 and act_space[0] == "continuous":
            act_dim = int(act_space[1])
            self._actions_in = torch.zeros((n, c, act_dim), dtype=torch.float32, device=dev)
            self._allowed_action_shapes = ((n, c, act_dim), (total_cars, act_dim))
        else:
            self._actions_in = torch.zeros((n, c, NUM_ACTIONS), dtype=torch.float32, device=dev)
            self._allowed_action_shapes = ((n, c, NUM_ACTIONS), (total_cars, NUM_ACTIONS))

        self._engine_actions: torch.Tensor = torch.empty(
            (total_cars, NUM_ACTIONS), dtype=torch.float32, device=dev
        )
        self._term_out: torch.Tensor = torch.empty((n,), dtype=torch.bool, device=dev)
        self._trunc_out: torch.Tensor = torch.empty((n,), dtype=torch.bool, device=dev)
        self._done_mask_out: torch.Tensor = torch.empty((n,), dtype=torch.bool, device=dev)
        self._reward_out: torch.Tensor = torch.empty((n, c), dtype=torch.float32, device=dev)
        self._mask_u8: torch.Tensor = torch.empty((n,), dtype=torch.uint8, device=dev)
        self._obs_out: torch.Tensor = torch.empty((n, c, obs_dim), dtype=torch.float32, device=dev)

        assert env._terminal_info_template is not None
        self._info_out: Dict[str, Any] = env._terminal_info_template.copy()
        self._use_build_obs_into: bool = (
            hasattr(env.obs_builder, "build_obs_into")
            and type(env.obs_builder).build_obs is DefaultObs.build_obs
            and "build_obs" not in env.obs_builder.__dict__
        )

        self._graph_pre: Optional[torch.cuda.CUDAGraph] = None
        self._graph_post_step: Optional[torch.cuda.CUDAGraph] = None
        self._graph_post_reset: Optional[torch.cuda.CUDAGraph] = None

        self._capture()

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def cars_per_env(self) -> int:
        return self.env.cars_per_env

    @property
    def total_cars(self) -> int:
        return self.env.total_cars

    @property
    def device(self) -> torch.device:
        return self.env.device

    @property
    def observation_space(self) -> Any:
        return self.env.observation_space

    @property
    def action_space(self) -> Any:
        return self.env.action_space

    @property
    def is_captured(self) -> bool:
        return self._is_captured

    def _run_pre(self) -> None:
        parsed = self.env.action_parser.parse_actions(
            self._actions_in, self.env.state, self.env.shared_info
        )
        if parsed.dtype != torch.float32 or not parsed.is_contiguous():
            parsed = parsed.to(dtype=torch.float32).contiguous()
        self._engine_actions.copy_(parsed)
        self.env.state.snapshot_totals()

    def _run_post_step(self) -> None:
        state = self.env.state
        state.update_deltas()

        if self.env.termination_cond is not None:
            self._term_out.copy_(self.env.termination_cond.is_done(state, self.env.shared_info))
        else:
            self._term_out.zero_()

        if self.env.truncation_cond is not None:
            self._trunc_out.copy_(self.env.truncation_cond.is_done(state, self.env.shared_info))
        else:
            self._trunc_out.zero_()

        torch.bitwise_or(self._term_out, self._trunc_out, out=self._done_mask_out)

        rew = self.env.reward_fn.get_rewards(
            state, self._term_out, self._trunc_out, self.env.shared_info
        )
        if rew.dtype != torch.float32:
            rew = rew.to(dtype=torch.float32)
        self._reward_out.copy_(rew)

        self.env._snapshot_terminal_info(state, self._done_mask_out)
        self._mask_u8.copy_(self._done_mask_out)

    def _run_post_reset(self) -> None:
        state = self.env.state
        state.reset_deltas(env_mask=self._done_mask_out)
        self.env._reset_components_masked(self._done_mask_out)
        if self._use_build_obs_into:
            self.env.obs_builder.build_obs_into(state, self.env.shared_info, self._obs_out)  # type: ignore[attr-defined]
        else:
            self._obs_out.copy_(self.env.obs_builder.build_obs(state, self.env.shared_info))

    def _capture(self) -> None:
        dev = self.device
        sim = self._sim
        tick_skip = self._tick_skip
        default_stream = torch.cuda.current_stream(dev)

        self.env.reset()
        side_stream = torch.cuda.Stream(device=dev)
        side_stream.wait_stream(default_stream)

        for _ in range(self.warmup_steps):
            with torch.cuda.stream(side_stream):
                self._run_pre()
            default_stream.wait_stream(side_stream)

            for _ in range(tick_skip):
                sim.step_actions(self._engine_actions)

            side_stream.wait_stream(default_stream)
            with torch.cuda.stream(side_stream):
                self._run_post_step()
            default_stream.wait_stream(side_stream)

            sim.reset_masked(self._mask_u8)

            side_stream.wait_stream(default_stream)
            with torch.cuda.stream(side_stream):
                self._run_post_reset()
            default_stream.wait_stream(side_stream)

        default_stream.synchronize()

        pool = torch.cuda.graph_pool_handle()
        graph_pre = torch.cuda.CUDAGraph()
        graph_post_step = torch.cuda.CUDAGraph()
        graph_post_reset = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph_pre, pool=pool):
            self._run_pre()

        for _ in range(tick_skip):
            sim.step_actions(self._engine_actions)

        with torch.cuda.graph(graph_post_step, pool=pool):
            self._run_post_step()

        sim.reset_masked(self._mask_u8)

        with torch.cuda.graph(graph_post_reset, pool=pool):
            self._run_post_reset()

        default_stream.synchronize()

        self._graph_pre = graph_pre
        self._graph_post_step = graph_post_step
        self._graph_post_reset = graph_post_reset
        self._is_captured = True

        # Leave environment in a clean initial kickoff state after warmup/capture.
        obs, _ = self.env.reset()
        self._obs_out.copy_(obs)

    def reset(self) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Reset all arenas via the underlying environment and copy into static ``_obs_out``."""
        if self._closed or self.env.sim_env is None:
            raise RuntimeError("CUDAGraphEnvWrapper is closed.")
        obs, info = self.env.reset()
        self._obs_out.copy_(obs)
        return self._obs_out, info

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Replay the 3-segment CUDA Graph step interleaved with stream-0 physics."""
        if self._closed or self.env.sim_env is None or not self._is_captured:
            raise RuntimeError("CUDAGraphEnvWrapper is closed.")
        if not isinstance(actions, torch.Tensor):
            raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}.")
        if actions.device != self.device:
            raise ValueError(f"actions must be on {self.device}, got {actions.device}.")
        if self._is_discrete_action and actions.dtype not in _INTEGER_DTYPES:
            raise ValueError(
                f"Discrete action space expects integer action indices, got dtype {actions.dtype}."
            )
        if actions.shape not in self._allowed_action_shapes:
            expected = (
                ", ".join(str(s) for s in self._allowed_action_shapes[:-1])
                + f", or {self._allowed_action_shapes[-1]}"
            )
            raise ValueError(
                f"actions must have shape {expected}, got {tuple(actions.shape)}."
            )

        if actions.data_ptr() != self._actions_in.data_ptr():
            if actions.shape == self._actions_in.shape:
                self._actions_in.copy_(actions)
            else:
                self._actions_in.copy_(actions.reshape(self._actions_in.shape))

        assert self._graph_pre is not None
        assert self._graph_post_step is not None
        assert self._graph_post_reset is not None

        self._graph_pre.replay()
        sim = self._sim
        for _ in range(self._tick_skip):
            sim.step_actions(self._engine_actions)
        self._graph_post_step.replay()
        sim.reset_masked(self._mask_u8)
        self._graph_post_reset.replay()

        return self._obs_out, self._reward_out, self._term_out, self._trunc_out, self._info_out

    def close(self) -> None:
        """Release captured CUDA graphs and close the underlying environment."""
        if not self._closed:
            self._closed = True
            self._is_captured = False
            self._graph_pre = None
            self._graph_post_step = None
            self._graph_post_reset = None
            self._sim = None
            self.env.close()


__all__ = ["CUDAGraphEnvWrapper"]
