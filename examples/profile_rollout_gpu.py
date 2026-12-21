"""PyTorch profiler harness for ``RLGymCudaEnv`` rollout phases on GPU.

Profiles each phase of ``RLGymCudaEnv.step()`` using ``torch.profiler.profile``
and ``torch.profiler.record_function`` scopes, plus per-phase CUDA Event timing
(so GPU kernel durations are reported accurately even when CUPTI is unavailable
on Windows), without adding any profiling overhead to production
``RLGymCudaEnv.step()`` execution.

Usage:
    .\\.venv\\Scripts\\python.exe examples\\profile_rollout_gpu.py
    .\\.venv\\Scripts\\python.exe examples\\profile_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8
    .\\.venv\\Scripts\\python.exe examples\\profile_rollout_gpu.py --num-envs 4096 --team-size 2 --tick-skip 8 --steps 200
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from rlgym_cuda import (
    CombinedReward,
    DefaultObs,
    GoalCondition,
    GoalReward,
    LookupTableAction,
    RLGymCudaEnv,
    TimeoutCondition,
    TouchReward,
    VelocityBallToGoalReward,
    VelocityPlayerToBallReward,
)
from rlgym_cuda.compile_utils import maybe_compile
from rlgym_cuda.cuda_graph import CUDAGraphEnvWrapper

PHASE_LABELS: tuple[str, ...] = (
    "action_parser",
    "rocketsim_cuda.step",
    "done_conditions",
    "reward_fn",
    "auto_reset",
    "obs_builder",
)

CUDA_GRAPH_PHASE_LABELS: tuple[str, ...] = (
    "graph_pre",
    "rocketsim_cuda.step",
    "graph_post_step",
    "sim.reset_masked",
    "graph_post_reset",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile RLGymCudaEnv GPU rollout phases with torch.profiler."
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4096,
        help="Number of parallel arenas to simulate (default: 4096).",
    )
    parser.add_argument(
        "--team-size",
        type=int,
        default=1,
        help="Cars per team (default: 1, i.e., 2 cars per arena).",
    )
    parser.add_argument(
        "--tick-skip",
        type=int,
        default=8,
        help="120 Hz physics ticks per env step (default: 8).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=50,
        help="Number of untimed warmup steps before profiling (default: 50).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of profiled rollout steps (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for GPU discrete action generation (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device to profile on (default: cuda:0).",
    )
    parser.add_argument(
        "--trace-path",
        type=str,
        default=None,
        help="Optional output path for Chrome trace JSON (default: None).",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Profile replayed 3-segment CUDA Graph rollout via CUDAGraphEnvWrapper.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable opt-in torch.compile via maybe_compile (with safe Triton fallback).",
    )
    parser.add_argument(
        "--compile-backend",
        type=str,
        default="inductor",
        help="Backend passed to torch.compile when --compile is set (default: inductor).",
    )
    return parser.parse_args()


def _device_time_total_us(evt: object) -> float:
    val = getattr(evt, "device_time_total", None)
    if val is None:
        val = getattr(evt, "cuda_time_total", 0.0)
    return float(val)


def _step_profiled(env: RLGymCudaEnv, actions: torch.Tensor) -> None:
    """Execute one RLGymCudaEnv.step() cycle wrapped in record_function scopes."""
    with record_function("action_parser"):
        engine_actions = env.action_parser.parse_actions(actions, env.state, env.shared_info)

    with record_function("rocketsim_cuda.step"):
        state = env.transition_engine.step(engine_actions, env.shared_info)
        if env.shared_info_provider is not None:
            env.shared_info = env.shared_info_provider.step(state, env.shared_info)

    with record_function("done_conditions"):
        terminated = (
            env.termination_cond.is_done(state, env.shared_info)
            if env.termination_cond is not None
            else torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        )
        truncated = (
            env.truncation_cond.is_done(state, env.shared_info)
            if env.truncation_cond is not None
            else torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        )
        done_mask = terminated | truncated

    with record_function("reward_fn"):
        _ = env.reward_fn.get_rewards(state, terminated, truncated, env.shared_info)

    with record_function("auto_reset"):
        if env.auto_reset:
            _ = env._snapshot_terminal_info(state, done_mask)
            env._apply_masked_reset(done_mask)

    with record_function("obs_builder"):
        _ = env.obs_builder.build_obs(env.state, env.shared_info)


def _measure_cuda_events(
    env: RLGymCudaEnv,
    action_buf: torch.Tensor,
    generator: torch.Generator,
    num_actions: int,
    steps: int,
    device: torch.device,
) -> Dict[str, float]:
    """Measure per-phase GPU stream elapsed time (ms) using CUDA Events."""
    ev_pairs: Dict[str, List[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
        label: [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(steps)
        ]
        for label in PHASE_LABELS
    }

    torch.cuda.synchronize(device)
    for step_idx in range(steps):
        torch.randint(
            0,
            num_actions,
            action_buf.shape,
            generator=generator,
            device=device,
            out=action_buf,
        )

        e0, e1 = ev_pairs["action_parser"][step_idx]
        e0.record()
        engine_actions = env.action_parser.parse_actions(action_buf, env.state, env.shared_info)
        e1.record()

        e0, e1 = ev_pairs["rocketsim_cuda.step"][step_idx]
        e0.record()
        state = env.transition_engine.step(engine_actions, env.shared_info)
        if env.shared_info_provider is not None:
            env.shared_info = env.shared_info_provider.step(state, env.shared_info)
        e1.record()

        e0, e1 = ev_pairs["done_conditions"][step_idx]
        e0.record()
        terminated = (
            env.termination_cond.is_done(state, env.shared_info)
            if env.termination_cond is not None
            else torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        )
        truncated = (
            env.truncation_cond.is_done(state, env.shared_info)
            if env.truncation_cond is not None
            else torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
        )
        done_mask = terminated | truncated
        e1.record()

        e0, e1 = ev_pairs["reward_fn"][step_idx]
        e0.record()
        _ = env.reward_fn.get_rewards(state, terminated, truncated, env.shared_info)
        e1.record()

        e0, e1 = ev_pairs["auto_reset"][step_idx]
        e0.record()
        if env.auto_reset:
            _ = env._snapshot_terminal_info(state, done_mask)
            env._apply_masked_reset(done_mask)
        e1.record()

        e0, e1 = ev_pairs["obs_builder"][step_idx]
        e0.record()
        _ = env.obs_builder.build_obs(env.state, env.shared_info)
        e1.record()

    torch.cuda.synchronize(device)
    return {
        label: sum(s.elapsed_time(e) for s, e in pairs)
        for label, pairs in ev_pairs.items()
    }


def _step_profiled_cuda_graph(wrapper: CUDAGraphEnvWrapper, actions: torch.Tensor) -> None:
    """Execute one CUDAGraphEnvWrapper replay step wrapped in record_function scopes."""
    with record_function("graph_pre"):
        if actions.data_ptr() != wrapper._actions_in.data_ptr():
            wrapper._actions_in.copy_(actions.reshape(wrapper._actions_in.shape))
        assert wrapper._graph_pre is not None
        wrapper._graph_pre.replay()

    with record_function("rocketsim_cuda.step"):
        sim = wrapper._sim
        for _ in range(wrapper._tick_skip):
            sim.step_actions(wrapper._engine_actions)

    with record_function("graph_post_step"):
        assert wrapper._graph_post_step is not None
        wrapper._graph_post_step.replay()

    with record_function("sim.reset_masked"):
        sim.reset_masked(wrapper._mask_u8)

    with record_function("graph_post_reset"):
        assert wrapper._graph_post_reset is not None
        wrapper._graph_post_reset.replay()


def _measure_cuda_events_cuda_graph(
    wrapper: CUDAGraphEnvWrapper,
    action_buf: torch.Tensor,
    generator: torch.Generator,
    num_actions: int,
    steps: int,
    device: torch.device,
) -> Dict[str, float]:
    """Measure per-phase GPU stream elapsed time (ms) in CUDA Graph mode."""
    ev_pairs: Dict[str, List[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
        label: [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(steps)
        ]
        for label in CUDA_GRAPH_PHASE_LABELS
    }
    sim = wrapper._sim
    assert wrapper._graph_pre is not None
    assert wrapper._graph_post_step is not None
    assert wrapper._graph_post_reset is not None

    torch.cuda.synchronize(device)
    for step_idx in range(steps):
        torch.randint(
            0,
            num_actions,
            action_buf.shape,
            generator=generator,
            device=device,
            out=action_buf,
        )

        e0, e1 = ev_pairs["graph_pre"][step_idx]
        e0.record()
        if action_buf.data_ptr() != wrapper._actions_in.data_ptr():
            wrapper._actions_in.copy_(action_buf.reshape(wrapper._actions_in.shape))
        wrapper._graph_pre.replay()
        e1.record()

        e0, e1 = ev_pairs["rocketsim_cuda.step"][step_idx]
        e0.record()
        for _ in range(wrapper._tick_skip):
            sim.step_actions(wrapper._engine_actions)
        e1.record()

        e0, e1 = ev_pairs["graph_post_step"][step_idx]
        e0.record()
        wrapper._graph_post_step.replay()
        e1.record()

        e0, e1 = ev_pairs["sim.reset_masked"][step_idx]
        e0.record()
        sim.reset_masked(wrapper._mask_u8)
        e1.record()

        e0, e1 = ev_pairs["graph_post_reset"][step_idx]
        e0.record()
        wrapper._graph_post_reset.replay()
        e1.record()

    torch.cuda.synchronize(device)
    return {
        label: sum(s.elapsed_time(e) for s, e in pairs)
        for label, pairs in ev_pairs.items()
    }


def main() -> None:
    args = parse_args()
    if args.num_envs < 1:
        raise ValueError(f"--num-envs must be >= 1, got {args.num_envs}.")
    if args.team_size < 1:
        raise ValueError(f"--team-size must be >= 1, got {args.team_size}.")
    if args.tick_skip < 1:
        raise ValueError(f"--tick-skip must be >= 1, got {args.tick_skip}.")
    if args.warmup_steps < 0:
        raise ValueError(f"--warmup-steps must be >= 0, got {args.warmup_steps}.")
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run examples/profile_rollout_gpu.py.")

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    env = RLGymCudaEnv(
        num_envs=args.num_envs,
        team_size=args.team_size,
        tick_skip=args.tick_skip,
        obs_builder=DefaultObs(zero_padding=None, device=device),
        action_parser=LookupTableAction(device=device),
        reward_fn=CombinedReward(
            (GoalReward(), 10.0),
            (TouchReward(), 1.0),
            (VelocityBallToGoalReward(), 0.5),
            (VelocityPlayerToBallReward(), 0.1),
        ),
        termination_cond=GoalCondition(),
        truncation_cond=TimeoutCondition(timeout_seconds=300.0),
        auto_reset=True,
        device=device,
    )

    run_env: RLGymCudaEnv | CUDAGraphEnvWrapper = env
    try:
        if args.compile:
            env.obs_builder.build_obs = maybe_compile(  # type: ignore[method-assign]
                env.obs_builder.build_obs,
                enabled=True,
                backend=args.compile_backend,
            )
            env.reward_fn.get_rewards = maybe_compile(  # type: ignore[method-assign]
                env.reward_fn.get_rewards,
                enabled=True,
                backend=args.compile_backend,
            )

        wrapper: CUDAGraphEnvWrapper | None = None
        if args.cuda_graph:
            wrapper = CUDAGraphEnvWrapper(env, warmup_steps=3)
            run_env = wrapper

        _, num_actions = run_env.action_space
        run_env.reset()

        action_buf = torch.empty(
            (run_env.num_envs, run_env.cars_per_env),
            dtype=torch.int64,
            device=device,
        )
        generator = torch.Generator(device=device).manual_seed(args.seed)
        mark_cudagraph_step = (
            args.compile
            and args.compile_backend == "cudagraphs"
            and hasattr(torch, "compiler")
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        )

        for _ in range(args.warmup_steps):
            torch.randint(
                0,
                num_actions,
                action_buf.shape,
                generator=generator,
                device=device,
                out=action_buf,
            )
            if mark_cudagraph_step:
                torch.compiler.cudagraph_mark_step_begin()
            run_env.step(action_buf)

        # Pass 1: torch.profiler (CPU + CUDA activity capture)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            for _ in range(args.steps):
                torch.randint(
                    0,
                    num_actions,
                    action_buf.shape,
                    generator=generator,
                    device=device,
                    out=action_buf,
                )
                if mark_cudagraph_step:
                    torch.compiler.cudagraph_mark_step_begin()
                if wrapper is not None:
                    _step_profiled_cuda_graph(wrapper, action_buf)
                else:
                    _step_profiled(env, action_buf)

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0

        if args.trace_path is not None:
            prof.export_chrome_trace(args.trace_path)

        # Pass 2: CUDA Event per-phase GPU stream timings (accurate even without CUPTI)
        if wrapper is not None:
            cuda_event_ms = _measure_cuda_events_cuda_graph(
                wrapper=wrapper,
                action_buf=action_buf,
                generator=generator,
                num_actions=num_actions,
                steps=args.steps,
                device=device,
            )
            active_labels = CUDA_GRAPH_PHASE_LABELS
        else:
            cuda_event_ms = _measure_cuda_events(
                env=env,
                action_buf=action_buf,
                generator=generator,
                num_actions=num_actions,
                steps=args.steps,
                device=device,
            )
            active_labels = PHASE_LABELS
        total_event_ms = sum(cuda_event_ms.values())

        key_avgs = prof.key_averages()
        by_name: Dict[str, object] = {evt.key: evt for evt in key_avgs}

        phase_rows: List[tuple[str, int, float, float, float, float]] = []
        total_phase_cpu_us = 0.0
        total_phase_cuda_us = 0.0
        for label in active_labels:
            evt = by_name.get(label)
            if evt is None:
                continue
            cpu_us = float(evt.cpu_time_total)
            self_cpu_us = float(evt.self_cpu_time_total)
            cuda_us = _device_time_total_us(evt)
            ev_ms = cuda_event_ms.get(label, 0.0)
            count = int(evt.count)
            total_phase_cpu_us += cpu_us
            total_phase_cuda_us += cuda_us
            phase_rows.append((label, count, self_cpu_us, cpu_us, cuda_us, ev_ms))

        device_name = torch.cuda.get_device_name(device)
        mode_str = "cuda-graph" if args.cuda_graph else ("compile:" + args.compile_backend if args.compile else "eager")
        print("RLGym-CUDA Rollout Profiler Breakdown")
        print(f"  Device      : {device_name} ({device})")
        print(f"  Mode        : {mode_str}")
        print(
            f"  Config      : num_envs={run_env.num_envs}, cars_per_env={run_env.cars_per_env}, "
            f"tick_skip={args.tick_skip}, obs_dim={run_env.observation_space[1]}, "
            f"warmup={args.warmup_steps}, steps={args.steps}"
        )
        print(f"  Profiled Wall Time: {elapsed:.4f} s")
        print()
        print(
            f"{'Phase':<22} {'Calls':>6} {'Self CPU (ms)':>14} {'CPU Total (ms)':>15} "
            f"{'CPU %':>7} {'CUDA Ev (ms)':>13} {'Ev %':>7} {'CUPTI (ms)':>11}"
        )
        print("-" * 102)
        for label, count, self_cpu_us, cpu_us, cuda_us, ev_ms in phase_rows:
            cpu_pct = (100.0 * cpu_us / total_phase_cpu_us) if total_phase_cpu_us > 0.0 else 0.0
            ev_pct = (100.0 * ev_ms / total_event_ms) if total_event_ms > 0.0 else 0.0
            print(
                f"{label:<22} {count:>6d} {self_cpu_us / 1000.0:>14.3f} {cpu_us / 1000.0:>15.3f} "
                f"{cpu_pct:>6.1f}% {ev_ms:>13.3f} {ev_pct:>6.1f}% {cuda_us / 1000.0:>11.3f}"
            )
        print("-" * 102)
        total_label = f"TOTAL ({len(active_labels)} phases)"
        print(
            f"{total_label:<22} {'':>6} {'':>14} {total_phase_cpu_us / 1000.0:>15.3f} "
            f"{100.0:>6.1f}% {total_event_ms:>13.3f} {100.0:>6.1f}% {total_phase_cuda_us / 1000.0:>11.3f}"
        )
        print()
        print("Top Ops by CPU Total Time:")
        print(key_avgs.table(sort_by="cpu_time_total", row_limit=25))

        if args.trace_path is not None:
            print(f"Chrome trace written to: {args.trace_path}")
    finally:
        run_env.close()


if __name__ == "__main__":
    main()
