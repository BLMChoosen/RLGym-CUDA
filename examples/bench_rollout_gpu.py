"""End-to-end GPU rollout throughput benchmark for ``RLGymCudaEnv``.

Measures full rollout throughput on CUDA (physics stepping + action parsing +
observation building + reward computation + done evaluation + masked auto-reset)
with zero host-device transfers in the rollout loop.

Usage:
    .\\.venv\\Scripts\\python.exe examples\\bench_rollout_gpu.py
    .\\.venv\\Scripts\\python.exe examples\\bench_rollout_gpu.py --num-envs 4096 --team-size 1 --tick-skip 8 --steps 500
"""

from __future__ import annotations

import argparse
import time

import torch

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark end-to-end GPU rollout throughput for RLGymCudaEnv."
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
        help="Number of untimed warmup steps before benchmarking (default: 50).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Number of timed rollout steps (default: 500).",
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
        help="CUDA device to benchmark on (default: cuda:0).",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Enable opt-in 3-segment PyTorch CUDA Graph capture via CUDAGraphEnvWrapper.",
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
        raise RuntimeError("CUDA GPU is required to run examples/bench_rollout_gpu.py.")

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

        if args.cuda_graph:
            run_env = CUDAGraphEnvWrapper(env, warmup_steps=3)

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

        torch.cuda.synchronize(device)
        start = time.perf_counter()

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
            run_env.step(action_buf)

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

        total_env_steps = args.num_envs * args.steps
        total_agent_steps = total_env_steps * run_env.cars_per_env
        total_physics_ticks = total_env_steps * args.tick_skip

        env_sps = total_env_steps / elapsed
        agent_sps = total_agent_steps / elapsed
        physics_tps = total_physics_ticks / elapsed

        device_name = torch.cuda.get_device_name(device)
        mode_str = "cuda-graph" if args.cuda_graph else ("compile:" + args.compile_backend if args.compile else "eager")
        print("RLGym-CUDA End-to-End GPU Rollout Benchmark")
        print(f"  Device         : {device_name} ({device})")
        print(f"  Mode           : {mode_str}")
        print(
            f"  Config         : num_envs={run_env.num_envs}, cars_per_env={run_env.cars_per_env}, "
            f"tick_skip={args.tick_skip}, obs_dim={run_env.observation_space[1]}, actions={num_actions}"
        )
        print(f"  Iterations     : warmup={args.warmup_steps}, timed_steps={args.steps}")
        print(f"  Elapsed        : {elapsed:.4f} s")
        print(f"  Env Steps/s    : {env_sps:,.0f}")
        print(f"  Agent Steps/s  : {agent_sps:,.0f}")
        print(f"  Physics Ticks/s: {physics_tps:,.0f}")
    finally:
        run_env.close()


if __name__ == "__main__":
    main()
