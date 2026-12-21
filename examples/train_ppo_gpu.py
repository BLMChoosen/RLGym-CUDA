"""Pure-GPU end-to-end PPO training script for ``RLGymCudaEnv``.

Runs the entire RL loop—environment stepping, observation building, action
parsing, reward computation, rollout buffering, Generalized Advantage Estimation
(GAE), and mini-batch PPO updates—directly on ``cuda:0`` tensors with zero
host-device copies inside the rollout loop.

Usage:
    .\\.venv\\Scripts\\python.exe examples\\train_ppo_gpu.py --smoke
    .\\.venv\\Scripts\\python.exe examples\\train_ppo_gpu.py --mode 1v0 --smoke
    .\\.venv\\Scripts\\python.exe examples\\train_ppo_gpu.py --mode 1v1 --num-envs 1024 --total-steps 262144
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from rlgym_cuda import (
    AnyCondition,
    CombinedReward,
    DefaultObs,
    GoalCondition,
    GoalReward,
    KickoffMutator,
    LookupTableAction,
    NoTouchTimeoutCondition,
    RLGymCudaEnv,
    RandomStateMutator,
    RocketSimVisRenderer,
    TimeoutCondition,
    TouchReward,
    VelocityBallToGoalReward,
    VelocityPlayerToBallReward,
)
from rlgym_cuda.compile_utils import maybe_compile

MODE_MAP: Dict[str, Tuple[int, int]] = {
    "1v0": (1, 1),
    "1v1": (1, 2),
    "2v2": (2, 4),
}


def _layer_init(
    layer: nn.Linear,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear:
    """Apply orthogonal weight initialization and constant bias initialization."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Separate Actor-Critic MLP with orthogonal initialization for discrete actions."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """Compute state values for flattened observations ``[B, obs_dim]``."""
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate discrete actions along with log-probs, entropy, and values."""
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.critic(x).squeeze(-1),
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for pure-GPU PPO training."""
    parser = argparse.ArgumentParser(
        description="Train a pure-GPU PPO policy on RLGymCudaEnv."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=tuple(MODE_MAP.keys()),
        default="1v1",
        help="Match configuration: 1v0, 1v1, or 2v2 (default: 1v1).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short smoke configuration for fast automated verification.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Number of parallel arenas (default: 64 in --smoke, else 2048).",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Total agent steps to train (default: 4096 in --smoke, else 2000000).",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=None,
        help="Rollout horizon T per PPO update (default: 16 in --smoke, else 32).",
    )
    parser.add_argument(
        "--tick-skip",
        type=int,
        default=8,
        help="120 Hz physics ticks per environment step (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Adam learning rate (default: 3e-4).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor gamma (default: 0.99).",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda parameter (default: 0.95).",
    )
    parser.add_argument(
        "--clip-coef",
        type=float,
        default=0.2,
        help="PPO surrogate clipping coefficient (default: 0.2).",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.01,
        help="Entropy bonus coefficient (default: 0.01).",
    )
    parser.add_argument(
        "--vf-coef",
        type=float,
        default=0.5,
        help="Value loss coefficient (default: 0.5).",
    )
    parser.add_argument(
        "--update-epochs",
        type=int,
        default=None,
        help="PPO epochs per update (default: 2 in --smoke, else 4).",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=None,
        help="PPO minibatch size in agent steps (default: 512 in --smoke, else 4096).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=0.5,
        help="Gradient norm clipping threshold (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device for environment and PPO training (default: cuda:0).",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=str,
        default=None,
        help="Path to save final weights_only-compatible checkpoint (.pt).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to resume training from; --total-steps acts as cumulative target.",
    )
    parser.add_argument(
        "--render-env",
        type=int,
        default=None,
        help="Optional arena index [0, num_envs) to stream via RocketSimVisRenderer.",
    )
    parser.add_argument(
        "--render-host",
        type=str,
        default="127.0.0.1",
        help="UDP host for RocketSimVisRenderer (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--render-port",
        type=int,
        default=9273,
        help="UDP port for RocketSimVisRenderer (default: 9273).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Opt-in torch.compile via maybe_compile (falls back cleanly if Triton is absent).",
    )
    parser.add_argument(
        "--compile-backend",
        type=str,
        default="inductor",
        help="Backend passed to torch.compile when --compile is set (default: inductor).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=300.0,
        help="Episode timeout truncation in simulation seconds (default: 300.0).",
    )
    parser.add_argument(
        "--no-touch-timeout",
        type=float,
        default=0.0,
        help="Optional no-touch timeout truncation in seconds when > 0 (default: 0.0, disabled).",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden layer width for ActorCritic MLP (default: 256).",
    )
    parser.add_argument(
        "--goal-weight",
        type=float,
        default=10.0,
        help="CombinedReward weight for GoalReward (default: 10.0).",
    )
    parser.add_argument(
        "--touch-weight",
        type=float,
        default=1.0,
        help="CombinedReward weight for TouchReward (default: 1.0).",
    )
    parser.add_argument(
        "--ball-goal-weight",
        type=float,
        default=0.5,
        help="CombinedReward weight for VelocityBallToGoalReward (default: 0.5).",
    )
    parser.add_argument(
        "--player-ball-weight",
        type=float,
        default=0.1,
        help="CombinedReward weight for VelocityPlayerToBallReward (default: 0.1).",
    )
    parser.add_argument(
        "--state-mutator",
        type=str,
        choices=("kickoff", "random"),
        default="kickoff",
        help="Initial/reset state mutator: 'kickoff' (default) or 'random' (RandomStateMutator).",
    )
    return parser.parse_args(argv)


def _resolve_and_validate_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve mode/smoke defaults without overwriting explicit overrides and validate values."""
    if args.mode not in MODE_MAP:
        raise ValueError(f"--mode must be one of {tuple(MODE_MAP.keys())}, got {args.mode!r}.")

    smoke = bool(getattr(args, "smoke", False))
    num_envs = (64 if smoke else 2048) if args.num_envs is None else int(args.num_envs)
    total_steps = (4096 if smoke else 2_000_000) if args.total_steps is None else int(args.total_steps)
    rollout_steps = (16 if smoke else 32) if args.rollout_steps is None else int(args.rollout_steps)
    update_epochs = (2 if smoke else 4) if args.update_epochs is None else int(args.update_epochs)
    minibatch_size = (512 if smoke else 4096) if args.minibatch_size is None else int(args.minibatch_size)

    tick_skip = int(args.tick_skip)
    seed = int(args.seed)
    lr = float(args.lr)
    gamma = float(args.gamma)
    gae_lambda = float(args.gae_lambda)
    clip_coef = float(args.clip_coef)
    ent_coef = float(args.ent_coef)
    vf_coef = float(args.vf_coef)
    max_grad_norm = float(args.max_grad_norm)

    save_checkpoint_raw = getattr(args, "save_checkpoint", None)
    save_checkpoint: Optional[str] = None
    if save_checkpoint_raw is not None:
        save_checkpoint = str(save_checkpoint_raw).strip()
        if not save_checkpoint:
            raise ValueError("--save-checkpoint must be a non-empty path when provided.")

    resume_raw = getattr(args, "resume", None)
    resume: Optional[str] = None
    if resume_raw is not None:
        resume = str(resume_raw).strip()
        if not resume:
            raise ValueError("--resume must be a non-empty path when provided.")

    render_env_raw = getattr(args, "render_env", None)
    render_env: Optional[int] = None
    if render_env_raw is not None:
        render_env = int(render_env_raw)
        if not (0 <= render_env < num_envs):
            raise ValueError(
                f"--render-env must be in [0, {num_envs}), got {render_env}."
            )

    render_host = str(getattr(args, "render_host", "127.0.0.1")).strip()
    if not render_host:
        raise ValueError("--render-host must be a non-empty string.")
    render_port = int(getattr(args, "render_port", 9273))
    if not (1 <= render_port <= 65535):
        raise ValueError(f"--render-port must be in [1, 65535], got {render_port}.")

    compile_enabled = bool(getattr(args, "compile", False))
    compile_backend = str(getattr(args, "compile_backend", "inductor")).strip()
    if not compile_backend:
        raise ValueError("--compile-backend must be a non-empty string.")

    timeout_seconds = float(getattr(args, "timeout_seconds", 300.0))
    no_touch_timeout = float(getattr(args, "no_touch_timeout", 0.0))
    hidden_dim = int(getattr(args, "hidden_dim", 256))
    goal_weight = float(getattr(args, "goal_weight", 10.0))
    touch_weight = float(getattr(args, "touch_weight", 1.0))
    ball_goal_weight = float(getattr(args, "ball_goal_weight", 0.5))
    player_ball_weight = float(getattr(args, "player_ball_weight", 0.1))
    state_mutator = str(getattr(args, "state_mutator", "kickoff")).strip()
    if state_mutator not in ("kickoff", "random"):
        raise ValueError(
            f"--state-mutator must be 'kickoff' or 'random', got {state_mutator!r}."
        )

    if num_envs < 1:
        raise ValueError(f"--num-envs must be >= 1, got {num_envs}.")
    if total_steps < 1:
        raise ValueError(f"--total-steps must be >= 1, got {total_steps}.")
    if rollout_steps < 1:
        raise ValueError(f"--rollout-steps must be >= 1, got {rollout_steps}.")
    if tick_skip < 1:
        raise ValueError(f"--tick-skip must be >= 1, got {tick_skip}.")
    if update_epochs < 1:
        raise ValueError(f"--update-epochs must be >= 1, got {update_epochs}.")
    if minibatch_size < 1:
        raise ValueError(f"--minibatch-size must be >= 1, got {minibatch_size}.")
    if hidden_dim < 1:
        raise ValueError(f"--hidden-dim must be >= 1, got {hidden_dim}.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {lr}.")
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError(f"--gamma must be in [0, 1], got {gamma}.")
    if not math.isfinite(gae_lambda) or not (0.0 <= gae_lambda <= 1.0):
        raise ValueError(f"--gae-lambda must be in [0, 1], got {gae_lambda}.")
    if not math.isfinite(clip_coef) or clip_coef <= 0.0:
        raise ValueError(f"--clip-coef must be finite and > 0, got {clip_coef}.")
    if not math.isfinite(ent_coef) or ent_coef < 0.0:
        raise ValueError(f"--ent-coef must be finite and >= 0, got {ent_coef}.")
    if not math.isfinite(vf_coef) or vf_coef < 0.0:
        raise ValueError(f"--vf-coef must be finite and >= 0, got {vf_coef}.")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0.0:
        raise ValueError(f"--max-grad-norm must be finite and > 0, got {max_grad_norm}.")
    if not math.isfinite(timeout_seconds) or timeout_seconds < 0.0:
        raise ValueError(f"--timeout-seconds must be finite and >= 0, got {timeout_seconds}.")
    if not math.isfinite(no_touch_timeout) or no_touch_timeout < 0.0:
        raise ValueError(f"--no-touch-timeout must be finite and >= 0, got {no_touch_timeout}.")
    for name, val in (
        ("--goal-weight", goal_weight),
        ("--touch-weight", touch_weight),
        ("--ball-goal-weight", ball_goal_weight),
        ("--player-ball-weight", player_ball_weight),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}.")

    return argparse.Namespace(
        mode=args.mode,
        smoke=smoke,
        num_envs=num_envs,
        total_steps=total_steps,
        rollout_steps=rollout_steps,
        tick_skip=tick_skip,
        seed=seed,
        lr=lr,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_coef=clip_coef,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        update_epochs=update_epochs,
        minibatch_size=minibatch_size,
        max_grad_norm=max_grad_norm,
        device=args.device,
        save_checkpoint=save_checkpoint,
        resume=resume,
        render_env=render_env,
        render_host=render_host,
        render_port=render_port,
        compile=compile_enabled,
        compile_backend=compile_backend,
        timeout_seconds=timeout_seconds,
        no_touch_timeout=no_touch_timeout,
        hidden_dim=hidden_dim,
        goal_weight=goal_weight,
        touch_weight=touch_weight,
        ball_goal_weight=ball_goal_weight,
        player_ball_weight=player_ball_weight,
        state_mutator=state_mutator,
    )


def _load_and_validate_checkpoint(
    resume_path: Path,
    device: torch.device,
    cfg: argparse.Namespace,
    batch_size: int,
) -> Dict[str, Any]:
    """Load a ``weights_only=True`` checkpoint and validate compatibility before training."""
    if not resume_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")

    ckpt = torch.load(resume_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint format in {resume_path}: expected dict.")

    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "update",
        "global_steps",
        "env_steps",
        "total_touches",
        "total_goals",
        "config",
    }
    missing = required_keys - set(ckpt.keys())
    if missing:
        raise ValueError(f"Checkpoint {resume_path} missing required keys: {sorted(missing)}")

    ckpt_cfg = ckpt["config"]
    if not isinstance(ckpt_cfg, dict):
        raise ValueError(f"Checkpoint {resume_path} 'config' must be a dict.")

    ckpt_mode = ckpt_cfg.get("mode")
    if ckpt_mode != cfg.mode:
        raise ValueError(
            f"Checkpoint mode mismatch: checkpoint has mode={ckpt_mode!r}, requested {cfg.mode!r}."
        )

    ckpt_hidden_dim = int(ckpt_cfg.get("hidden_dim", cfg.hidden_dim))
    if ckpt_hidden_dim != cfg.hidden_dim:
        raise ValueError(
            f"Checkpoint hidden_dim mismatch: checkpoint has {ckpt_hidden_dim}, requested {cfg.hidden_dim}."
        )

    resumed_global_steps = int(ckpt["global_steps"])
    if resumed_global_steps >= cfg.total_steps:
        raise ValueError(
            f"--total-steps ({cfg.total_steps}) must exceed resumed global_steps ({resumed_global_steps})."
        )
    remaining_steps = cfg.total_steps - resumed_global_steps
    if remaining_steps < batch_size:
        raise ValueError(
            f"Remaining steps ({remaining_steps} = {cfg.total_steps} - {resumed_global_steps}) "
            f"must be >= batch_size ({batch_size}) to execute at least one resumed update."
        )

    return ckpt


def run_training(args: argparse.Namespace) -> Dict[str, float]:
    """Run pure-GPU PPO training and return summary metrics from the final update."""
    cfg = _resolve_and_validate_args(args)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run examples/train_ppo_gpu.py.")

    device = torch.device(cfg.device)
    if device.type != "cuda":
        raise ValueError(f"--device must be a CUDA device (e.g. 'cuda:0'), got {cfg.device!r}.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    team_size, cars_per_env = MODE_MAP[cfg.mode]
    n = cfg.num_envs
    c = cars_per_env
    t = cfg.rollout_steps
    batch_size = n * c * t
    effective_minibatch_size = min(cfg.minibatch_size, batch_size)

    ckpt: Optional[Dict[str, Any]] = None
    start_update = 0
    resumed_global_steps = 0
    resumed_env_steps = 0
    total_touches = 0.0
    total_goals = 0.0

    if cfg.resume is not None:
        ckpt = _load_and_validate_checkpoint(Path(cfg.resume), device, cfg, batch_size)
        start_update = int(ckpt["update"])
        resumed_global_steps = int(ckpt["global_steps"])
        resumed_env_steps = int(ckpt["env_steps"])
        total_touches = float(ckpt["total_touches"])
        total_goals = float(ckpt["total_goals"])
        additional_updates = (cfg.total_steps - resumed_global_steps) // batch_size
        target_updates = start_update + additional_updates
    else:
        target_updates = max(1, cfg.total_steps // batch_size)

    renderer: Optional[RocketSimVisRenderer] = None
    if cfg.render_env is not None:
        renderer = RocketSimVisRenderer(
            host=cfg.render_host,
            port=cfg.render_port,
            env_idx=cfg.render_env,
        )

    truncation_cond: Any
    if cfg.no_touch_timeout > 0.0:
        truncation_cond = AnyCondition(
            TimeoutCondition(timeout_seconds=cfg.timeout_seconds),
            NoTouchTimeoutCondition(timeout_seconds=cfg.no_touch_timeout),
        )
    else:
        truncation_cond = TimeoutCondition(timeout_seconds=cfg.timeout_seconds)

    if cfg.state_mutator == "random":
        state_mutator_obj: Any = RandomStateMutator(device=device)
    else:
        state_mutator_obj = KickoffMutator()

    try:
        env = RLGymCudaEnv(
            num_envs=n,
            team_size=team_size,
            cars_per_env=c,
            tick_skip=cfg.tick_skip,
            obs_builder=DefaultObs(zero_padding=None, device=device),
            action_parser=LookupTableAction(device=device),
            reward_fn=CombinedReward(
                (GoalReward(), cfg.goal_weight),
                (TouchReward(), cfg.touch_weight),
                (VelocityBallToGoalReward(), cfg.ball_goal_weight),
                (VelocityPlayerToBallReward(), cfg.player_ball_weight),
            ),
            state_mutator=state_mutator_obj,
            termination_cond=GoalCondition(),
            truncation_cond=truncation_cond,
            renderer=renderer,
            auto_reset=True,
            device=device,
        )
    except Exception:
        if renderer is not None:
            renderer.close()
        raise

    try:
        _, obs_dim = env.observation_space
        _, num_actions = env.action_space

        if ckpt is not None:
            ckpt_cfg = ckpt["config"]
            ckpt_obs_dim = int(ckpt_cfg.get("obs_dim", -1))
            ckpt_num_actions = int(ckpt_cfg.get("num_actions", -1))
            if ckpt_obs_dim != obs_dim:
                raise ValueError(
                    f"Checkpoint obs_dim mismatch: checkpoint has {ckpt_obs_dim}, environment has {obs_dim}."
                )
            if ckpt_num_actions != num_actions:
                raise ValueError(
                    f"Checkpoint num_actions mismatch: checkpoint has {ckpt_num_actions}, environment has {num_actions}."
                )

        raw_agent = ActorCritic(
            obs_dim=obs_dim, num_actions=num_actions, hidden_dim=cfg.hidden_dim
        ).to(device)
        optimizer = torch.optim.Adam(raw_agent.parameters(), lr=cfg.lr, eps=1e-5)

        if ckpt is not None:
            raw_agent.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if cfg.compile:
            env.obs_builder.build_obs = maybe_compile(  # type: ignore[method-assign]
                env.obs_builder.build_obs,
                enabled=True,
                backend=cfg.compile_backend,
            )
            env.reward_fn.get_rewards = maybe_compile(  # type: ignore[method-assign]
                env.reward_fn.get_rewards,
                enabled=True,
                backend=cfg.compile_backend,
            )
            agent: Any = maybe_compile(
                raw_agent,
                enabled=True,
                backend=cfg.compile_backend,
            )
        else:
            agent = raw_agent

        mark_cudagraph_step = (
            cfg.compile
            and cfg.compile_backend == "cudagraphs"
            and hasattr(torch, "compiler")
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        )

        # Pre-allocated GPU rollout buffers (zero host copies)
        obs_buf = torch.zeros((t, n, c, obs_dim), dtype=torch.float32, device=device)
        actions_buf = torch.zeros((t, n, c), dtype=torch.int64, device=device)
        logprobs_buf = torch.zeros((t, n, c), dtype=torch.float32, device=device)
        rewards_buf = torch.zeros((t, n, c), dtype=torch.float32, device=device)
        values_buf = torch.zeros((t, n, c), dtype=torch.float32, device=device)
        dones_buf = torch.zeros((t, n, c), dtype=torch.float32, device=device)
        advantages_buf = torch.zeros((t, n, c), dtype=torch.float32, device=device)

        touches_acc = torch.zeros((), dtype=torch.int64, device=device)
        goals_acc = torch.zeros((), dtype=torch.int64, device=device)

        next_obs, _ = env.reset()
        next_done = torch.zeros((n, c), dtype=torch.float32, device=device)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        rollout_start_ev = torch.cuda.Event(enable_timing=True)
        rollout_end_ev = torch.cuda.Event(enable_timing=True)
        update_end_ev = torch.cuda.Event(enable_timing=True)

        device_name = torch.cuda.get_device_name(device)
        print(
            f"RLGym-CUDA Pure-GPU PPO | device={device_name} ({device}) | mode={cfg.mode} "
            f"(N={n}, C={c}, T={t}, batch={batch_size}, mb={effective_minibatch_size}, "
            f"epochs={cfg.update_epochs}, updates={target_updates}, obs_dim={obs_dim}, actions={num_actions})"
        )

        summary: Dict[str, float] = {}
        last_update = start_update
        global_steps = resumed_global_steps
        global_env_steps = resumed_env_steps

        for update in range(start_update + 1, target_updates + 1):
            touches_acc.zero_()
            goals_acc.zero_()

            rollout_start_ev.record()

            # Zero host-sync rollout loop: no .item(), .cpu(), or torch.cuda.synchronize() inside.
            agent.eval()
            for step in range(t):
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                if mark_cudagraph_step:
                    torch.compiler.cudagraph_mark_step_begin()

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(
                        next_obs.reshape(n * c, obs_dim)
                    )

                action_nc = action.reshape(n, c)
                values_buf[step] = value.reshape(n, c)
                actions_buf[step] = action_nc
                logprobs_buf[step] = logprob.reshape(n, c)

                next_obs, reward, terminated, truncated, info = env.step(action_nc)
                if renderer is not None:
                    env.render()
                rewards_buf[step] = reward
                next_done = (terminated | truncated).unsqueeze(1).expand(n, c).to(dtype=torch.float32)

                touches_acc.add_(info["delta_touches"].sum())
                goals_acc.add_(info["is_goal"].sum())

            rollout_end_ev.record()

            # Vectorized GAE completely on GPU
            with torch.no_grad():
                if mark_cudagraph_step:
                    torch.compiler.cudagraph_mark_step_begin()
                next_value = agent.get_value(next_obs.reshape(n * c, obs_dim)).reshape(n, c)
                lastgaelam = torch.zeros((n, c), dtype=torch.float32, device=device)
                for step in reversed(range(t)):
                    if step == t - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[step + 1]
                        nextvalues = values_buf[step + 1]
                    delta = rewards_buf[step] + cfg.gamma * nextvalues * nextnonterminal - values_buf[step]
                    lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                    advantages_buf[step] = lastgaelam
                returns_buf = advantages_buf + values_buf

            # Flatten rollout batch on GPU
            b_obs = obs_buf.reshape(batch_size, obs_dim)
            b_logprobs = logprobs_buf.reshape(batch_size)
            b_actions = actions_buf.reshape(batch_size)
            b_advantages = advantages_buf.reshape(batch_size)
            b_returns = returns_buf.reshape(batch_size)

            # Mini-batch PPO update on GPU
            agent.train()
            policy_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            value_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            entropy_sum = torch.zeros((), dtype=torch.float32, device=device)
            mb_count = 0

            for _ in range(cfg.update_epochs):
                b_inds = torch.randperm(batch_size, device=device)
                for start in range(0, batch_size, effective_minibatch_size):
                    end = start + effective_minibatch_size
                    mb_inds = b_inds[start:end]

                    if mark_cudagraph_step:
                        torch.compiler.cudagraph_mark_step_begin()

                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds],
                        b_actions[mb_inds],
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_adv = b_advantages[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                    entropy_loss = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(raw_agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    policy_loss_sum.add_(pg_loss.detach())
                    value_loss_sum.add_(v_loss.detach())
                    entropy_sum.add_(entropy_loss.detach())
                    mb_count += 1

            mean_policy_loss = policy_loss_sum / float(mb_count)
            mean_value_loss = value_loss_sum / float(mb_count)
            mean_entropy = entropy_sum / float(mb_count)
            mean_reward_tensor = rewards_buf.mean()

            update_end_ev.record()
            torch.cuda.synchronize(device)

            if not (
                bool(torch.isfinite(mean_policy_loss).all())
                and bool(torch.isfinite(mean_value_loss).all())
                and bool(torch.isfinite(mean_entropy).all())
                and bool(torch.isfinite(mean_reward_tensor).all())
                and bool(torch.isfinite(rewards_buf).all())
            ):
                raise RuntimeError(f"Non-finite training metric detected at update {update}.")

            rollout_time = max(rollout_start_ev.elapsed_time(rollout_end_ev) / 1000.0, 1e-9)
            update_total_time = max(rollout_start_ev.elapsed_time(update_end_ev) / 1000.0, 1e-9)

            sps_env = float(batch_size) / rollout_time
            sps_train = float(batch_size) / update_total_time
            mean_reward = float(mean_reward_tensor.item())
            touches = float(touches_acc.item())
            goals = float(goals_acc.item())
            policy_loss_val = float(mean_policy_loss.item())
            value_loss_val = float(mean_value_loss.item())
            entropy_val = float(mean_entropy.item())
            vram_mb = float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

            total_touches += touches
            total_goals += goals
            last_update = update
            global_steps = resumed_global_steps + (update - start_update) * batch_size
            global_env_steps = resumed_env_steps + (update - start_update) * n * t

            print(
                f"update={update:4d}/{target_updates} | global_steps={global_steps:9d} | "
                f"sps_env={sps_env:10,.0f} | sps_train={sps_train:10,.0f} | "
                f"mean_reward={mean_reward:+.5f} | touches={int(touches):5d} | goals={int(goals):4d} | "
                f"policy_loss={policy_loss_val:+.5f} | value_loss={value_loss_val:.5f} | "
                f"entropy={entropy_val:.4f} | vram_mb={vram_mb:.1f}"
            )

            summary = {
                "updates": float(update),
                "global_steps": float(global_steps),
                "env_steps": float(global_env_steps),
                "sps_env": sps_env,
                "sps_train": sps_train,
                "mean_reward": mean_reward,
                "touches": touches,
                "goals": goals,
                "total_touches": total_touches,
                "total_goals": total_goals,
                "policy_loss": policy_loss_val,
                "value_loss": value_loss_val,
                "entropy": entropy_val,
                "vram_mb": vram_mb,
                "peak_vram_mb": peak_vram_mb,
            }

        if cfg.save_checkpoint is not None:
            ckpt_path = Path(cfg.save_checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_payload = {
                "model_state_dict": raw_agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "update": int(last_update),
                "global_steps": int(global_steps),
                "env_steps": int(global_env_steps),
                "total_touches": float(total_touches),
                "total_goals": float(total_goals),
                "config": {
                    "mode": str(cfg.mode),
                    "obs_dim": int(obs_dim),
                    "num_actions": int(num_actions),
                    "hidden_dim": int(cfg.hidden_dim),
                    "lr": float(cfg.lr),
                    "gamma": float(cfg.gamma),
                    "gae_lambda": float(cfg.gae_lambda),
                    "clip_coef": float(cfg.clip_coef),
                    "ent_coef": float(cfg.ent_coef),
                    "vf_coef": float(cfg.vf_coef),
                    "tick_skip": int(cfg.tick_skip),
                    "seed": int(cfg.seed),
                    "timeout_seconds": float(cfg.timeout_seconds),
                    "state_mutator": str(cfg.state_mutator),
                },
            }
            torch.save(ckpt_payload, ckpt_path)

        return summary
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
