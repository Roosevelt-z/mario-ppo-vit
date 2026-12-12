import argparse
import csv
import json
import random
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from config import Config
from envs import make_vec_env
from evaluate import evaluate_checkpoints
from net import ActorCritic
from ppo import ppo_update
from rollout import EpisodeTracker, collect_rollout, compute_gae


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Mario ViT with vectorized PPO.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--sync-envs", action="store_true", help="Use SyncVectorEnv instead of AsyncVectorEnv.")
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--rollout-steps", type=int, default=128, help="Steps per environment per rollout.")
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--no-lr-anneal", action="store_true", help="Keep learning rate constant.")
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument(
        "--value-coef", type=float,
        help="Critic loss weight. Defaults to 0.25, or the saved weight when resuming.",
    )
    parser.add_argument(
        "--reward-divisor", type=float,
        help="Divide rewards used by GAE. Defaults to 50.0, or the saved divisor when resuming.",
    )
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--max-stuck-steps", type=int, default=80)
    parser.add_argument("--resume", type=Path, help="Restore model and Adam state from a checkpoint.")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--save-at", type=int, nargs="+", default=[], metavar="STEP")
    parser.add_argument("--eval-episodes", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if min(
        args.num_envs, args.total_steps, args.rollout_steps, args.minibatch_size,
        args.update_epochs, args.checkpoint_every,
    ) < 1 or args.learning_rate <= 0:
        parser.error("Env count, steps, batch sizes, epochs, checkpoint interval and learning rate must be positive.")
    if any(step < 1 or step > args.total_steps for step in args.save_at):
        parser.error("--save-at steps must be between 1 and --total-steps.")
    if not np.isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("--entropy-coef must be finite and nonnegative.")
    if args.value_coef is not None and (not np.isfinite(args.value_coef) or args.value_coef < 0):
        parser.error("--value-coef must be finite and nonnegative.")
    if args.reward_divisor is not None and (
        not np.isfinite(args.reward_divisor) or args.reward_divisor <= 0
    ):
        parser.error("--reward-divisor must be finite and positive.")
    if args.target_kl is not None and args.target_kl <= 0:
        args.target_kl = None
    if args.max_stuck_steps < 0:
        parser.error("--max-stuck-steps must be nonnegative.")
    if args.eval_episodes < 0:
        parser.error("--eval-episodes must be nonnegative.")
    args.save_at = sorted(set(args.save_at))
    return args


def save_checkpoint(
    path, model, optimizer, cfg, num_actions, steps, update, *, reward_divisor=50.0, value_coef=0.25
):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
            "num_actions": num_actions,
            "reward_divisor": reward_divisor,
            "value_coef": value_coef,
            "steps": steps,
            "update": update,
        },
        temporary,
    )
    temporary.replace(path)


def main():
    args = parse_args()
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    cfg = (
        Config(**checkpoint["config"])
        if checkpoint is not None
        else Config(max_stuck_steps=args.max_stuck_steps)
    )
    initial_steps = checkpoint["steps"] if checkpoint is not None else 0
    initial_update = checkpoint["update"] if checkpoint is not None else 0
    if args.value_coef is None:
        args.value_coef = checkpoint.get("value_coef", 0.25) if checkpoint is not None else 0.25
    saved_divisor = checkpoint.get("reward_divisor", 50.0) if checkpoint is not None else 50.0
    if args.reward_divisor is None:
        args.reward_divisor = saved_divisor
    elif checkpoint is not None and args.reward_divisor != saved_divisor:
        raise SystemExit(f"Resuming this Critic requires --reward-divisor {saved_divisor}.")
    if args.total_steps <= initial_steps or any(step <= initial_steps for step in args.save_at):
        raise SystemExit("--total-steps and all --save-at values must exceed the checkpoint step.")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a GPU.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if cuda_available else "cpu"
    device = torch.device(device_name)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    run_dir = args.output_dir / stamp
    run_dir.mkdir(parents=True)
    run_config = {
        **vars(args),
        "output_dir": str(args.output_dir),
        "resume": str(args.resume) if args.resume else None,
        "initial_steps": initial_steps,
        "device": str(device),
    }
    (run_dir / "config.json").write_text(
        json.dumps({"environment": asdict(cfg), "training": run_config}, indent=2) + "\n",
        encoding="utf-8",
    )

    vec_env = make_vec_env(cfg, args.num_envs, asynchronous=not args.sync_envs)
    try:
        num_actions = vec_env.single_action_space.n
        model = ActorCritic(
            num_actions, image_size=cfg.image_size, in_channels=cfg.frame_stack
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5)
        if checkpoint is not None:
            if checkpoint["num_actions"] != num_actions:
                raise ValueError("Checkpoint action count does not match the environment.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
            print(f"Resuming from step {initial_steps} in {args.resume}", flush=True)

        obs, _ = vec_env.reset(seed=cfg.seed)
        tracker = EpisodeTracker(args.num_envs)
        print(
            f"Training on {device} with {args.num_envs} envs "
            f"({'sync' if args.sync_envs or args.num_envs == 1 else 'async'}); "
            f"batch={args.num_envs * args.rollout_steps}; output: {run_dir.resolve()}",
            flush=True,
        )

        steps, update = initial_steps, initial_update
        episodes = clears = best_x_ever = 0
        recent_returns = deque(maxlen=20)
        recent_max_x = deque(maxlen=20)
        archived_steps = set(args.save_at)
        saved_archived = set()
        start_time = time.perf_counter()

        metrics_header = (
            "update", "steps", "episodes", "clears", "mean_return_20", "mean_max_x_20",
            "best_x", "lr", "sps", "loss", "policy_loss", "value_loss",
            "entropy", "approx_kl", "clip_fraction", "explained_variance",
        )
        with (run_dir / "updates.csv").open("w", newline="", encoding="utf-8") as updates_file, \
             (run_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes_file:
            updates_log = csv.DictWriter(updates_file, fieldnames=metrics_header)
            episodes_log = csv.writer(episodes_file)
            updates_log.writeheader()
            episodes_log.writerow(("episode", "steps", "length", "return", "max_x", "cleared"))

            while steps < args.total_steps:
                if not args.no_lr_anneal:
                    frac = max(0.0, 1.0 - (steps - initial_steps) / max(1, args.total_steps - initial_steps))
                    current_lr = args.learning_rate * (0.1 + 0.9 * frac)
                else:
                    current_lr = args.learning_rate
                for group in optimizer.param_groups:
                    group["lr"] = current_lr

                remaining_per_env = max(1, (args.total_steps - steps + args.num_envs - 1) // args.num_envs)
                rollout_len = min(args.rollout_steps, remaining_per_env)

                batch, obs, completed = collect_rollout(
                    vec_env, model, obs, rollout_len, device, tracker
                )
                advantages, returns = compute_gae(batch, reward_divisor=args.reward_divisor)
                metrics = ppo_update(
                    model, optimizer, batch, advantages, returns,
                    update_epochs=args.update_epochs,
                    minibatch_size=args.minibatch_size,
                    value_coef=args.value_coef,
                    entropy_coef=args.entropy_coef,
                    target_kl=args.target_kl,
                )

                for rec in completed:
                    episodes += 1
                    clears += int(rec.cleared)
                    if rec.max_x > best_x_ever:
                        best_x_ever = rec.max_x
                    recent_returns.append(rec.total_return)
                    recent_max_x.append(rec.max_x)
                    episodes_log.writerow(
                        (episodes, steps + rec.step_offset, rec.length, rec.total_return, rec.max_x, int(rec.cleared))
                    )

                steps += rollout_len * args.num_envs
                update += 1
                elapsed = max(time.perf_counter() - start_time, 1e-6)
                sps = (steps - initial_steps) / elapsed
                mean_return = sum(recent_returns) / len(recent_returns) if recent_returns else None
                mean_max_x = sum(recent_max_x) / len(recent_max_x) if recent_max_x else None

                updates_log.writerow(
                    dict(
                        update=update,
                        steps=steps,
                        episodes=episodes,
                        clears=clears,
                        mean_return_20=mean_return,
                        mean_max_x_20=mean_max_x,
                        best_x=best_x_ever,
                        lr=current_lr,
                        sps=sps,
                        **metrics,
                    )
                )
                updates_file.flush()
                episodes_file.flush()

                ret_str = f"{mean_return:.1f}" if mean_return is not None else "n/a"
                x_str = f"{mean_max_x:.0f}" if mean_max_x is not None else "n/a"
                print(
                    f"upd={update:4d} steps={steps:7d}/{args.total_steps} ep={episodes:4d} clr={clears} "
                    f"ret20={ret_str:>6} x20={x_str:>4} best_x={best_x_ever:4d} "
                    f"vloss={metrics['value_loss']:.3f} ev={metrics['explained_variance']:+.2f} "
                    f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f} sps={sps:.0f}",
                    flush=True,
                )

                finished = steps >= args.total_steps
                if update == initial_update + 1 or update % args.checkpoint_every == 0 or finished:
                    save_checkpoint(
                        run_dir / "latest.pt", model, optimizer, cfg, num_actions, steps, update,
                        reward_divisor=args.reward_divisor, value_coef=args.value_coef,
                    )
                for target_step in archived_steps - saved_archived:
                    if steps >= target_step:
                        path = run_dir / f"step_{target_step}.pt"
                        save_checkpoint(
                            path, model, optimizer, cfg, num_actions, steps, update,
                            reward_divisor=args.reward_divisor, value_coef=args.value_coef,
                        )
                        saved_archived.add(target_step)
                        print(f"Saved checkpoint: {path}", flush=True)
    finally:
        vec_env.close()

    if args.eval_episodes:
        checkpoints = [args.resume] if args.resume else []
        checkpoints.extend(run_dir / f"step_{step}.pt" for step in sorted(saved_archived))
        if args.total_steps not in saved_archived and (run_dir / "latest.pt").exists():
            checkpoints.append(run_dir / "latest.pt")
        evaluate_checkpoints(run_dir, checkpoints, device, args.eval_episodes)


if __name__ == "__main__":
    main()
