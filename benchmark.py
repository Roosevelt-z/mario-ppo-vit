"""Reproduce the paired action-temperature experiment on a local checkpoint."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from config import Config
from envs import make_env
from net import ActorCritic


@torch.inference_mode()
def evaluate(model, envs, device, log, split, temperature, first_seed, episodes):
    wins = 0
    for start in range(first_seed, first_seed + episodes, len(envs)):
        batch = envs[:min(len(envs), first_seed + episodes - start)]
        states = [env.reset(seed=42)[0] for env in batch]
        rngs = [torch.Generator(device=device).manual_seed(start + j) for j in range(len(batch))]
        active = set(range(len(batch)))
        distances = [0] * len(batch)
        rewards = [0.0] * len(batch)
        deviations = [0] * len(batch)
        step = 0
        # Keep the batch shape fixed as episodes finish, as in the original evaluation.
        while active:
            step += 1
            logits, _ = model(torch.as_tensor(np.stack(states), device=device))
            probs = torch.distributions.Categorical(logits=logits / temperature).probs
            actions = torch.cat([
                torch.multinomial(row, 1, generator=rng) for row, rng in zip(probs, rngs)
            ]).tolist()
            modes = logits.argmax(1).tolist()
            for j in sorted(active):
                states[j], reward, terminated, truncated, info = batch[j].step(actions[j])
                distances[j] = max(distances[j], int(info["x_pos"]))
                rewards[j] += reward
                deviations[j] += int(actions[j] != modes[j])
                cleared = int(info["flag_get"])
                if terminated or truncated or cleared:
                    wins += cleared
                    active.remove(j)
                    log.writerow((split, temperature, 42, start + j, cleared, distances[j],
                                  rewards[j], step, deviations[j]))
    print(f"{split} T={temperature} clears={wins}/{episodes}", flush=True)
    return wins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episodes", type=int, default=60, help="Episodes per condition (1–60).")
    parser.add_argument("--output", type=Path, default=Path("runs/temperature.csv"))
    args = parser.parse_args()
    if not 1 <= args.episodes <= 60:
        parser.error("Choose between 1 and 60 paired seeds.")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config(**checkpoint["config"])
    model = ActorCritic(checkpoint["num_actions"], image_size=cfg.image_size,
                        in_channels=cfg.frame_stack).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    print(f"level={cfg.env_id} steps={checkpoint['steps']} device={args.device}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        envs = []
        for _ in range(min(10, args.episodes)):
            env = make_env(cfg)
            stack.callback(env.close)
            envs.append(env)
        stream = stack.enter_context(args.output.open("x", newline="", encoding="utf-8"))
        log = csv.writer(stream)
        log.writerow(("split", "temperature", "env_seed", "action_seed", "cleared",
                      "max_x", "return", "decisions", "non_argmax"))

        def run(split, temperature, first_seed):
            wins = evaluate(model, envs, args.device, log, split, temperature, first_seed, args.episodes)
            stream.flush()
            return wins

        scores = {t: run("comparison", t, 52000) for t in (1.0, 0.5, 0.25)}
        selected = max((0.5, 0.25), key=scores.get)
        for t in (1.0, selected):
            run("fresh", t, 63000)


if __name__ == "__main__":
    main()
