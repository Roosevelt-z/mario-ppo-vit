import csv
from statistics import mean

import torch

from config import Config
from envs import make_env
from net import ActorCritic


@torch.inference_mode()
def evaluate_checkpoints(run_dir, checkpoints, device, episodes, *, seed_start=10_000):
    with (run_dir / "evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(("steps", "seed", "return", "max_x_pos", "cleared"))
        for path in checkpoints:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            cfg = Config(**checkpoint["config"])
            model = ActorCritic(
                checkpoint["num_actions"], image_size=cfg.image_size, in_channels=cfg.frame_stack
            ).to(device)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            env = make_env(cfg)
            distances = []
            returns = []
            clears = 0
            try:
                for seed in range(seed_start, seed_start + episodes):
                    torch.manual_seed(seed)
                    obs, info = env.reset(seed=seed)
                    total_reward = 0.0
                    max_x = info.get("x_pos", 0)
                    cleared = False
                    terminated = truncated = False
                    while not (terminated or truncated or cleared):
                        obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
                        action, _, _, _ = model.get_action_and_value(obs_tensor)
                        obs, reward, terminated, truncated, info = env.step(action.item())
                        total_reward += reward
                        max_x = max(max_x, info["x_pos"])
                        cleared = bool(info["flag_get"])
                    distances.append(max_x)
                    returns.append(total_reward)
                    clears += cleared
                    log.writerow((checkpoint["steps"], seed, total_reward, max_x, int(cleared)))
                    file.flush()

                # Deterministic greedy (argmax) check on the same environment.
                obs, info = env.reset(seed=seed_start)
                greedy_return = 0.0
                greedy_x = info.get("x_pos", 0)
                greedy_cleared = False
                terminated = truncated = False
                while not (terminated or truncated or greedy_cleared):
                    obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
                    logits, _ = model(obs_tensor)
                    action = int(logits.argmax(dim=-1).item())
                    obs, reward, terminated, truncated, info = env.step(action)
                    greedy_return += reward
                    greedy_x = max(greedy_x, info["x_pos"])
                    greedy_cleared = bool(info["flag_get"])
            finally:
                env.close()

            print(
                f"evaluation steps={checkpoint['steps']} episodes={episodes} "
                f"mean_return={mean(returns):.1f} mean_max_x={mean(distances):.1f} "
                f"best_x={max(distances)} clears={clears}/{episodes} | "
                f"greedy_return={greedy_return:.1f} greedy_x={greedy_x} greedy_cleared={int(greedy_cleared)}",
                flush=True,
            )
