from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class EpisodeRecord:
    step_offset: int
    length: int
    total_return: float
    max_x: int
    cleared: bool


class EpisodeTracker:
    """Track per-environment episode statistics across vectorized rollouts."""

    def __init__(self, num_envs: int):
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.lengths = np.zeros(num_envs, dtype=np.int64)
        self.max_x = np.zeros(num_envs, dtype=np.int64)


@dataclass
class Rollout:
    """One batch of vectorized transitions of shape (T, N, ...)."""

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    old_log_probs: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


@torch.no_grad()
def collect_rollout(
    vec_env,
    model,
    obs: np.ndarray,
    num_steps: int,
    device: torch.device,
    tracker: EpisodeTracker | None = None,
) -> tuple[Rollout, np.ndarray, list[EpisodeRecord]]:
    """Collect num_steps vectorized decisions per env and return batch, next obs, and finished episodes."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")

    num_envs = obs.shape[0]
    if tracker is None:
        tracker = EpisodeTracker(num_envs)

    obs_buf = np.empty((num_steps, *obs.shape), dtype=obs.dtype)
    actions_buf = torch.empty((num_steps, num_envs), dtype=torch.long, device=device)
    rewards_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
    log_probs_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
    values_buf = torch.empty((num_steps, num_envs), dtype=torch.float32, device=device)
    terminated_buf = np.zeros((num_steps, num_envs), dtype=np.bool_)
    truncated_buf = np.zeros((num_steps, num_envs), dtype=np.bool_)

    bootstrap_steps: list[int] = []
    bootstrap_envs: list[int] = []
    bootstrap_observations: list[np.ndarray] = []
    completed: list[EpisodeRecord] = []

    model.eval()
    for step in range(num_steps):
        obs_buf[step] = obs
        obs_tensor = torch.as_tensor(obs, device=device)
        action, old_log_prob, _, value = model.get_action_and_value(obs_tensor)

        next_obs, reward, terminated, truncated, infos = vec_env.step(action.cpu().numpy())

        actions_buf[step] = action
        rewards_buf[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
        log_probs_buf[step] = old_log_prob
        values_buf[step] = value
        terminated_buf[step] = terminated
        truncated_buf[step] = truncated

        has_final_info = "final_info" in infos and "_final_info" in infos
        has_final_obs = "final_observation" in infos and "_final_observation" in infos

        for env_idx in range(num_envs):
            term_i = bool(terminated[env_idx])
            trunc_i = bool(truncated[env_idx])
            done_i = term_i or trunc_i

            if done_i and has_final_info and infos["_final_info"][env_idx]:
                step_info = infos["final_info"][env_idx]
                x_i = int(step_info.get("x_pos", 0))
                cleared_i = bool(step_info.get("flag_get", False))
            else:
                x_i = int(infos["x_pos"][env_idx]) if "x_pos" in infos else 0
                cleared_i = bool(infos["flag_get"][env_idx]) if "flag_get" in infos else False

            tracker.returns[env_idx] += float(reward[env_idx])
            tracker.lengths[env_idx] += 1
            if x_i > tracker.max_x[env_idx]:
                tracker.max_x[env_idx] = x_i

            if done_i:
                completed.append(
                    EpisodeRecord(
                        step_offset=(step + 1) * num_envs,
                        length=int(tracker.lengths[env_idx]),
                        total_return=float(tracker.returns[env_idx]),
                        max_x=int(tracker.max_x[env_idx]),
                        cleared=cleared_i,
                    )
                )
                tracker.returns[env_idx] = 0.0
                tracker.lengths[env_idx] = 0
                tracker.max_x[env_idx] = 0

            # Bootstrap truncated episodes from their true pre-reset final frame,
            # and bootstrap rollout boundaries for still-running episodes.
            if not term_i and trunc_i:
                final_obs = (
                    infos["final_observation"][env_idx]
                    if has_final_obs and infos["_final_observation"][env_idx]
                    else next_obs[env_idx]
                )
                bootstrap_steps.append(step)
                bootstrap_envs.append(env_idx)
                bootstrap_observations.append(np.array(final_obs, copy=True))
            elif not term_i and not trunc_i and step == num_steps - 1:
                bootstrap_steps.append(step)
                bootstrap_envs.append(env_idx)
                bootstrap_observations.append(np.array(next_obs[env_idx], copy=True))

        obs = next_obs

    terminated_tensor = torch.as_tensor(terminated_buf, dtype=torch.bool, device=device)
    truncated_tensor = torch.as_tensor(truncated_buf, dtype=torch.bool, device=device)

    next_values = torch.zeros_like(values_buf)
    if num_steps > 1:
        next_values[:-1] = values_buf[1:]
    next_values.masked_fill_(terminated_tensor, 0.0)

    if bootstrap_observations:
        boundary_batch = torch.as_tensor(np.stack(bootstrap_observations), device=device)
        boundary_values = model.get_value(boundary_batch)
        next_values[bootstrap_steps, bootstrap_envs] = boundary_values

    rollout = Rollout(
        observations=torch.as_tensor(obs_buf, device=device),
        actions=actions_buf,
        rewards=rewards_buf,
        old_log_probs=log_probs_buf,
        values=values_buf,
        next_values=next_values,
        terminated=terminated_tensor,
        truncated=truncated_tensor,
    )
    return rollout, obs, completed


@torch.no_grad()
def compute_gae(
    rollout: Rollout,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    *,
    reward_divisor: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return advantages and Critic targets of shape (T, N) in scaled reward units."""
    scaled_rewards = rollout.rewards / reward_divisor
    deltas = scaled_rewards + gamma * rollout.next_values - rollout.values
    continues = ~(rollout.terminated | rollout.truncated)
    advantages = torch.empty_like(deltas)
    advantage = torch.zeros_like(deltas[0])
    discount = gamma * gae_lambda

    for step in range(deltas.shape[0] - 1, -1, -1):
        advantage = deltas[step] + discount * continues[step] * advantage
        advantages[step] = advantage

    returns = advantages + rollout.values
    return advantages, returns
