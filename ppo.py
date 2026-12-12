import torch
from torch.nn import functional as F

from rollout import Rollout


def clipped_policy_loss(new_log_probs, old_log_probs, advantages, clip_coef=0.2):
    """Return the scalar PPO policy loss for a batch of sampled actions."""
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def ppo_update(
    model,
    optimizer,
    rollout: Rollout,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    *,
    update_epochs: int = 4,
    minibatch_size: int = 128,
    clip_coef: float = 0.2,
    value_coef: float = 0.25,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    target_kl: float | None = 0.03,
) -> dict[str, float]:
    """Update the model on a fixed rollout with Huber critic loss and decoupled grad clipping."""
    if min(update_epochs, minibatch_size) < 1:
        raise ValueError("update_epochs and minibatch_size must be positive")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if advantages.shape != rollout.actions.shape or returns.shape != rollout.actions.shape:
        raise ValueError(
            f"Expected advantages and returns with shape {tuple(rollout.actions.shape)}"
        )

    obs_flat = rollout.observations.reshape(-1, *rollout.observations.shape[-3:])
    actions_flat = rollout.actions.reshape(-1)
    old_log_probs_flat = rollout.old_log_probs.reshape(-1).detach()
    old_values_flat = rollout.values.reshape(-1).detach()
    returns_flat = returns.reshape(-1).detach()
    advantages_flat = advantages.reshape(-1).detach()

    num_samples = actions_flat.shape[0]
    if num_samples < 1:
        raise ValueError("The rollout must contain at least one transition")

    with torch.no_grad():
        y_var = returns_flat.var(correction=0)
        if y_var.item() > 1e-8:
            explained_var = (
                1.0 - (returns_flat - old_values_flat).var(correction=0) / (y_var + 1e-8)
            ).item()
        else:
            explained_var = 0.0

    model.train()
    device = obs_flat.device
    metric_names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
    metric_totals = torch.zeros(len(metric_names), device=device)
    total_seen = 0

    has_decoupled_params = hasattr(model, "actor_parameters") and hasattr(model, "critic_parameters")
    has_split_heads = (
        hasattr(model, "backbone") and hasattr(model, "actor") and hasattr(model, "critic")
    )

    for _ in range(update_epochs):
        order = torch.randperm(num_samples, device=device)
        epoch_kl_sum = 0.0
        epoch_count = 0

        for indices in order.split(minibatch_size):
            _, new_log_probs, entropy, values = model.get_action_and_value(
                obs_flat[indices], action=actions_flat[indices]
            )
            batch_old_log_probs = old_log_probs_flat[indices]
            mb_adv = advantages_flat[indices]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(correction=0) + 1e-8)

            policy_loss = clipped_policy_loss(
                new_log_probs, batch_old_log_probs, mb_adv, clip_coef
            )
            value_loss = F.huber_loss(values, returns_flat[indices], delta=1.0)
            mean_entropy = entropy.mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * mean_entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if has_decoupled_params:
                torch.nn.utils.clip_grad_norm_(
                    model.actor_parameters(), max_grad_norm, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    model.critic_parameters(), max_grad_norm, error_if_nonfinite=True
                )
            elif has_split_heads:
                torch.nn.utils.clip_grad_norm_(
                    model.backbone.parameters(), max_grad_norm, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    model.actor.parameters(), max_grad_norm, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    model.critic.parameters(), max_grad_norm, error_if_nonfinite=True
                )
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm, error_if_nonfinite=True
                )
            optimizer.step()

            with torch.no_grad():
                log_ratio = new_log_probs - batch_old_log_probs
                ratio_delta = torch.expm1(log_ratio)
                approx_kl = (ratio_delta - log_ratio).mean()
                clip_fraction = (ratio_delta.abs() > clip_coef).float().mean()
                metrics = torch.stack(
                    (loss, policy_loss, value_loss, mean_entropy, approx_kl, clip_fraction)
                )
                count = indices.numel()
                metric_totals.add_(metrics, alpha=count)
                total_seen += count
                epoch_kl_sum += approx_kl.item() * count
                epoch_count += count

        if target_kl is not None and epoch_count > 0:
            if (epoch_kl_sum / epoch_count) > 1.5 * target_kl:
                break

    metric_means = (metric_totals / max(total_seen, 1)).tolist()
    result = dict(zip(metric_names, metric_means))
    result["explained_variance"] = explained_var
    return result
