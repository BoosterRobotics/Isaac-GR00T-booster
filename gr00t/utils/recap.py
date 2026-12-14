"""Binary-outcome RECAP targets and losses, matching origin/main b9c0069."""

import torch
import torch.nn.functional as F


def recap_return_target(
    outcome: str, step_index: int, episode_length: int, max_episode_length: int
) -> float:
    if episode_length < 1 or max_episode_length < episode_length:
        raise ValueError("RECAP requires positive episode lengths and a valid maximum length")
    if not 0 <= step_index < episode_length:
        raise ValueError("RECAP step index is outside the episode")
    if outcome.strip().lower() == "failure":
        return -1.0
    return -max(0, episode_length - step_index - 1) / max_episode_length


def recap_condition_id(condition: str | int) -> int:
    conditions = {"unconditional": -1, "negative": 0, "positive": 1}
    if isinstance(condition, str):
        if condition not in conditions:
            raise ValueError("recap_condition must be positive, negative, or unconditional")
        return conditions[condition]
    if isinstance(condition, bool) or not isinstance(condition, int) or condition not in (-1, 0, 1):
        raise ValueError("recap_condition must be -1, 0, or 1")
    return condition


def compute_recap_losses(
    policy_loss: torch.Tensor,
    value_pred: torch.Tensor,
    return_target: torch.Tensor,
    *,
    value_loss_coef: float,
    advantage_threshold: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if not 0 <= value_loss_coef < float("inf"):
        raise ValueError("recap_value_loss_coef must be finite and non-negative")
    value_pred = value_pred.float().reshape(-1)
    return_target = return_target.to(device=value_pred.device, dtype=torch.float32).reshape(-1)
    if not value_pred.numel() or value_pred.numel() != return_target.numel():
        raise ValueError("RECAP value predictions and returns must have equal nonzero batch sizes")
    if not torch.all((return_target >= -1.0) & (return_target <= 0.0)):
        raise ValueError("RECAP normalized returns must be in [-1, 0]")
    value_loss = F.smooth_l1_loss(value_pred, return_target)
    metrics = {
        "recap_value_loss": value_loss.detach(),
        "recap_value_mae": (value_pred - return_target).abs().mean().detach(),
        "recap_value_mean": value_pred.detach().mean(),
        "recap_return_mean": return_target.detach().mean(),
        "recap_positive_advantage_fraction": (
            (return_target - value_pred.detach()) > float(advantage_threshold)
        )
        .float()
        .mean(),
    }
    return policy_loss + float(value_loss_coef) * value_loss, metrics
