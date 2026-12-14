from gr00t.experiment.trainer import compute_awr_losses, compute_recap_losses
import torch


def test_awr_warmup_only_trains_value():
    parent = torch.tensor(2.0, requires_grad=True)
    per_sample = torch.tensor([1.0, 3.0], requires_grad=True)
    value = torch.tensor([0.0, 0.5], requires_grad=True)
    total, metrics = compute_awr_losses(
        parent,
        per_sample,
        value,
        torch.tensor([500.0, -500.0]),
        torch.tensor([1.0, 0.0]),
        global_step=999,
        beta=0.5,
        value_loss_coef=0.5,
        bc_loss_coef=0.1,
        max_weight=20.0,
        critic_warmup_steps=1000,
        reward_scale=500.0,
    )

    assert torch.isclose(total, torch.tensor(0.375))
    assert metrics["awr_actor_loss"].item() == 0.0
    assert metrics["awr_bc_loss"].item() == 0.0
    assert metrics["awr_actor_sample_fraction"].item() == 0.5
    assert metrics["awr_actor_updates_enabled"].item() == 0.0
    total.backward()
    assert parent.grad is not None
    assert parent.grad.item() == 0.0
    assert per_sample.grad is None
    assert value.grad is not None


def test_awr_weights_are_capped_and_actor_uses_detached_advantage():
    parent = torch.tensor(0.0, requires_grad=True)
    per_sample = torch.tensor([1.0, 2.0], requires_grad=True)
    value = torch.zeros(2, requires_grad=True)
    total, metrics = compute_awr_losses(
        parent,
        per_sample,
        value,
        torch.tensor([50_000.0, 100_000.0]),
        torch.tensor([1.0, 0.0]),
        global_step=1000,
        beta=0.5,
        value_loss_coef=0.0,
        bc_loss_coef=0.1,
        max_weight=20.0,
        critic_warmup_steps=1000,
        reward_scale=500.0,
    )

    assert torch.isclose(metrics["awr_mean_weight"], torch.tensor(20.0))
    assert torch.isclose(total, torch.tensor(1.1))
    assert metrics["awr_actor_sample_fraction"].item() == 0.5
    assert metrics["awr_actor_updates_enabled"].item() == 1.0
    total.backward()
    assert per_sample.grad is not None
    assert torch.allclose(per_sample.grad, torch.tensor([1.1, 0.0]))
    assert value.grad is not None
    assert torch.count_nonzero(value.grad) == 0


def test_awr_all_failure_batch_does_not_train_actor():
    parent = torch.tensor(3.0, requires_grad=True)
    per_sample = torch.tensor([1.0, 2.0], requires_grad=True)
    value = torch.zeros(2, requires_grad=True)
    total, metrics = compute_awr_losses(
        parent,
        per_sample,
        value,
        torch.tensor([-500.0, -250.0]),
        torch.zeros(2),
        global_step=2000,
        beta=0.5,
        value_loss_coef=0.5,
        bc_loss_coef=0.0,
        max_weight=20.0,
        critic_warmup_steps=1000,
        reward_scale=500.0,
    )

    assert torch.isclose(total, torch.tensor(0.15625))
    assert metrics["awr_actor_loss"].item() == 0.0
    assert metrics["awr_actor_sample_fraction"].item() == 0.0
    total.backward()
    assert parent.grad is None
    assert per_sample.grad is not None
    assert torch.count_nonzero(per_sample.grad) == 0
    assert value.grad is not None


def test_recap_loss_trains_policy_and_value_head():
    policy_loss = torch.tensor(2.0, requires_grad=True)
    value_pred = torch.tensor([-0.9, -0.2], requires_grad=True)
    returns = torch.tensor([-1.0, 0.0])
    total, metrics = compute_recap_losses(policy_loss, value_pred, returns, value_loss_coef=0.5)

    total.backward()

    assert total.item() > policy_loss.item()
    assert value_pred.grad is not None
    assert metrics["recap_value_loss"].item() > 0
    assert metrics["recap_positive_advantage_fraction"].item() == 0.5


def test_recap_positive_advantage_metric_uses_threshold():
    _, metrics = compute_recap_losses(
        torch.tensor(1.0),
        torch.tensor([-0.6, -0.2]),
        torch.tensor([-0.4, -0.1]),
        value_loss_coef=0.5,
        advantage_threshold=0.25,
    )

    assert metrics["recap_positive_advantage_fraction"].item() == 0.0
