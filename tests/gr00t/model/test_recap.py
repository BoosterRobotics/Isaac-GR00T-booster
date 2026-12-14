from types import SimpleNamespace

from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7, Gr00tN1d7ActionHead
from gr00t.utils.recap import compute_recap_losses, recap_condition_id, recap_return_target
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from .test_action_head import _make_action_input, _make_backbone_output, _small_config


@pytest.mark.parametrize("outcome", ["success", "unreviewed", "", "discard"])
def test_recap_success_return_matches_remote_semantics(outcome):
    assert recap_return_target(outcome, 0, 10, 20) == -0.45
    assert recap_return_target(outcome, 9, 10, 20) == 0.0


def test_recap_failure_return_matches_remote_semantics():
    assert recap_return_target(" FAILURE ", 0, 10, 20) == -1.0
    assert recap_return_target("failure", 9, 10, 20) == -1.0


@pytest.mark.parametrize("args", [("success", -1, 10, 20), ("success", 10, 10, 20), ("", 0, 10, 5)])
def test_recap_return_rejects_invalid_lengths(args):
    with pytest.raises(ValueError):
        recap_return_target(*args)


def test_recap_loss_backpropagates_policy_and_value():
    policy_loss = torch.tensor(2.0, requires_grad=True)
    values = torch.tensor([-0.5, -0.5], requires_grad=True)
    loss, metrics = compute_recap_losses(
        policy_loss, values, torch.tensor([-1.0, 0.0]), value_loss_coef=0.5
    )
    torch.testing.assert_close(loss, torch.tensor(2.0625))
    assert metrics["recap_positive_advantage_fraction"] == 0.5
    loss.backward()
    assert policy_loss.grad == 1.0
    assert torch.all(values.grad != 0)


@pytest.mark.parametrize("target", [float("nan"), -1.1, 0.1])
def test_recap_loss_rejects_invalid_returns(target):
    with pytest.raises(ValueError, match="normalized returns"):
        compute_recap_losses(
            torch.tensor(1.0), torch.zeros(1), torch.tensor([target]), value_loss_coef=0.5
        )


def test_recap_and_training_time_rtc_backward():
    config = _small_config(
        recap_enabled=True, recap_advantage_dropout=0.0, use_training_time_rtc=True, rtc_max_delay=2
    )
    head = Gr00tN1d7ActionHead(config).train()
    inputs = _make_action_input(config)
    inputs["recap_return"] = torch.tensor([-1.0, 0.0])
    output = head(_make_backbone_output(config), inputs)
    loss, _ = compute_recap_losses(
        output["loss"], output["recap_value_pred"], inputs.recap_return, value_loss_coef=0.5
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert "training_time_rtc_prefix_frames" in output
    assert head.value_head[0].weight.grad.abs().sum() > 0
    assert head.recap_condition_embedding.weight.grad[1:].abs().sum() > 0
    assert head.recap_condition_embedding.weight.grad[0].abs().sum() == 0
    assert isinstance(head.value_head[1], torch.nn.GELU)


@pytest.mark.parametrize("condition,index", [(-1, 0), (0, 1), (1, 2)])
def test_condition_embeddings_match_remote_checkpoint_indices(condition, index):
    head = Gr00tN1d7ActionHead(_small_config(recap_enabled=True)).eval()
    states = torch.zeros(2, 1, head.input_embedding_dim)
    result = head.condition_state_features(states, torch.full((2,), condition))
    torch.testing.assert_close(result[0, 0], head.recap_condition_embedding.weight[index])
    torch.testing.assert_close(
        head.condition_state_features(states), head.condition_state_features(states, torch.ones(2))
    )


def test_non_recap_keeps_original_parameter_layout_and_features():
    head = Gr00tN1d7ActionHead(_small_config()).eval()
    assert not any("recap" in key or "value_head" in key for key in head.state_dict())
    states = torch.randn(2, 1, head.input_embedding_dim)
    assert head.condition_state_features(states) is states


@pytest.mark.parametrize("condition", [-1, 0, 1])
def test_recap_action_head_inference_and_rtc(condition):
    config = _small_config(recap_enabled=True)
    head = Gr00tN1d7ActionHead(config).eval()
    inputs = _make_action_input(config)
    previous = inputs.pop("action")
    inputs["recap_condition"] = torch.full((2,), condition)
    first = head.get_action(_make_backbone_output(config), inputs).action_pred
    assert first.shape == previous.shape and torch.isfinite(first).all()
    inputs["action"] = previous
    second = head.get_action(
        _make_backbone_output(config),
        inputs,
        {"action_horizon": 4, "rtc_overlap_steps": 3, "rtc_frozen_steps": 1, "rtc_ramp_rate": 6.0},
    ).action_pred
    torch.testing.assert_close(second[:, :1], previous[:, -3:-2])


def test_training_time_rtc_keeps_entire_overlap_frozen_during_inference(monkeypatch):
    config = _small_config()
    head = Gr00tN1d7ActionHead(config).eval()
    inputs = _make_action_input(config, batch_size=1)
    previous = inputs["action"].clone()

    def constant_action_decoder(model_output, embodiment_id):
        return torch.ones(
            model_output.shape[0],
            model_output.shape[1],
            config.max_action_dim,
            device=model_output.device,
            dtype=model_output.dtype,
        )

    monkeypatch.setattr(head.action_decoder, "forward", constant_action_decoder)
    result = head.get_action(
        _make_backbone_output(config, batch_size=1),
        inputs,
        {
            "action_horizon": 4,
            "rtc_overlap_steps": 3,
            "rtc_frozen_steps": 1,
            "rtc_ramp_rate": 6.0,
            "rtc_apply_ramp": False,
        },
    )

    torch.testing.assert_close(result.action_pred[:, :3], previous[:, -3:])


def test_recap_config_and_weights_roundtrip(tmp_path):
    from safetensors.torch import load_file, save_file

    config = _small_config(recap_enabled=True)
    head = Gr00tN1d7ActionHead(config).eval()
    config.save_pretrained(tmp_path)
    save_file(head.state_dict(), str(tmp_path / "head.safetensors"))
    restored_config = type(config).from_pretrained(tmp_path, local_files_only=True)
    restored = Gr00tN1d7ActionHead(restored_config).eval()
    restored.load_state_dict(load_file(str(tmp_path / "head.safetensors")), strict=True)
    assert restored_config.recap_enabled is True
    for key, value in head.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[key])


@pytest.mark.parametrize(
    "condition,expected", [("positive", 1), ("negative", 0), ("unconditional", -1)]
)
def test_full_model_routes_recap_condition(condition, expected):
    def action(backbone_output, inputs, options):
        assert inputs.recap_condition.tolist() == [expected, expected]
        return inputs

    model = SimpleNamespace(
        config=SimpleNamespace(recap_enabled=True),
        device=torch.device("cpu"),
        prepare_input=lambda inputs: ({}, BatchFeature({"state": torch.zeros(2, 1, 7)})),
        backbone=lambda inputs: inputs,
        action_head=SimpleNamespace(get_action=action),
    )
    Gr00tN1d7.get_action(model, {}, {"recap_condition": condition})


@pytest.mark.parametrize("condition", ["bad", 2, -2, True, 0.5])
def test_invalid_recap_condition_is_rejected(condition):
    with pytest.raises(ValueError, match="recap_condition"):
        recap_condition_id(condition)


def test_recap_training_requires_returns():
    config = _small_config(recap_enabled=True)
    with pytest.raises(RuntimeError, match="recap_return"):
        Gr00tN1d7ActionHead(config)(_make_backbone_output(config), _make_action_input(config))


@pytest.mark.parametrize(
    "overrides", [{"recap_advantage_dropout": 1.0}, {"recap_value_loss_coef": -1}]
)
def test_finetune_rejects_invalid_recap_settings(overrides):
    with pytest.raises(ValueError, match="recap"):
        FinetuneConfig(
            base_model_path="base",
            dataset_path="data",
            embodiment_tag="NEW_EMBODIMENT",
            **overrides,
        )
