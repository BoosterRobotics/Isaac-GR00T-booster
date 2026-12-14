from types import SimpleNamespace
from unittest.mock import MagicMock

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


def test_shared_model_inputs_are_transferred_once_without_changing_dtype(monkeypatch):
    original = torch.Tensor.to
    transfers = []

    def tracked(tensor, *args, **kwargs):
        assert kwargs["non_blocking"] is False
        transfers.append(id(tensor))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", tracked)
    inputs = {
        "pixel_values": torch.ones(2, 4),
        "state": torch.ones(1, 1, 3),
        "input_ids": torch.ones(1, 4, dtype=torch.long),
    }
    model = SimpleNamespace(
        backbone=SimpleNamespace(prepare_input=lambda batch: BatchFeature(batch)),
        action_head=SimpleNamespace(prepare_input=lambda batch: BatchFeature(batch)),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    backbone, action = Gr00tN1d7.prepare_input(model, inputs)
    assert len(transfers) == len(inputs)
    assert len(set(transfers)) == len(inputs)
    for name in inputs:
        assert backbone[name] is action[name]
        assert backbone[name].dtype == (torch.bfloat16 if name != "input_ids" else torch.long)


def test_model_profiling_preserves_options_and_attaches_cpu_stages():
    backbone = MagicMock(return_value=BatchFeature({"backbone_features": torch.ones(1)}))
    backbone._trt_metadata_cache = SimpleNamespace(hits=2, misses=1)
    backbone.vit_engine = SimpleNamespace(last_execution_mode="cuda_graph")
    backbone.llm_engine = SimpleNamespace(last_execution_mode="async_eager")
    head = SimpleNamespace(
        get_action=MagicMock(return_value=BatchFeature({"action_pred": torch.ones(1)})),
        _trt_optimization_runner=SimpleNamespace(last_execution_mode="optimized_cuda_graph"),
    )
    model = SimpleNamespace(
        prepare_input=lambda inputs: ({}, {}),
        config=SimpleNamespace(recap_enabled=False),
        backbone=backbone,
        action_head=head,
        device=torch.device("cpu"),
    )
    options = {"profile_inference": True, "rtc_ramp_rate": 6.0}
    result = Gr00tN1d7.get_action(model, {}, options)
    assert options == {"profile_inference": True, "rtc_ramp_rate": 6.0}
    assert head.get_action.call_args.args[-1] == {"rtc_ramp_rate": 6.0}
    assert set(result["timing_ms"]) == {"model_prepare_cpu", "backbone_cpu", "action_head_cpu"}
    assert all(value >= 0 for value in result["timing_ms"].values())
    assert result["timing_events"] == []
    assert result["runtime"] == {
        "action_head": "optimized_cuda_graph",
        "vit": "cuda_graph",
        "llm": "async_eager",
        "backbone_cache_hits": 2,
        "backbone_cache_misses": 1,
    }


@pytest.mark.gpu
def test_async_shared_cuda_inputs_preserve_values_and_aliases():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    inputs = {
        "pixel_values": torch.rand(3, 256, 256),
        "state": torch.rand(1, 1, 132),
        "input_ids": torch.arange(256).unsqueeze(0),
    }
    model = SimpleNamespace(
        backbone=SimpleNamespace(prepare_input=lambda batch: BatchFeature(batch)),
        action_head=SimpleNamespace(prepare_input=lambda batch: BatchFeature(batch)),
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
    )
    backbone, action = Gr00tN1d7.prepare_input(model, inputs)
    for name in inputs:
        assert backbone[name] is action[name]
        expected = inputs[name].to(torch.bfloat16) if name != "input_ids" else inputs[name]
        assert torch.equal(action[name].cpu(), expected)


@pytest.mark.gpu
def test_gpu_stage_events_are_readable_after_existing_action_copy():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda")
    features = torch.rand(1, 64, 64, device=device)
    backbone = MagicMock(
        side_effect=lambda inputs: BatchFeature({"backbone_features": features @ features})
    )
    backbone._trt_metadata_cache = None
    head = SimpleNamespace(
        get_action=lambda output, inputs, options: BatchFeature(
            {"action_pred": output.backbone_features.sin()}
        ),
    )
    model = SimpleNamespace(
        prepare_input=lambda inputs: ({}, {}),
        config=SimpleNamespace(recap_enabled=False),
        backbone=backbone,
        action_head=head,
        device=device,
    )
    result = Gr00tN1d7.get_action(model, {}, {"profile_inference": True})
    result["action_pred"].cpu()
    assert len(result["timing_events"]) == 3
    for name, start, end in result["timing_events"]:
        assert name.endswith("_gpu")
        assert start.elapsed_time(end) >= 0
