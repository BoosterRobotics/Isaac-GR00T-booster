import ast
from dataclasses import dataclass
import gc
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from gr00t.deployment.rtc import initialize_rtc_actions
import numpy as np
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts/deployment"


@pytest.fixture
def runner_classes():
    source = DEPLOYMENT_DIR / "trt/trt_model_forward.py"
    tree = ast.parse(source.read_text())
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"ActionHeadGraphState", "OptimizedActionHeadRunner"}
    ]
    namespace = {
        "__name__": __name__,
        "dataclass": dataclass,
        "Optional": Optional,
        "torch": torch,
        "BatchFeature": BatchFeature,
        "gc": gc,
        "logger": logging.getLogger(__name__),
        "initialize_rtc_actions": initialize_rtc_actions,
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class FakeEngine:
    def __init__(self, kind):
        self.kind = kind

    def dtype_of(self, name):
        return torch.float32

    def set_runtime_tensor_shape(self, *args):
        pass

    def __call__(self, *args, **kwargs):
        if self.kind == "cross_kv":
            return {"cross_keys": args[0], "cross_values": args[0]}
        if self.kind == "dit":
            return {
                "output": kwargs["sa_embs"] + kwargs["cross_values"].mean(dim=1, keepdim=True) + 0.5
            }
        return {"output": args[0]}

    def close(self):
        pass


def make_runner(classes, device="cpu", fixed_noise=True, capture=True):
    runner = object.__new__(classes["OptimizedActionHeadRunner"])
    runner.action_head = SimpleNamespace(
        config=SimpleNamespace(action_horizon=8, add_pos_embed=False),
        action_dim=2,
        action_horizon=8,
        num_inference_timesteps=4,
        vlln=torch.nn.Identity(),
        vl_self_attention=torch.nn.Identity(),
    )
    if fixed_noise:
        runner.action_head.init_actions = torch.full((1, 8, 2), 0.25, device=device)
    runner.closed = False
    runner._graph_state = None
    runner._graph_signature = None
    runner._capture_failed = False
    runner._eager_signatures_warned = set()
    runner.vl_sa_engine = None
    runner.constants = {
        name: torch.zeros(4, 1, 1, device=device)
        for name in ("action_time_embeddings", "adaln_modulations", "output_modulations")
    }
    runner.position_embeddings = None
    for name in ("state_encoder", "action_encoder", "cross_kv", "dit", "action_decoder"):
        setattr(runner, f"{name}_engine", FakeEngine(name))
    if not capture:

        def fake_capture(state):
            state.output = state.actions
            state.graph = SimpleNamespace(replay=lambda: runner._execute(state))

        runner._capture_graph = fake_capture
    return runner


def inputs(device="cpu", sequence=3):
    backbone = BatchFeature(
        {
            "backbone_features": torch.full((1, sequence, 2), 0.1, device=device),
            "image_mask": torch.ones(1, sequence, dtype=torch.bool, device=device),
            "backbone_attention_mask": torch.ones(1, sequence, dtype=torch.bool, device=device),
        }
    )
    action = BatchFeature(
        {
            "state": torch.zeros(1, 1, 2, device=device),
            "embodiment_id": torch.zeros(1, dtype=torch.int64, device=device),
        }
    )
    return backbone, action


def expected_output(noise, action, options, context=0.1):
    expected, strength = initialize_rtc_actions(noise.clone(), action, options)
    for step in range(4):
        expected = expected + (expected + context + 0.5) * strength * 0.25
    return expected


def exercise_replays(runner, device):
    backbone, action = inputs(device)
    previous = torch.arange(16, device=device, dtype=torch.float32).reshape(1, 8, 2) / 16
    base = {
        "action_horizon": 6,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 6.0,
    }
    cases = [
        (None, None),
        (previous, base),
        (previous * 0.8, {**base, "rtc_apply_ramp": False, "rtc_overlap_steps": 3}),
        (previous * 0.5, {**base, "rtc_frozen_steps": 0, "rtc_ramp_rate": 2.0}),
        (None, None),
    ]
    captured = None
    addresses = None
    for previous_action, options in cases:
        if previous_action is None:
            action.pop("action", None)
        else:
            action["action"] = previous_action
        actual = runner(backbone, action, options).action_pred.clone()
        state = runner._graph_state
        assert state is not None
        current_addresses = (state.initial_actions.data_ptr(), state.velocity_strength.data_ptr())
        if captured is None:
            captured = state.graph
            addresses = current_addresses
        assert state.graph is captured
        assert current_addresses == addresses
        torch.testing.assert_close(actual, expected_output(state.noise, action, options))
    if hasattr(runner.action_head, "init_actions"):
        torch.testing.assert_close(
            runner.action_head.init_actions, torch.full((1, 8, 2), 0.25, device=device)
        )


@pytest.mark.parametrize("fixed_noise", [True, False])
def test_dynamic_rtc_updates_and_reset_reuse_one_graph(runner_classes, fixed_noise):
    runner = make_runner(runner_classes, fixed_noise=fixed_noise, capture=False)
    exercise_replays(runner, "cpu")


def test_replays_refresh_noise_without_mutating_previous_actions(runner_classes):
    runner = make_runner(runner_classes, fixed_noise=False, capture=False)
    backbone, action = inputs()
    runner(backbone, action)
    first_noise = runner._graph_state.noise.clone()
    previous = torch.ones(1, 8, 2)
    action["action"] = previous
    options = {
        "action_horizon": 8,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 6.0,
    }
    runner(backbone, action, options)
    assert not torch.equal(first_noise, runner._graph_state.noise)
    torch.testing.assert_close(previous, torch.ones_like(previous))


def test_capture_failure_keeps_rtc_in_eager_fallback(runner_classes):
    runner = make_runner(runner_classes, capture=False)
    backbone, action = inputs()
    action["action"] = torch.ones(1, 8, 2)
    options = {
        "action_horizon": 8,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 6.0,
    }

    def fail(state):
        raise RuntimeError("capture unavailable")

    runner._capture_graph = fail
    for step in range(2):
        actual = runner(backbone, action, options).action_pred
        expected = expected_output(runner.action_head.init_actions, action, options)
        torch.testing.assert_close(actual, expected)
    assert runner._capture_failed


def test_changed_signature_eager_fallback_keeps_rtc_and_first_graph(runner_classes):
    runner = make_runner(runner_classes, capture=False)
    backbone, action = inputs()
    runner(backbone, action)
    graph = runner._graph_state.graph
    backbone, action = inputs(sequence=4)
    action["action"] = torch.ones(1, 8, 2)
    options = {
        "action_horizon": 8,
        "rtc_overlap_steps": 3,
        "rtc_frozen_steps": 1,
        "rtc_ramp_rate": 6.0,
    }
    actual = runner(backbone, action, options).action_pred
    torch.testing.assert_close(
        actual, expected_output(runner.action_head.init_actions, action, options)
    )
    assert runner._graph_state.graph is graph


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fixed_noise", [True, False])
def test_real_cuda_graph_replays_updated_rtc_inputs(runner_classes, fixed_noise):
    runner = make_runner(runner_classes, device="cuda", fixed_noise=fixed_noise)
    try:
        exercise_replays(runner, "cuda")
    finally:
        runner.close()


def test_verifier_covers_both_rtc_modes_and_reset():
    source = DEPLOYMENT_DIR / "trt/verify_n1d7_trt.py"
    tree = ast.parse(source.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_rtc_verification_cases"
    )
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    previous = np.ones((1, 8, 2), dtype=np.float32)
    cases = namespace["_rtc_verification_cases"](previous, 8)
    assert [name for name, _ in cases] == ["ramp", "training_time", "updated_ramp", "reset"]
    for name, options in cases[:-1]:
        assert 0 <= options["rtc_frozen_steps"] <= options["rtc_overlap_steps"] <= 8
        assert not np.shares_memory(options["rtc_previous_normalized_action"], previous)
    assert cases[1][1]["rtc_apply_ramp"] is False
    assert cases[-1][1] == {}
