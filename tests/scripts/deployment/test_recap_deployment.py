import ast
from pathlib import Path
from types import SimpleNamespace

from gr00t.deployment.rtc import initialize_rtc_actions
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


def test_baseline_trt_applies_recap_before_dit_with_rtc():
    path = Path(__file__).resolve().parents[3] / "scripts/deployment/trt/trt_model_forward.py"
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "action_head_tensorrt_forward"
    )
    namespace = {
        "torch": torch,
        "BatchFeature": BatchFeature,
        "initialize_rtc_actions": initialize_rtc_actions,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    captured = []

    class Engine:
        in_meta = [("input", (), torch.float32)]

        def __init__(self, callback):
            self.callback = callback

        def set_runtime_tensor_shape(self, *args):
            pass

        def __call__(self, *args, **kwargs):
            return {"output": self.callback(*args, **kwargs)}

    def dit(state_actions, *args, **kwargs):
        captured.append(state_actions[:, :1].clone())
        return torch.zeros_like(state_actions)

    head = SimpleNamespace(
        config=SimpleNamespace(action_horizon=4, add_pos_embed=False, recap_enabled=True),
        vlln=torch.nn.Identity(),
        vl_self_attention=torch.nn.Identity(),
        state_encoder_engine=Engine(lambda state, embodiment: torch.zeros(1, 1, 3)),
        action_encoder_engine=Engine(lambda actions, *args: torch.zeros_like(actions)),
        action_decoder_engine=Engine(lambda output, *args: output),
        dit_engine=Engine(dit),
        action_dim=3,
        action_horizon=4,
        num_inference_timesteps=2,
        num_timestep_buckets=1000,
        recap_condition_embedding=torch.nn.Embedding(3, 3),
    )
    head.condition_state_features = lambda state, condition: (
        Gr00tN1d7ActionHead.condition_state_features(head, state, condition)
    )
    previous = torch.ones(1, 4, 3)
    output = namespace["action_head_tensorrt_forward"](
        head,
        BatchFeature({"backbone_features": torch.zeros(1, 2, 3)}),
        BatchFeature(
            {
                "state": torch.zeros(1, 1, 3),
                "embodiment_id": torch.zeros(1, dtype=torch.long),
                "recap_condition": torch.tensor([0]),
                "action": previous,
            }
        ),
        {"action_horizon": 4, "rtc_overlap_steps": 3, "rtc_frozen_steps": 1, "rtc_ramp_rate": 6.0},
    )
    for state in captured:
        torch.testing.assert_close(state[0, 0], head.recap_condition_embedding.weight[1])
    torch.testing.assert_close(output.action_pred[:, :1], previous[:, -3:-2])


def test_optimized_trt_rejects_recap_instead_of_dropping_condition():
    path = Path(__file__).resolve().parents[3] / "scripts/deployment/trt/trt_model_forward.py"
    tree = ast.parse(path.read_text())
    runner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OptimizedActionHeadRunner"
    )
    function = next(
        node
        for node in runner.body
        if isinstance(node, ast.FunctionDef) and node.name == "maybe_create"
    )
    function.decorator_list = []
    function.returns = None
    for argument in function.args.args:
        argument.annotation = None
    namespace = {
        "OptimizationArtifacts": SimpleNamespace(from_metadata=lambda *args, **kwargs: object())
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    with pytest.raises(NotImplementedError, match="baseline TensorRT"):
        namespace["maybe_create"](
            None, SimpleNamespace(config=SimpleNamespace(recap_enabled=True)), "engines", {}, "dit"
        )
