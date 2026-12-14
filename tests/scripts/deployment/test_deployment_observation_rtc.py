import ast
import json
from pathlib import Path
from types import SimpleNamespace

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
from gr00t.deployment.observation import make_synthetic_observation, parse_camera_image_sizes
from gr00t.deployment.rtc import initialize_rtc_actions
import numpy as np
import pytest
import torch


def test_synthetic_observation_follows_checkpoint_keys_dimensions_and_history():
    modalities = {
        "video": ModalityConfig([-1, 0], ["ego_view", "wrist_left", "wrist_right"]),
        "state": ModalityConfig([-2, -1, 0], ["joint_pos", "hand_left"]),
        "language": ModalityConfig([0], ["annotation.human.task_description"]),
    }
    statistics = {
        "new_embodiment": {
            "state": {"joint_pos": {"mean": list(range(31))}, "hand_left": {"mean": list(range(6))}}
        }
    }
    policy = SimpleNamespace(
        get_modality_config=lambda: modalities,
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        processor=SimpleNamespace(state_action_processor=SimpleNamespace(statistics=statistics)),
    )
    observation = make_synthetic_observation(policy, (24, 32))
    assert observation["state"]["joint_pos"].shape == (1, 3, 31)
    assert observation["state"]["hand_left"].shape == (1, 3, 6)
    assert observation["state"]["joint_pos"].dtype == np.float32
    assert observation["language"] == {
        "annotation.human.task_description": [["Move the object to the target."]]
    }
    repeated = make_synthetic_observation(policy, (24, 32))
    for key, video in observation["video"].items():
        assert video.shape == (1, 2, 24, 32, 3)
        assert video.dtype == np.uint8
        np.testing.assert_array_equal(video, repeated["video"][key])

    sizes = {"ego_view": [448, 544], "wrist_left": [508, 676], "wrist_right": [508, 676]}
    mixed = make_synthetic_observation(policy, image_sizes_json=json.dumps(sizes))
    repeated_mixed = make_synthetic_observation(policy, image_sizes_json=json.dumps(sizes))
    for key, size in sizes.items():
        assert mixed["video"][key].shape == (1, 2, *size, 3)
        np.testing.assert_array_equal(mixed["video"][key], repeated_mixed["video"][key])
    with pytest.raises(ValueError, match="must match checkpoint video keys"):
        make_synthetic_observation(policy, image_sizes_json='{"ego_view": [448, 544]}')
    with pytest.raises(ValueError, match="must match checkpoint video keys"):
        make_synthetic_observation(
            policy, image_sizes_json=json.dumps({**sizes, "extra": [24, 32]})
        )


@pytest.mark.parametrize(
    "payload",
    [
        "{}",
        "[]",
        "null",
        '{"ego": [0, 32]}',
        '{"ego": [true, 32]}',
        '{"ego": [24.5, 32]}',
        '{"ego": [24]}',
        '{"ego": "24,32"}',
        '{"": [24, 32]}',
    ],
)
def test_parse_camera_image_sizes_rejects_invalid_layout(payload):
    with pytest.raises(ValueError):
        parse_camera_image_sizes(payload)


def test_rtc_keeps_frozen_prefix_ramps_overlap_and_does_not_mutate_noise():
    noise = torch.zeros(1, 8, 2)
    previous = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2)
    options = {
        "action_horizon": 6,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 1.0,
    }
    actions, strength = initialize_rtc_actions(noise, {"action": previous}, options)
    torch.testing.assert_close(actions[:, :4], previous[:, 2:6])
    assert torch.count_nonzero(noise) == 0
    assert torch.count_nonzero(strength[:, :2]) == 0
    assert 0 < strength[0, 2, 0] < strength[0, 3, 0] < 1
    torch.testing.assert_close(strength[:, 4:], torch.ones(1, 4, 2))
    updated = actions + 0.5 * torch.ones_like(actions) * strength
    torch.testing.assert_close(updated[:, :2], previous[:, 2:4])
    ramp_positions = torch.linspace(0, 1, 4)
    ramp = 1 - torch.exp(-ramp_positions)
    torch.testing.assert_close(strength[0, 2:4, 0], (ramp / ramp[-1])[1:-1])


def test_training_time_rtc_keeps_the_entire_overlap_as_a_hard_prefix():
    noise = torch.zeros(1, 8, 2)
    previous = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2)
    options = {
        "action_horizon": 6,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 1.0,
        "rtc_apply_ramp": False,
    }

    actions, strength = initialize_rtc_actions(noise, {"action": previous}, options)

    torch.testing.assert_close(actions[:, :4], previous[:, 2:6])
    torch.testing.assert_close(strength[:, :4], torch.zeros(1, 4, 2))
    torch.testing.assert_close(strength[:, 4:], torch.ones(1, 4, 2))


def test_rtc_off_preserves_original_noise():
    noise = torch.randn(1, 8, 2)
    actions, strength = initialize_rtc_actions(noise, {})
    assert actions is noise
    torch.testing.assert_close(strength, torch.ones_like(noise))


def test_rtc_requires_complete_and_valid_options():
    noise = torch.zeros(1, 8, 2)
    with pytest.raises(ValueError, match="requires options"):
        initialize_rtc_actions(noise, {"action": noise})
    with pytest.raises(ValueError, match="0 <= frozen"):
        initialize_rtc_actions(
            noise,
            {"action": noise},
            {
                "action_horizon": 6,
                "rtc_overlap_steps": 3,
                "rtc_frozen_steps": 4,
                "rtc_ramp_rate": 1.0,
            },
        )


def test_baseline_trt_forward_uses_rtc_initialization_and_velocity_strength():
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / "scripts/deployment/trt/trt_model_forward.py").read_text())
    forward = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "action_head_tensorrt_forward"
    )
    namespace = {
        "torch": torch,
        "initialize_rtc_actions": initialize_rtc_actions,
        "BatchFeature": lambda data: data,
    }
    exec(
        compile(ast.Module(body=[forward], type_ignores=[]), "baseline_forward", "exec"), namespace
    )

    class Engine:
        in_meta = [("input", None, torch.float32)]

        def __init__(self, output):
            self.output = output

        def set_runtime_tensor_shape(self, name, shape):
            pass

        def __call__(self, *args, **kwargs):
            return {"output": self.output}

    head = SimpleNamespace(
        vlln=torch.nn.Identity(),
        vl_self_attention=torch.nn.Identity(),
        dit_engine=Engine(torch.zeros(1, 9, 2)),
        state_encoder_engine=Engine(torch.zeros(1, 1, 2)),
        action_encoder_engine=Engine(torch.zeros(1, 8, 2)),
        action_decoder_engine=Engine(torch.ones(1, 9, 2)),
        config=SimpleNamespace(action_horizon=8, add_pos_embed=False),
        action_horizon=8,
        action_dim=2,
        num_inference_timesteps=2,
        num_timestep_buckets=100,
        init_actions=torch.zeros(1, 8, 2),
    )

    class Features(SimpleNamespace):
        def __contains__(self, key):
            return hasattr(self, key)

        def __getitem__(self, key):
            return getattr(self, key)

    previous = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2)
    inputs = Features(
        state=torch.zeros(1, 1, 2), embodiment_id=torch.zeros(1, dtype=torch.int64), action=previous
    )
    options = {
        "action_horizon": 8,
        "rtc_overlap_steps": 4,
        "rtc_frozen_steps": 2,
        "rtc_ramp_rate": 1.0,
    }
    result = namespace["action_head_tensorrt_forward"](
        head, Features(backbone_features=torch.zeros(1, 1, 2)), inputs, options
    )
    torch.testing.assert_close(result["action_pred"][:, :2], previous[:, 4:6])
    torch.testing.assert_close(result["action_pred"][:, 4:], torch.ones(1, 4, 2))
