from pathlib import Path
from types import SimpleNamespace

from gr00t.deployment.lazy_trt import (
    DeferredTensorRTPolicy,
    infer_observation_image_sizes,
    load_checkpoint_contract,
)
import numpy as np
import pytest


FIXTURE = Path(__file__).parents[2] / "fixtures" / "processor_config" / "processor_config.json"


def test_load_checkpoint_contract_reads_json_without_model_load():
    contract, metadata = load_checkpoint_contract(FIXTURE.parent, "libero_sim")
    assert contract["video"].modality_keys
    assert metadata["use_training_time_rtc"] is False


def test_deferred_policy_does_not_load_until_first_action(capsys):
    loaded = []

    class FakePolicy:
        strict = True

        def get_action(self, observation, options=None):
            return {"action": np.zeros((1, 1, 1), dtype=np.float32)}, {}

        def check_observation(self, observation):
            return None

        def check_action(self, action):
            return None

        def reset(self, options=None):
            return {}

    def load(image_sizes):
        loaded.append(image_sizes)
        return FakePolicy()

    policy = DeferredTensorRTPolicy(
        {"video": SimpleNamespace()},
        {"use_training_time_rtc": False},
        strict=True,
        load=load,
    )
    assert loaded == []
    assert policy.get_modality_config()["video"]
    observation = {"video": {"camera": np.zeros((1, 1, 480, 640, 3), dtype=np.uint8)}}
    policy.get_action(observation)
    assert loaded == [{"camera": (480, 640)}]
    output = capsys.readouterr().out
    assert "checking the TensorRT engine cache" in output
    assert "Compatible engines will be reused" in output
    assert "first-observation build" not in output
    assert "and building TensorRT engines" not in output
    policy.get_action(observation)
    assert loaded == [{"camera": (480, 640)}]
    assert capsys.readouterr().out == ""


def test_infer_observation_image_sizes_requires_batched_rgb_frames():
    with pytest.raises(ValueError, match=r"\(B,T,H,W,3\)"):
        infer_observation_image_sizes(
            {"video": {"camera": np.zeros((480, 640, 3), dtype=np.uint8)}}
        )


def test_deferred_policy_preserves_mixed_camera_sizes():
    sizes = {"ego_view": (448, 544), "wrist_left": (508, 676), "wrist_right": (508, 676)}
    observation = {
        "video": {key: np.zeros((1, 1, *size, 3), dtype=np.uint8) for key, size in sizes.items()}
    }
    loaded = []

    def load(image_sizes):
        loaded.append(image_sizes)
        return SimpleNamespace(
            get_action=lambda received, options=None: (
                {"same_observation": received is observation},
                {},
            ),
            check_action=lambda action: None,
            check_observation=lambda received: None,
        )

    policy = DeferredTensorRTPolicy({}, {}, strict=True, load=load)
    action, _ = policy.get_action(observation)
    assert action["same_observation"]
    assert loaded == [sizes]
    policy.get_action(observation)
    assert loaded == [sizes]


@pytest.mark.parametrize("shape", [(2, 1, 24, 32, 3), (1, 0, 24, 32, 3), (1, 1, 0, 32, 3)])
def test_infer_observation_image_sizes_rejects_invalid_batch_or_empty_frames(shape):
    with pytest.raises(ValueError, match="batch 1 and positive"):
        infer_observation_image_sizes({"video": {"camera": np.zeros(shape, dtype=np.uint8)}})


@pytest.mark.parametrize("observation", [{}, {"video": {}}, {"video": []}])
def test_infer_observation_image_sizes_requires_video(observation):
    with pytest.raises(ValueError, match="at least one video stream"):
        infer_observation_image_sizes(observation)
