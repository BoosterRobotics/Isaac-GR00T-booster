# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Test Gr00tN1d7Processor: state/action processing, VLM input generation, decode_action.

Uses the fixture configs in tests/fixtures/processor_config/ with a mocked VLM
processor (no model download needed).
"""

import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
import numpy as np
from PIL import Image
import pytest
import torch


FIXTURE_DIR = Path(__file__).parent.parent.parent / "fixtures" / "processor_config"
EMBODIMENT = "libero_sim"


@pytest.fixture
def processor():
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    mock_vlm = MagicMock()
    mock_vlm.apply_chat_template.return_value = "mock text"
    mock_vlm.tokenizer.padding_side = "left"

    with patch(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor",
        return_value=mock_vlm,
    ):
        proc = Gr00tN1d7Processor.from_pretrained(FIXTURE_DIR)
    proc.eval()
    return proc


@pytest.fixture
def proc_config():
    with open(FIXTURE_DIR / "processor_config.json") as f:
        return json.load(f)["processor_kwargs"]


def test_from_pretrained_passes_hub_kwargs_to_cached_file(tmp_path):
    """Repo-id processor loads must honor the HF local/cache kwargs from conftest."""
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processor_module

    mock_vlm = MagicMock()
    mock_vlm.apply_chat_template.return_value = "mock text"
    mock_vlm.tokenizer.padding_side = "left"
    calls = []

    def fake_cached_file(path_or_repo_id, filename, **kwargs):
        calls.append(
            {
                "path_or_repo_id": path_or_repo_id,
                "filename": filename,
                "kwargs": kwargs,
            }
        )
        return str(FIXTURE_DIR / filename)

    with (
        patch.object(processor_module, "cached_file", side_effect=fake_cached_file),
        patch.object(processor_module, "build_processor", return_value=mock_vlm),
    ):
        processor_module.Gr00tN1d7Processor.from_pretrained(
            "nvidia/GR00T-N1.7-3B",
            cache_dir=tmp_path,
            local_files_only=True,
            revision="abc123",
            token="hf_fake",
        )

    assert [call["filename"] for call in calls] == [
        "processor_config.json",
        "statistics.json",
        "embodiment_id.json",
    ]
    for call in calls:
        assert call["path_or_repo_id"] == Path("nvidia/GR00T-N1.7-3B")
        assert call["kwargs"] == {
            "cache_dir": tmp_path,
            "local_files_only": True,
            "revision": "abc123",
            "token": "hf_fake",
        }


def test_from_pretrained_adds_t2_hand_posttrain_schema_with_shared_projector():
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    hand_tag = EmbodimentTag.BOOSTER_T2_MOTION_COMMAND_WITH_HANDS.value
    motion_tag = EmbodimentTag.BOOSTER_T2_MOTION_COMMAND.value
    mock_vlm = MagicMock()
    mock_vlm.tokenizer.padding_side = "left"

    with patch(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor",
        return_value=mock_vlm,
    ):
        processor = Gr00tN1d7Processor.from_pretrained(
            FIXTURE_DIR,
            modality_configs={hand_tag: MODALITY_CONFIGS[hand_tag]},
            max_state_dim=132,
            max_action_dim=132,
            max_action_horizon=40,
        )

    assert processor.modality_configs[hand_tag]["action"].modality_keys == [
        "motion_joint_pos",
        "motion_joint_vel",
        "motion_root_orientation_6d",
        "motion_root_position",
        "left_hand_joints",
        "right_hand_joints",
    ]
    assert processor.modality_configs[hand_tag]["action"].auxiliary_keys is None
    assert processor.embodiment_id_mapping[hand_tag] == 10
    assert processor.embodiment_id_mapping[motion_tag] == 10


def test_t2_processor_supervises_joint_velocity_and_keeps_motion_aux_target():
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    tag = EmbodimentTag.BOOSTER_T2_MOTION_COMMAND
    dimensions = {
        "state": {"joint_pos": 31, "joint_vel": 31, "root_orientation_6d": 6, "base_ang_vel": 3},
        "action": {
            "motion_joint_pos": 31,
            "motion_joint_vel": 31,
            "motion_root_orientation_6d": 6,
            "motion_root_position": 3,
        },
    }

    def stats(dim):
        return {
            "min": [-1.0] * dim,
            "max": [1.0] * dim,
            "mean": [0.0] * dim,
            "std": [1.0] * dim,
            "q01": [-1.0] * dim,
            "q99": [1.0] * dim,
        }

    statistics = {
        tag.value: {
            modality: {key: stats(dim) for key, dim in groups.items()}
            for modality, groups in dimensions.items()
        }
    }
    mock_vlm = MagicMock()
    mock_vlm.apply_chat_template.return_value = "mock text"
    mock_vlm.tokenizer.padding_side = "left"
    with patch(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor",
        return_value=mock_vlm,
    ):
        processor = Gr00tN1d7Processor(
            modality_configs={tag.value: MODALITY_CONFIGS[tag.value]},
            statistics=statistics,
            image_crop_size=[230, 230],
            image_target_size=[256, 256],
            max_state_dim=132,
            max_action_dim=132,
            max_action_horizon=40,
        )
    processor.eval()
    identity_6d = np.tile(np.asarray((1, 0, 0, 1, 0, 0), dtype=np.float32), (6, 1))
    action_identity_6d = np.tile(identity_6d[:1], (40, 1))
    velocity = np.full((40, 31), 0.25, dtype=np.float32)
    step = VLAStepData(
        images={},
        states={
            "joint_pos": np.zeros((6, 31), dtype=np.float32),
            "joint_vel": np.zeros((6, 31), dtype=np.float32),
            "root_orientation_6d": identity_6d,
            "base_ang_vel": np.zeros((6, 3), dtype=np.float32),
        },
        actions={
            "motion_joint_pos": np.full((40, 31), 0.1, dtype=np.float32),
            "motion_joint_vel": velocity,
            "motion_root_orientation_6d": action_identity_6d,
            "motion_root_position": np.zeros((40, 3), dtype=np.float32),
        },
        text="walk",
        embodiment=tag,
    )

    result = processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])

    assert torch.all(result["action_mask"][:, :71] == 1)
    torch.testing.assert_close(result["action"][:, 31:62], torch.full((40, 31), 0.25))
    np.testing.assert_array_equal(result["motion_aux_joint_velocity"], velocity)
    assert result["motion_aux_action_target"].shape == (40, 132)

    inference_step = VLAStepData(
        images={},
        states=step.states,
        actions={},
        text="walk",
        embodiment=tag,
    )
    inference_result = processor(
        [{"type": MessageType.EPISODE_STEP.value, "content": inference_step}]
    )
    assert "action" not in inference_result
    assert "motion_aux_joint_velocity" not in inference_result


def _make_step_data(proc_config) -> VLAStepData:
    """Create synthetic VLAStepData matching the fixture config."""
    import json as _json

    mc = proc_config["modality_configs"][EMBODIMENT]
    state_keys = mc["state"]["modality_keys"]
    action_keys = mc["action"]["modality_keys"]
    video_keys = mc["video"]["modality_keys"]
    action_horizon = len(mc["action"]["delta_indices"])

    # Load statistics to get correct dimensions per key
    with open(FIXTURE_DIR / "statistics.json") as f:
        statistics = _json.load(f)

    images = {k: [np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)] for k in video_keys}
    states = {
        k: np.random.randn(1, len(statistics[EMBODIMENT]["state"][k]["min"])).astype(np.float32)
        for k in state_keys
    }
    actions = {
        k: np.random.randn(action_horizon, len(statistics[EMBODIMENT]["action"][k]["min"])).astype(
            np.float32
        )
        for k in action_keys
    }

    return VLAStepData(
        images=images,
        states=states,
        actions=actions,
        text="pick up the apple",
        embodiment=EmbodimentTag(EMBODIMENT),
    )


class TestProcessorCall:
    """Test __call__ with VLAStepData messages."""

    def test_recap_return_survives_processing(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        step_data.metadata["recap_return"] = -0.5
        result = processor([{"type": MessageType.EPISODE_STEP.value, "content": step_data}])
        assert result["recap_return"].dtype == np.float32
        assert result["recap_return"] == -0.5

    def test_call_returns_expected_keys(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert "state" in result
        assert "action" in result
        assert "embodiment_id" in result
        assert "action_mask" in result

    def test_state_padded_to_max_dim(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        state = result["state"]
        max_dim = proc_config["max_state_dim"]
        assert state.shape[-1] == max_dim, f"Expected state dim {max_dim}, got {state.shape[-1]}"

    def test_action_padded_to_max_dim(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        action = result["action"]
        max_dim = proc_config["max_action_dim"]
        assert action.shape[-1] == max_dim, f"Expected action dim {max_dim}, got {action.shape[-1]}"

    def test_action_mask_matches_action(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert result["action_mask"].shape == result["action"].shape

    def test_embodiment_id_is_integer(self, processor, proc_config):
        step_data = _make_step_data(proc_config)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]
        result = processor(messages)
        assert isinstance(result["embodiment_id"], (int, np.integer))


@pytest.mark.parametrize("hand_prefix,hand_dim", [("hand", 6), ("gripper", 1)])
def test_t2_motion_token_packs_bilateral_state_and_action(hand_prefix, hand_dim):
    from runpy import run_path

    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    tag = (
        EmbodimentTag.NEW_EMBODIMENT
        if hand_prefix == "hand"
        else EmbodimentTag.BOOSTER_T2_MOTION_TOKEN_EG2
    )
    left, right = f"{hand_prefix}_left", f"{hand_prefix}_right"
    config_path = FIXTURE_DIR.parents[2] / "examples/T2MotionToken/t2_motion_token_config.py"
    with patch("gr00t.configs.data.embodiment_configs.register_modality_config"):
        config = run_path(str(config_path))["_motion_token_config"]((left, right))
    config.pop("video")
    base_dims = {"joint_pos": 31, "joint_vel": 31, "root_orientation_6d": 6, "base_ang_vel": 3}
    dims = {
        "state": {key: base_dims.get(key, hand_dim) for key in config["state"].modality_keys},
        "action": {"motion_token": 64, left: hand_dim, right: hand_dim},
    }
    with patch("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor"):
        processor = Gr00tN1d7Processor(
            modality_configs={tag.value: config},
            statistics={
                tag.value: {
                    modality: {
                        key: {
                            name: [value] * size
                            for name, value in (
                                ("min", -1),
                                ("max", 1),
                                ("q01", -1),
                                ("q99", 1),
                                ("mean", 0),
                                ("std", 1),
                            )
                        }
                        for key, size in keys.items()
                    }
                    for modality, keys in dims.items()
                }
            },
            image_crop_size=[230, 230],
            image_target_size=[256, 256],
            max_state_dim=132,
            max_action_dim=132,
            max_action_horizon=40,
        )
    processor.train()
    step = VLAStepData(
        images={},
        states={key: np.full((1, size), 0.25, np.float32) for key, size in dims["state"].items()},
        actions={key: np.full((40, size), 0.5, np.float32) for key, size in dims["action"].items()},
        text="pick up the toy",
        embodiment=tag,
        metadata={
            f"state_validity.{left}_effort": np.zeros((1, 1), dtype=bool),
            f"action_validity.{right}": (np.arange(40)[:, None] % 2 == 0),
        },
    )
    packed = processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
    expected_state = torch.full((1, 6 * hand_dim), 0.25)
    expected_state[:, 2 * hand_dim : 3 * hand_dim] = 0
    torch.testing.assert_close(packed["state"][:, 71 : 71 + 6 * hand_dim], expected_state)
    expected_action = torch.full((40, 2 * hand_dim), 0.5)
    expected_action[1::2, hand_dim:] = 0
    torch.testing.assert_close(packed["action"][:, 64 : 64 + 2 * hand_dim], expected_action)
    assert torch.equal(
        packed["action_mask"][:, 64 : 64 + 2 * hand_dim].bool(), expected_action.bool()
    )
    assert not packed["action_mask"][:, 64 + 2 * hand_dim :].any()


class TestProcessorVLMInputs:
    """Test VLM input generation."""

    def test_get_vlm_inputs(self, processor):
        image_keys = processor.modality_configs[EMBODIMENT]["video"].modality_keys
        mock_images = {
            k: [Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))]
            for k in image_keys
        }
        vlm_inputs = processor._get_vlm_inputs(
            image_keys=image_keys,
            images=mock_images,
            image_transform=processor.eval_image_transform,
            language="pick up the apple",
            masks=None,
        )
        assert "vlm_content" in vlm_inputs

    def test_vlm_accepts_different_camera_resolutions_in_timestamp_order(self, processor):
        processor.use_albumentations = False
        images = {
            "ego_view": [np.full((24, 32, 3), value, np.uint8) for value in (1, 2)],
            "wrist_left": [np.full((24, 40, 3), value, np.uint8) for value in (3, 4)],
        }
        result = processor._get_vlm_inputs(
            image_keys=list(images),
            images=images,
            image_transform=lambda frame: torch.from_numpy(frame).permute(2, 0, 1),
            language="pick up the toy",
            masks=None,
        )
        frames = result["vlm_content"]["images"]
        assert [frame.shape[-1] for frame in frames] == [32, 40, 32, 40]
        assert [frame[0, 0, 0].item() for frame in frames] == [1, 3, 2, 4]

    def test_text_only_vlm_inputs_have_no_image_placeholder(self, processor):
        vlm_inputs = processor._get_vlm_inputs(
            image_keys=[],
            images={},
            image_transform=processor.eval_image_transform,
            language="walk forward",
            masks=None,
        )
        content = vlm_inputs["vlm_content"]
        assert content["images"] == []
        assert content["conversation"][0]["content"] == [{"type": "text", "text": "walk forward"}]

    def test_text_only_collator_does_not_pass_images_to_hf_processor(self, processor):
        mock_hf_processor = processor.collator.processor
        mock_hf_processor.reset_mock()
        mock_hf_processor.return_value = {
            "input_ids": torch.ones(1, 3, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        }

        result = processor.collator([{"vlm_content": {"text": "walk forward", "images": []}}])

        assert "images" not in mock_hf_processor.call_args.kwargs
        assert set(result["inputs"]) == {"input_ids", "attention_mask"}

    def test_text_only_processor_call(self, processor, proc_config):
        processor.modality_configs[EMBODIMENT].pop("video")
        step_data = _make_step_data(proc_config)
        step_data.images = {}
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": step_data}]

        result = processor(messages)

        assert result["vlm_content"]["images"] == []
        assert result["vlm_content"]["conversation"][0]["content"][0]["type"] == "text"


class TestProcessorDecodeAction:
    """Test action denormalization."""

    def test_decode_action_returns_all_keys(self, processor, proc_config):
        mc = proc_config["modality_configs"][EMBODIMENT]
        action_keys = mc["action"]["modality_keys"]
        # Load statistics so decode_action can denormalize
        with open(FIXTURE_DIR / "statistics.json") as f:
            stats = json.load(f)
        processor.set_statistics(stats)

        action_dim = processor.state_action_processor.get_action_dim(EMBODIMENT)
        action_horizon = len(mc["action"]["delta_indices"])
        dummy_action = np.random.randn(action_horizon, action_dim).astype(np.float32)
        result = processor.decode_action(dummy_action, EmbodimentTag(EMBODIMENT))
        assert set(result.keys()) == set(action_keys)


class TestProcessorStatistics:
    """Test statistics management."""

    def test_set_statistics(self, processor):
        with open(FIXTURE_DIR / "statistics.json") as f:
            stats = json.load(f)
        processor.set_statistics(stats)
        assert EMBODIMENT in processor.statistics

    def test_train_eval_mode(self, processor):
        processor.train()
        assert processor.training is True
        assert processor.state_action_processor.training is True
        processor.eval()
        assert processor.training is False
        assert processor.state_action_processor.training is False


class TestFixtureCompleteness:
    """Guard against fixture drift: the fixture must contain every field that save_pretrained writes."""

    def test_fixture_keys_match_save_pretrained_roundtrip(self, processor):
        """Load the fixture, save to a temp dir, and verify the keys are identical.

        If this test fails, a field was added to save_pretrained() (or __init__)
        without updating the test fixture JSON.  Fix by running save_pretrained()
        on a default-constructed processor and copying the output back into
        tests/fixtures/processor_config/processor_config.json.
        """
        with open(FIXTURE_DIR / "processor_config.json") as f:
            fixture_kwargs = json.load(f)["processor_kwargs"]

        with tempfile.TemporaryDirectory() as tmp:
            processor.save_pretrained(tmp)
            with open(Path(tmp) / "processor_config.json") as f:
                saved_kwargs = json.load(f)["processor_kwargs"]

        fixture_keys = set(fixture_kwargs.keys())
        saved_keys = set(saved_kwargs.keys())

        missing = saved_keys - fixture_keys
        extra = fixture_keys - saved_keys

        assert not missing, (
            f"Fixture is missing fields that save_pretrained() writes: {missing}. "
            f"Update tests/fixtures/processor_config/processor_config.json."
        )
        assert not extra, (
            f"Fixture has fields that save_pretrained() no longer writes: {extra}. "
            f"Remove them from tests/fixtures/processor_config/processor_config.json."
        )
