from pathlib import Path
import runpy

from gr00t.configs.data import embodiment_configs
from gr00t.data.embodiment_tags import EmbodimentTag
import pytest


@pytest.mark.parametrize(
    "embodiment_tag",
    [
        EmbodimentTag.BOOSTER_T2_MOTION_COMMAND,
        EmbodimentTag.BOOSTER_T2_MOTION_COMMAND_WITH_HANDS,
    ],
)
def test_builtin_t2_configs_disable_world_yaw_by_default(embodiment_tag):
    config = embodiment_configs.MODALITY_CONFIGS[embodiment_tag.value]

    assert config["state"].random_yaw_rotation_6d_keys is None
    assert config["action"].random_yaw_rotation_6d_keys is None


@pytest.mark.parametrize(
    "config_name",
    [
        "t2_eqds_motion_command_config",
        "t2_eqds_motion_command_current_state_config",
        "t2_eqds_motion_command_hand_obs_config",
        "t2_eqds_motion_token_config",
        "t2_eqds_motion_token_hand_obs_config",
        "t2_eqds_motion_token_hand_obs_current_state_config",
    ],
)
def test_t2_example_configs_disable_world_yaw_by_default(config_name, monkeypatch):
    monkeypatch.setattr(embodiment_configs, "MODALITY_CONFIGS", {})
    config_path = (
        Path(__file__).resolve().parents[3] / "examples" / "T2MotionCommand" / f"{config_name}.py"
    )

    runpy.run_path(str(config_path))

    config = embodiment_configs.MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
    assert config["state"].random_yaw_rotation_6d_keys is None
    assert config["action"].random_yaw_rotation_6d_keys is None


def test_t2_motion_token_current_state_config_is_reference_baseline(monkeypatch):
    monkeypatch.setattr(embodiment_configs, "MODALITY_CONFIGS", {})
    config_path = (
        Path(__file__).resolve().parents[3]
        / "examples"
        / "T2MotionCommand"
        / "t2_eqds_motion_token_hand_obs_current_state_config.py"
    )

    runpy.run_path(str(config_path))

    config = embodiment_configs.MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value]
    assert config["video"].modality_keys == ["ego_view", "wrist_left", "wrist_right"]
    assert config["state"].delta_indices == [0]
    assert config["state"].modality_keys[-6:] == [
        "hand_left_position",
        "hand_left_velocity",
        "hand_left_effort",
        "hand_right_position",
        "hand_right_velocity",
        "hand_right_effort",
    ]
    assert config["action"].delta_indices == list(range(40))
    assert config["action"].modality_keys == ["motion_token", "hand_left", "hand_right"]
