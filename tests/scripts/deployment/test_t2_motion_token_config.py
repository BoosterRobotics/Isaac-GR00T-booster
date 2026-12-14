from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_config():
    path = (
        Path(__file__).resolve().parents[3]
        / "examples"
        / "T2MotionToken"
        / "t2_motion_token_config.py"
    )
    spec = importlib.util.spec_from_file_location("t2_motion_token_config", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.t2_motion_token_config


def test_default_t2_motion_token_config_is_hand_aware() -> None:
    state_keys = _load_config()["state"].modality_keys

    assert state_keys == [
        "joint_pos",
        "joint_vel",
        "root_orientation_6d",
        "base_ang_vel",
        "hand_left_position",
        "hand_left_velocity",
        "hand_left_effort",
        "hand_right_position",
        "hand_right_velocity",
        "hand_right_effort",
    ]
