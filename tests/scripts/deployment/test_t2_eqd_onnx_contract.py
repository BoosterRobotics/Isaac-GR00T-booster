# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest


SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
WORKER_DIR = SCRIPTS_DIR / "deployment/t2_text_to_motion_web"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(WORKER_DIR))

from controller_worker import _pd_effort_limited_torque  # noqa: E402
from t2_booster_contract import (  # noqa: E402
    CONTROL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    POLICY_JOINT_NAMES,
)
from t2_motion_command_adapter import (  # noqa: E402
    CONTROL_CONTRACT_METADATA_KEY,
    T2EqdControlContract,
)


def _metadata_payload() -> dict[str, object]:
    stiffness = np.linspace(20.0, 80.0, 31)
    effort = np.linspace(10.0, 40.0, 31)
    return {
        "schema_version": 2,
        "task_name": "t2_eqds",
        "control_joint_names": list(CONTROL_JOINT_NAMES),
        "policy_joint_names": list(POLICY_JOINT_NAMES),
        "default_joint_pos_control": list(DEFAULT_JOINT_POS),
        "joint_position_limit_lower": [-4.0] * 31,
        "joint_position_limit_upper": [4.0] * 31,
        "stiffness": stiffness.tolist(),
        "damping": np.linspace(0.5, 2.0, 31).tolist(),
        "effort_limit": effort.tolist(),
        "residual_action_clip": 10.0,
        "residual_action_scale_factor": 0.25,
        "residual_action_scale_control": (0.25 * effort / stiffness).tolist(),
        "action_offset_source": "reference_joint_position",
        "base_angular_velocity_source": "mujoco_free_joint_qvel_3_to_6",
        "torque_limit_model": "constant_effort",
        "control_frequency_hz": 50.0,
        "physics_timestep_s": 0.002,
        "physics_substeps": 10,
        "initial_root_position": [0.0, 0.0, 1.0],
        "disable_self_collision": True,
        "mjcf_sha256": "b" * 64,
        "provenance": {"source_onnx_sha256": "a" * 64},
    }


def _metadata(payload: dict[str, object] | None = None) -> dict[str, str]:
    value = _metadata_payload() if payload is None else payload
    return {CONTROL_CONTRACT_METADATA_KEY: json.dumps(value, sort_keys=True)}


def test_t2_eqd_contract_parses_onnx_metadata() -> None:
    contract = T2EqdControlContract.from_custom_metadata(_metadata())

    assert contract.task_name == "t2_eqds"
    assert contract.physics_substeps == 10
    assert contract.torque_limit_model == "constant_effort"
    np.testing.assert_allclose(
        contract.residual_action_scale_control,
        0.25 * contract.effort_limit / contract.stiffness,
    )


def test_t2_eqd_contract_requires_embedded_metadata() -> None:
    with pytest.raises(ValueError, match="missing required metadata"):
        T2EqdControlContract.from_custom_metadata({})


def test_t2_eqd_contract_rejects_joint_order_mismatch() -> None:
    payload = _metadata_payload()
    payload["control_joint_names"] = list(reversed(CONTROL_JOINT_NAMES))

    with pytest.raises(ValueError, match="control joint order"):
        T2EqdControlContract.from_custom_metadata(_metadata(payload))


def test_t2_eqd_contract_rejects_inconsistent_action_scale() -> None:
    payload = _metadata_payload()
    payload["residual_action_scale_control"] = [1.0] * 31

    with pytest.raises(ValueError, match="action scale"):
        T2EqdControlContract.from_custom_metadata(_metadata(payload))


def test_t2_eqd_contract_requires_authoritative_base_angular_velocity_source() -> None:
    payload = _metadata_payload()
    payload["base_angular_velocity_source"] = "body_frame_rotated"

    with pytest.raises(ValueError, match="base_angular_velocity_source"):
        T2EqdControlContract.from_custom_metadata(_metadata(payload))


def test_t2_eqds_plant_uses_pd_with_constant_effort_clamp() -> None:
    torque = _pd_effort_limited_torque(
        target=np.asarray([2.0, -1.0]),
        position=np.asarray([0.0, 0.0]),
        velocity=np.asarray([1.0, -2.0]),
        stiffness=np.asarray([10.0, 20.0]),
        damping=np.asarray([2.0, 3.0]),
        effort_limit=np.asarray([5.0, 8.0]),
    )

    np.testing.assert_array_equal(torque, np.asarray([5.0, -8.0]))
