# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest
from scripts.deployment.t2_eqd_deploy_contract import (
    CONTROL_CONTRACT_METADATA_KEY,
    apply_t2_eqd_deploy_contract,
    load_t2_eqd_deploy_contract,
)


def _payload() -> dict:
    control_names = tuple(f"joint_{index}" for index in range(31))
    policy_names = tuple(reversed(control_names))
    stiffness = np.linspace(20.0, 80.0, 31)
    effort = np.linspace(40.0, 100.0, 31)
    return {
        "schema_version": 2,
        "task_name": "t2_eqds",
        "control_joint_names": control_names,
        "policy_joint_names": policy_names,
        "default_joint_pos_control": np.linspace(-0.3, 0.3, 31).tolist(),
        "joint_position_limit_lower": np.full(31, -2.0).tolist(),
        "joint_position_limit_upper": np.full(31, 2.0).tolist(),
        "stiffness": stiffness.tolist(),
        "damping": np.linspace(1.0, 4.0, 31).tolist(),
        "effort_limit": effort.tolist(),
        "residual_action_scale_control": (0.25 * effort / stiffness).tolist(),
        "residual_action_scale_factor": 0.25,
        "residual_action_clip": 10.0,
        "action_offset_source": "reference_joint_position",
        "base_angular_velocity_source": "mujoco_free_joint_qvel_3_to_6",
        "torque_limit_model": "constant_effort",
        "control_frequency_hz": 50.0,
        "physics_timestep_s": 0.002,
        "physics_substeps": 10,
        "initial_root_position": [0.0, 0.0, 1.0],
        "disable_self_collision": True,
        "mjcf_sha256": "a" * 64,
        "provenance": {"source_onnx_sha256": "b" * 64},
    }


def _write_model(path: Path, payload: dict | None) -> None:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["motion_cmd"], ["output"])],
        "test",
        [helper.make_tensor_value_info("motion_cmd", TensorProto.FLOAT, [1, 31])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 31])],
    )
    model = helper.make_model(graph)
    if payload is not None:
        helper.set_model_props(
            model,
            {CONTROL_CONTRACT_METADATA_KEY: json.dumps(payload, separators=(",", ":"))},
        )
    onnx.save(model, path)


def test_load_and_apply_contract(tmp_path: Path) -> None:
    path = tmp_path / "controller.onnx"
    payload = _payload()
    _write_model(path, payload)
    contract = load_t2_eqd_deploy_contract(path)

    task_cfg = SimpleNamespace(
        robot=SimpleNamespace(
            joint_names=list(payload["control_joint_names"]),
            sim_joint_names=list(payload["policy_joint_names"]),
        ),
        policy=SimpleNamespace(onnx_model_path="old", action_offset_source="default"),
        booster=SimpleNamespace(motor_cmd_weight=0.0),
        policy_dt=0.01,
        mujoco=SimpleNamespace(
            decimation=1,
            init_pos=[0.0, 0.0, 0.0],
            disable_self_collision=False,
        ),
    )
    apply_t2_eqd_deploy_contract(task_cfg, contract)

    assert contract.control_to_policy.tolist() == list(reversed(range(31)))
    np.testing.assert_allclose(task_cfg.robot.joint_stiffness, payload["stiffness"])
    np.testing.assert_allclose(task_cfg.robot.joint_damping, payload["damping"])
    assert task_cfg.robot.action_scale_factor == 0.25
    assert task_cfg.policy.onnx_model_path == str(path.resolve())
    assert task_cfg.policy.action_offset_source == "command"
    assert task_cfg.booster.motor_cmd_weight == 1.0
    assert task_cfg.policy_dt == pytest.approx(0.02)
    assert task_cfg.mujoco.decimation == 10
    assert task_cfg.mujoco.disable_self_collision is True


def test_missing_contract_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "controller.onnx"
    _write_model(path, None)
    with pytest.raises(ValueError, match="missing required metadata"):
        load_t2_eqd_deploy_contract(path)


def test_joint_order_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "controller.onnx"
    payload = _payload()
    _write_model(path, payload)
    contract = load_t2_eqd_deploy_contract(path)
    task_cfg = SimpleNamespace(
        robot=SimpleNamespace(
            joint_names=list(reversed(payload["control_joint_names"])),
            sim_joint_names=list(payload["policy_joint_names"]),
        ),
        policy=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="control joint order"):
        apply_t2_eqd_deploy_contract(task_cfg, contract)


def test_unsupported_residual_scale_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    payload["residual_action_scale_factor"] = 0.5
    path = tmp_path / "scale.onnx"
    _write_model(path, payload)
    contract = load_t2_eqd_deploy_contract(path)
    task_cfg = SimpleNamespace(
        robot=SimpleNamespace(
            joint_names=list(payload["control_joint_names"]),
            sim_joint_names=list(payload["policy_joint_names"]),
        ),
        policy=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="residual_action_scale_factor=0.25"):
        apply_t2_eqd_deploy_contract(task_cfg, contract)
