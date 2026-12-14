#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Load and apply the Booster T2 EQD deployment contract embedded in ONNX."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx


CONTROL_CONTRACT_METADATA_KEY = "booster.t2_eqd.control_contract.v2"
CONTROL_CONTRACT_SCHEMA_VERSION = 2
T2_JOINT_COUNT = 31


def _finite_array(payload: dict[str, Any], key: str, size: int) -> np.ndarray:
    if key not in payload:
        raise ValueError(f"T2 ONNX control contract is missing {key!r}")
    value = np.asarray(payload[key], dtype=np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(
            f"T2 ONNX control contract {key!r} must have shape ({size},), got {value.shape}"
        )
    return value


def _positive_float(payload: dict[str, Any], key: str) -> float:
    value = float(payload.get(key, 0.0))
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"T2 ONNX control contract {key!r} must be finite and positive")
    return value


@dataclass(frozen=True)
class T2EqdDeployContract:
    source_path: Path
    metadata_sha256: str
    source_onnx_sha256: str
    control_joint_names: tuple[str, ...]
    policy_joint_names: tuple[str, ...]
    default_joint_pos_control: np.ndarray
    joint_position_limit_lower: np.ndarray
    joint_position_limit_upper: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    effort_limit: np.ndarray
    residual_action_scale_control: np.ndarray
    residual_action_scale_factor: float
    residual_action_clip: float
    control_frequency_hz: float
    physics_timestep_s: float
    physics_substeps: int
    initial_root_position: np.ndarray
    disable_self_collision: bool
    action_offset_source: str
    base_angular_velocity_source: str
    torque_limit_model: str
    mjcf_sha256: str

    @property
    def control_to_policy(self) -> np.ndarray:
        """Indices that turn a control-order vector into policy order."""

        return np.asarray(
            [self.control_joint_names.index(name) for name in self.policy_joint_names],
            dtype=np.int64,
        )

    @property
    def policy_to_control(self) -> np.ndarray:
        """Indices that turn a policy-order vector into control order."""

        return np.asarray(
            [self.policy_joint_names.index(name) for name in self.control_joint_names],
            dtype=np.int64,
        )

    @property
    def default_joint_pos_policy(self) -> np.ndarray:
        return self.default_joint_pos_control[self.control_to_policy]

    def summary(self) -> dict[str, Any]:
        return {
            "metadata_key": CONTROL_CONTRACT_METADATA_KEY,
            "metadata_sha256": self.metadata_sha256,
            "source_onnx_sha256": self.source_onnx_sha256,
            "joint_count": len(self.control_joint_names),
            "control_frequency_hz": self.control_frequency_hz,
            "physics_timestep_s": self.physics_timestep_s,
            "physics_substeps": self.physics_substeps,
            "kp_min": float(self.stiffness.min()),
            "kp_max": float(self.stiffness.max()),
            "kd_min": float(self.damping.min()),
            "kd_max": float(self.damping.max()),
            "action_clip": self.residual_action_clip,
        }


def load_t2_eqd_deploy_contract(model_path: Path) -> T2EqdDeployContract:
    source = model_path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"T2 controller ONNX does not exist: {source}")
    model = onnx.load(str(source), load_external_data=False)
    metadata = {item.key: item.value for item in model.metadata_props}
    raw = metadata.get(CONTROL_CONTRACT_METADATA_KEY)
    if raw is None:
        raise ValueError(
            f"Controller ONNX is missing required metadata {CONTROL_CONTRACT_METADATA_KEY!r}"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("T2 ONNX control contract is not valid JSON") from error
    if not isinstance(payload, dict):
        raise ValueError("T2 ONNX control contract must be a JSON object")
    if payload.get("schema_version") != CONTROL_CONTRACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported T2 contract schema {payload.get('schema_version')!r}; "
            f"expected {CONTROL_CONTRACT_SCHEMA_VERSION}"
        )
    if payload.get("task_name") != "t2_eqds":
        raise ValueError(f"Expected t2_eqds contract, got {payload.get('task_name')!r}")

    control_joint_names = tuple(str(name) for name in payload.get("control_joint_names", ()))
    policy_joint_names = tuple(str(name) for name in payload.get("policy_joint_names", ()))
    if (
        len(control_joint_names) != T2_JOINT_COUNT
        or len(set(control_joint_names)) != T2_JOINT_COUNT
    ):
        raise ValueError("T2 control_joint_names must contain 31 unique names")
    if len(policy_joint_names) != T2_JOINT_COUNT or set(policy_joint_names) != set(
        control_joint_names
    ):
        raise ValueError("T2 policy_joint_names must be a permutation of control_joint_names")

    lower = _finite_array(payload, "joint_position_limit_lower", T2_JOINT_COUNT)
    upper = _finite_array(payload, "joint_position_limit_upper", T2_JOINT_COUNT)
    if np.any(lower >= upper):
        raise ValueError("T2 joint position limits must satisfy lower < upper")
    physics_substeps = int(payload.get("physics_substeps", 0))
    if physics_substeps <= 0:
        raise ValueError("T2 ONNX control contract physics_substeps must be positive")
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("T2 ONNX control contract provenance must be an object")

    action_offset_source = str(payload.get("action_offset_source", ""))
    if action_offset_source != "reference_joint_position":
        raise ValueError(
            "T2 ONNX control contract action_offset_source must be 'reference_joint_position'"
        )
    torque_limit_model = str(payload.get("torque_limit_model", ""))
    if torque_limit_model != "constant_effort":
        raise ValueError("T2 ONNX control contract must use constant_effort torque limits")

    return T2EqdDeployContract(
        source_path=source,
        metadata_sha256=hashlib.sha256(raw.encode()).hexdigest(),
        source_onnx_sha256=str(provenance.get("source_onnx_sha256", "")),
        control_joint_names=control_joint_names,
        policy_joint_names=policy_joint_names,
        default_joint_pos_control=_finite_array(
            payload, "default_joint_pos_control", T2_JOINT_COUNT
        ),
        joint_position_limit_lower=lower,
        joint_position_limit_upper=upper,
        stiffness=_finite_array(payload, "stiffness", T2_JOINT_COUNT),
        damping=_finite_array(payload, "damping", T2_JOINT_COUNT),
        effort_limit=_finite_array(payload, "effort_limit", T2_JOINT_COUNT),
        residual_action_scale_control=_finite_array(
            payload, "residual_action_scale_control", T2_JOINT_COUNT
        ),
        residual_action_scale_factor=_positive_float(payload, "residual_action_scale_factor"),
        residual_action_clip=_positive_float(payload, "residual_action_clip"),
        control_frequency_hz=_positive_float(payload, "control_frequency_hz"),
        physics_timestep_s=_positive_float(payload, "physics_timestep_s"),
        physics_substeps=physics_substeps,
        initial_root_position=_finite_array(payload, "initial_root_position", 3),
        disable_self_collision=bool(payload.get("disable_self_collision", False)),
        action_offset_source=action_offset_source,
        base_angular_velocity_source=str(payload.get("base_angular_velocity_source", "")),
        torque_limit_model=torque_limit_model,
        mjcf_sha256=str(payload.get("mjcf_sha256", "")),
    )


def apply_t2_eqd_deploy_contract(task_cfg: Any, contract: T2EqdDeployContract) -> None:
    """Apply checkpoint-owned controller parameters before constructing the portal."""

    # The sandbox/hjw/t2 BMM policy computes residual action scale as
    # ``0.25 * effort / stiffness``.  Refuse a contract with a different
    # factor instead of silently running a differently scaled controller.
    if not np.isclose(contract.residual_action_scale_factor, 0.25, rtol=0.0, atol=1.0e-7):
        raise ValueError(
            "Booster sandbox/hjw/t2 policy only supports residual_action_scale_factor=0.25; "
            f"contract declares {contract.residual_action_scale_factor!r}"
        )

    robot = task_cfg.robot
    actual_control_names = tuple(str(name) for name in robot.joint_names)
    actual_policy_names = tuple(str(name) for name in robot.sim_joint_names)
    if actual_control_names != contract.control_joint_names:
        raise ValueError("Booster task control joint order does not match the ONNX contract")
    if actual_policy_names != contract.policy_joint_names:
        raise ValueError("Booster task policy joint order does not match the ONNX contract")

    robot.default_joint_pos = contract.default_joint_pos_control.tolist()
    robot.joint_pos_limit_low = contract.joint_position_limit_lower.tolist()
    robot.joint_pos_limit_high = contract.joint_position_limit_upper.tolist()
    robot.joint_stiffness = contract.stiffness.tolist()
    robot.joint_damping = contract.damping.tolist()
    robot.effort_limit = contract.effort_limit.tolist()
    robot.action_scale_factor = float(contract.residual_action_scale_factor)

    # ``MotorCmd.weight`` is the ROS2 low-level command ownership weight.  The
    # generic ControllerCfg default is zero (safe for non-Booster tasks), which
    # leaves the robot-side controller free to ignore the q/kp/kd command.  The
    # EQD portal owns the T2 command stream, so it must explicitly request full
    # command ownership.  MuJoCo has no equivalent field, which is why this
    # mismatch only appears on the real robot.
    if hasattr(task_cfg, "booster") and hasattr(task_cfg.booster, "motor_cmd_weight"):
        task_cfg.booster.motor_cmd_weight = 1.0

    policy = task_cfg.policy
    policy.onnx_model_path = str(contract.source_path)
    policy.action_offset_source = "command"
    if hasattr(task_cfg, "policy_dt"):
        task_cfg.policy_dt = 1.0 / contract.control_frequency_hz
    if hasattr(task_cfg, "mujoco"):
        task_cfg.mujoco.decimation = int(contract.physics_substeps)
        task_cfg.mujoco.init_pos = contract.initial_root_position.tolist()
        task_cfg.mujoco.disable_self_collision = bool(contract.disable_self_collision)


__all__ = [
    "CONTROL_CONTRACT_METADATA_KEY",
    "T2EqdDeployContract",
    "apply_t2_eqd_deploy_contract",
    "load_t2_eqd_deploy_contract",
]
