#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Line-oriented worker for the persisted Booster T2 EQD ONNX controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from t2_motion_command_adapter import T2EqdControlContract, T2EqdOnnxController  # noqa: E402


ACTUATOR_DELAY_MODES = ("none",)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quat_inverse_rotate_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a world-frame vector into the body frame."""
    w, x, y, z = np.asarray(quaternion, dtype=np.float64).reshape(4)
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    rotation = np.asarray(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=np.float64,
    ).reshape(3, 3)
    return (rotation.T @ vector).astype(np.float32)


def _pd_effort_limited_torque(
    target: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    stiffness: np.ndarray,
    damping: np.ndarray,
    effort_limit: np.ndarray,
) -> np.ndarray:
    torque = stiffness * (target - position) - damping * velocity
    return np.clip(torque, -effort_limit, effort_limit)


class T2MujocoRollout:
    """Minimal deterministic MuJoCo plant for the Booster T2 controller.

    The EQD network was trained against a simulated robot state, not against a
    previous target pose. This worker therefore advances the canonical T2 MJCF
    with the controller's position targets and reads qpos/qvel back for the
    next network call. Delay is disabled by default so the rollout is a clean
    controller/plant baseline. Every control and plant parameter is read from
    the versioned contract embedded in the controller ONNX.
    """

    def __init__(
        self,
        mjcf_path: Path,
        contract: T2EqdControlContract,
        actuator_delay_mode: str = "none",
        native_window: bool = False,
    ) -> None:
        if actuator_delay_mode not in ACTUATOR_DELAY_MODES:
            raise ValueError(
                f"actuator_delay_mode must be one of {ACTUATOR_DELAY_MODES}, "
                f"got {actuator_delay_mode!r}"
            )
        self.actuator_delay_mode = actuator_delay_mode
        self.native_window = bool(native_window)
        if self.native_window:
            os.environ.pop("MUJOCO_GL", None)
        else:
            os.environ.setdefault("MUJOCO_GL", "egl")
        try:
            import mujoco
        except ImportError as error:  # pragma: no cover - deployment venv only
            raise ImportError("mujoco is required for the T2 EQD rollout") from error

        self.mujoco = mujoco
        mjcf_sha256 = _sha256(mjcf_path)
        if mjcf_sha256 != contract.mjcf_sha256:
            raise ValueError(
                "MJCF SHA-256 does not match the ONNX control contract: "
                f"expected {contract.mjcf_sha256}, got {mjcf_sha256}"
            )
        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.model.opt.timestep = contract.physics_timestep_s
        if contract.disable_self_collision:
            for geom_id in range(self.model.ngeom):
                geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                if geom_name and any(token in geom_name.lower() for token in ("floor", "ground")):
                    continue
                if self.model.geom_contype[geom_id] == 1:
                    self.model.geom_conaffinity[geom_id] = 0
        self.data = mujoco.MjData(self.model)
        self.contract = contract
        self.joint_ids: list[int] = []
        self.joint_qpos: list[int] = []
        self.joint_qvel: list[int] = []
        self.actuator_ids: list[int] = []
        for name in contract.control_joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"MJCF is missing T2 control joint {name!r}")
            self.joint_ids.append(joint_id)
            self.joint_qpos.append(int(self.model.jnt_qposadr[joint_id]))
            self.joint_qvel.append(int(self.model.jnt_dofadr[joint_id]))
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator_id < 0:
                raise ValueError(f"MJCF is missing T2 actuator {name!r}")
            self.actuator_ids.append(actuator_id)
        self.root_joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "world_joint")
        if self.root_joint_id < 0 or self.model.nq < 38 or self.model.nv < 37:
            raise ValueError(
                f"Unexpected T2 MJCF dimensions nq={self.model.nq}, nv={self.model.nv}"
            )
        self.root_qpos = int(self.model.jnt_qposadr[self.root_joint_id])
        self.root_qvel = int(self.model.jnt_dofadr[self.root_joint_id])
        self.substeps = contract.physics_substeps
        self.stiffness = contract.stiffness.astype(np.float64)
        self.damping = contract.damping.astype(np.float64)
        self.effort_limit = contract.effort_limit.astype(np.float64)
        self.default_joint_pos = contract.default_joint_pos_control.astype(np.float64)
        self.initial_root_position = contract.initial_root_position.astype(np.float64)
        self.delay_lags = np.zeros(len(contract.control_joint_names), dtype=np.int64)
        self.delay_ticks = np.zeros(len(contract.control_joint_names), dtype=np.int64)
        self.viewer = None
        if self.native_window:
            try:
                import mujoco.viewer

                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            except Exception as error:  # pragma: no cover - depends on display server
                raise RuntimeError(f"Native MuJoCo window failed to initialize: {error}") from error
        mjcf_joint_limits = np.asarray(self.model.jnt_range[self.joint_ids], dtype=np.float64)
        self._joint_limits = np.stack(
            (contract.joint_position_limit_lower, contract.joint_position_limit_upper), axis=-1
        ).astype(np.float64)
        if not np.allclose(mjcf_joint_limits, self._joint_limits, rtol=0.0, atol=1.0e-4):
            max_error = float(np.max(np.abs(mjcf_joint_limits - self._joint_limits)))
            raise ValueError(
                f"MJCF joint limits do not match the ONNX contract (max error {max_error:.6g})"
            )
        self.reset(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    def reset(self, root_quat_wxyz: np.ndarray) -> None:
        root_quat = np.asarray(root_quat_wxyz, dtype=np.float64).reshape(4)
        norm = np.linalg.norm(root_quat)
        if not np.isfinite(norm) or norm <= 1.0e-8:
            raise ValueError("MuJoCo reset quaternion is invalid")
        root_quat /= norm
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[self.root_qpos : self.root_qpos + 3] = self.initial_root_position
        self.data.qpos[self.root_qpos + 3 : self.root_qpos + 7] = root_quat
        self.data.qpos[self.joint_qpos] = self.default_joint_pos
        self.data.ctrl[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        viewer = getattr(self, "viewer", None)
        if viewer is not None and viewer.is_running():
            viewer.sync()

    def state(self) -> dict[str, np.ndarray | bool | None]:
        root_quat = self.data.qpos[self.root_qpos + 3 : self.root_qpos + 7].astype(np.float32)
        root_quat /= max(float(np.linalg.norm(root_quat)), 1.0e-8)
        projected_gravity = _quat_inverse_rotate_wxyz(root_quat, [0.0, 0.0, -1.0])
        # Preserve the authoritative t2_eqds MujocoController convention:
        # root_ang_vel_b receives the free-joint qvel rotational components
        # directly, without an additional frame rotation.
        base_ang_vel = self.data.qvel[self.root_qvel + 3 : self.root_qvel + 6].astype(np.float32)
        joint_pos = self.data.qpos[self.joint_qpos].astype(np.float32)
        joint_vel = self.data.qvel[self.joint_qvel].astype(np.float32)
        root_position = self.data.qpos[self.root_qpos : self.root_qpos + 3].astype(np.float32)
        fell = bool(root_position[2] < 0.55 or projected_gravity[2] > -0.5)
        return {
            "joint_pos_control": joint_pos,
            "joint_vel_control": joint_vel,
            "root_quat_wxyz": root_quat,
            "projected_gravity": projected_gravity,
            "base_ang_vel": base_ang_vel,
            "root_position": root_position,
            "fallen": fell,
            "qpos": self.data.qpos.astype(np.float32).copy(),
            "qvel": self.data.qvel.astype(np.float32).copy(),
            "simulation_time": float(self.data.time),
            "contact_count": int(self.data.ncon),
        }

    def step(self, target_control: np.ndarray) -> dict[str, np.ndarray | bool | None]:
        target = np.asarray(target_control, dtype=np.float64).reshape(31)
        if not np.all(np.isfinite(target)):
            raise ValueError("PD target contains non-finite values")
        for _ in range(self.substeps):
            position = self.data.qpos[self.joint_qpos]
            velocity = self.data.qvel[self.joint_qvel]
            self.data.ctrl[:] = 0.0
            self.data.ctrl[self.actuator_ids] = _pd_effort_limited_torque(
                target,
                position,
                velocity,
                self.stiffness,
                self.damping,
                self.effort_limit,
            )
            self.mujoco.mj_step(self.model, self.data)
        viewer = getattr(self, "viewer", None)
        if viewer is not None and viewer.is_running():
            viewer.sync()
        state = self.state()
        state["target_control"] = target.astype(np.float32)
        state["applied_target_control"] = target.astype(np.float32)
        return state

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def _array(payload: dict[str, Any], key: str) -> np.ndarray:
    value = np.asarray(payload[key], dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError(f"{key} contains non-finite values")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _run(
    controller_path: Path,
    mjcf_path: Path,
    actuator_delay_mode: str = "none",
    native_window: bool = False,
) -> None:
    controller = T2EqdOnnxController(controller_path)
    plant = T2MujocoRollout(
        mjcf_path, controller.control_contract, actuator_delay_mode, native_window=native_window
    )
    print(
        json.dumps(
            {
                "status": "ready",
                "controller_onnx": str(controller_path.resolve()),
                "mjcf_path": str(mjcf_path.resolve()),
                "simulator": "mujoco",
                "simulator_timestep": float(plant.model.opt.timestep),
                "simulator_substeps": plant.substeps,
                "actuator_delay_mode": plant.actuator_delay_mode,
                "actuator_delay_lags": plant.delay_lags.tolist(),
                "actuator_delay_ticks": plant.delay_ticks.tolist(),
                "motion_input": controller.motion_input_name,
                "state_input": controller.state_input_name,
                "output": controller.output_name,
                "providers": controller.session.get_providers(),
                "native_window": plant.native_window,
                "control_contract": controller.control_contract.summary(),
            }
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            command = request.get("command")
            if command == "reset":
                root_quat = _array(request, "root_quat_wxyz").reshape(4)
                plant.reset(root_quat)
                controller.reset(root_quat)
                result = {"status": "ok", **plant.state()}
            elif command == "infer":
                state = plant.state()
                output = controller.infer(
                    reference_joint_pos_policy=_array(
                        request, "reference_joint_pos_policy"
                    ).reshape(10, 31),
                    reference_joint_vel_policy=_array(
                        request, "reference_joint_vel_policy"
                    ).reshape(10, 31),
                    reference_root_orientation_6d=_array(
                        request, "reference_root_orientation_6d"
                    ).reshape(10, 6),
                    projected_gravity=np.asarray(state["projected_gravity"], dtype=np.float32),
                    base_ang_vel=np.asarray(state["base_ang_vel"], dtype=np.float32),
                    joint_pos_control=np.asarray(state["joint_pos_control"], dtype=np.float32),
                    joint_vel_control=np.asarray(state["joint_vel_control"], dtype=np.float32),
                    root_quat_wxyz=np.asarray(state["root_quat_wxyz"], dtype=np.float32),
                )
                simulated = plant.step(output.absolute_joint_target_control)
                result = {
                    "status": "ok",
                    # Expose the exact target used by the plant; final q-target
                    # joint-limit clipping is intentionally not part of EQD.
                    "absolute_joint_target_control": simulated["target_control"],
                    "residual_action_policy": output.residual_action_policy,
                    "simulation_joint_pos_control": simulated["joint_pos_control"],
                    "simulation_joint_vel_control": simulated["joint_vel_control"],
                    "simulation_root_quat_wxyz": simulated["root_quat_wxyz"],
                    "simulation_projected_gravity": simulated["projected_gravity"],
                    "simulation_base_ang_vel": simulated["base_ang_vel"],
                    "simulation_root_position": simulated["root_position"],
                    "simulation_fallen": simulated["fallen"],
                    "simulation_qpos": simulated["qpos"],
                    "simulation_qvel": simulated["qvel"],
                    "simulation_time": simulated["simulation_time"],
                    "simulation_contact_count": simulated["contact_count"],
                }
            else:
                raise ValueError(f"Unknown controller command: {command!r}")
            print(json.dumps(_jsonable(result)), flush=True)
        except Exception as exc:
            print(
                json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}),
                flush=True,
            )
    plant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller-onnx", type=Path, required=True)
    parser.add_argument("--mjcf-path", type=Path, required=True)
    parser.add_argument(
        "--actuator-delay-mode",
        choices=ACTUATOR_DELAY_MODES,
        default="none",
        help="Actuator delay model; none is the clean controller/plant baseline",
    )
    parser.add_argument(
        "--native-window",
        action="store_true",
        help="Open a native MuJoCo viewer window instead of producing web images",
    )
    args = parser.parse_args()
    _run(
        args.controller_onnx.expanduser().resolve(),
        args.mjcf_path.expanduser().resolve(),
        args.actuator_delay_mode,
        args.native_window,
    )
