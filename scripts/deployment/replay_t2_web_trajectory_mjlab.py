#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay a web-console T2 trajectory through the training-style MJLab plant.

The web console already contains the complete autoregressive reference after
replanning.  This diagnostic intentionally bypasses GR00T and re-runs only the
EQD controller plus the MJLab plant, so a disagreement cannot be attributed to
language generation or browser stepping.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from t2_booster_contract import (  # noqa: E402
    CONTROL_JOINT_NAMES,
    DECIMATION,
    DEFAULT_JOINT_POS,
    SIM_DT,
)
import t2_mjlab_sim  # noqa: E402
from t2_motion_command_adapter import (  # noqa: E402
    POLICY_TO_CONTROL,
    T2EqdOnnxController,
    rotation_matrix_from_6d,
)


CONTROL_HZ = 1.0 / (SIM_DT * DECIMATION)
ACTION_DIM = len(CONTROL_JOINT_NAMES)


def _numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _root_quat_wxyz(simulator) -> np.ndarray:
    xyzw = _numpy(simulator.robot_root_states[:, 3:7]).astype(np.float32)
    return xyzw[:, [3, 0, 1, 2]]


def _default_joint_pos(simulator) -> np.ndarray:
    return np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None] + _numpy(
        simulator.default_dof_pos_offset
    ).astype(np.float32)


def _quaternion_wxyz_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert one SO(3) matrix to a normalized wxyz quaternion."""
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    quaternion = np.empty(4, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion[:] = (
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        )
    else:
        axis = int(np.argmax(np.diag(matrix)))
        next_axis = (axis + 1) % 3
        last_axis = (axis + 2) % 3
        scale = (
            np.sqrt(
                1.0
                + matrix[axis, axis]
                - matrix[next_axis, next_axis]
                - matrix[last_axis, last_axis]
            )
            * 2.0
        )
        quaternion[axis + 1] = 0.25 * scale
        quaternion[0] = (matrix[last_axis, next_axis] - matrix[next_axis, last_axis]) / scale
        quaternion[next_axis + 1] = (matrix[next_axis, axis] + matrix[axis, next_axis]) / scale
        quaternion[last_axis + 1] = (matrix[last_axis, axis] + matrix[axis, last_axis]) / scale
    quaternion /= np.linalg.norm(quaternion)
    return quaternion.astype(np.float32)


def _load_trajectory(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    if path.suffix == ".npz":
        archive = np.load(path)
        action = np.asarray(archive["action"], dtype=np.float32)
        state = np.asarray(archive["state"], dtype=np.float32)
        if action.ndim != 2 or action.shape[1] != 68 or state.shape != (len(action), 105):
            raise ValueError("Training archive must contain action [T,68] and state [T,105]")
        trajectory = {
            "motion_joint_pos": action[:, :31],
            "motion_joint_vel": action[:, 31:62],
            "motion_root_orientation_6d": action[:, 62:68],
        }
        root_matrix = rotation_matrix_from_6d(action[0, 62:68])
        initial = {
            "root_quat_wxyz": _quaternion_wxyz_from_matrix(root_matrix),
            "root_ang_vel": root_matrix @ state[0, 3:6],
            "joint_pos": action[0, :31][POLICY_TO_CONTROL],
            "joint_vel": action[0, 31:62][POLICY_TO_CONTROL],
        }
        return trajectory, initial

    value = json.loads(path.read_text())
    if "trajectory" in value:
        value = value["trajectory"]
    expected = {
        "motion_joint_pos": 31,
        "motion_joint_vel": 31,
        "motion_root_orientation_6d": 6,
    }
    result = {}
    for key, width in expected.items():
        array = np.asarray(value[key], dtype=np.float32)
        if array.ndim == 3:
            if array.shape[0] != 1:
                raise ValueError(f"{key} has unexpected batch shape {array.shape}")
            array = array[0]
        if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
            raise ValueError(f"{key} must be finite [T, {width}], got {array.shape}")
        result[key] = array
    horizons = {value.shape[0] for value in result.values()}
    if len(horizons) != 1:
        raise ValueError(f"Trajectory groups have different horizons: {horizons}")
    return result, None


def replay(
    trajectory_path: Path,
    output_path: Path,
    controller_path: Path,
    mjcf_path: Path | None,
    device: str,
    delay_mode: str,
    frames: int | None,
    seed: int,
) -> dict[str, object]:
    trajectory, recorded_initial = _load_trajectory(trajectory_path)
    horizon = min(value.shape[0] for value in trajectory.values())
    frame_count = horizon if frames is None else min(int(frames), horizon)
    if frame_count <= 0:
        raise ValueError("frames must be positive")
    if delay_mode not in {"training", "none"}:
        raise ValueError("delay_mode must be training or none")

    # The checked-in MJLab config samples the task's 0..8-frame actuator lag.
    # For a clean plant comparison, replace that range with a deterministic 0.
    if delay_mode == "none":
        t2_mjlab_sim.ACTUATOR_DELAY_FRAMES = (0, 0)

    # This host has the frozen MJCF and actuator contract in the repository but
    # not the original private Booster training checkout.  The simulator uses
    # the frozen constants above, so only the provenance validator is skipped
    # for this diagnostic replay.
    original_validator = t2_mjlab_sim.validate_persisted_contract
    try:
        original_validator(Path(t2_mjlab_sim.DEFAULT_BOOSTER_TRAIN_ROOT))
    except FileNotFoundError:
        t2_mjlab_sim.validate_persisted_contract = lambda _root: {
            "status": "skipped_private_training_checkout_missing"
        }

    controller = T2EqdOnnxController(controller_path)
    try:
        simulator, build_info, asset = t2_mjlab_sim.build_t2_mjlab_simulator(
            mjcf_path=mjcf_path,
            num_envs=1,
            max_episode_length_s=(frame_count + 5) / CONTROL_HZ,
            device=device,
            seed=seed,
            disable_dr=True,
        )
    finally:
        t2_mjlab_sim.validate_persisted_contract = original_validator
    try:
        simulator.reset_from_motion_starts(
            root_pos=np.array([[0.0, 0.0, 1.05]], dtype=np.float32),
            root_quat_wxyz=(
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
                if recorded_initial is None
                else recorded_initial["root_quat_wxyz"][None]
            ),
            root_lin_vel=np.zeros((1, 3), dtype=np.float32),
            root_ang_vel=(
                np.zeros((1, 3), dtype=np.float32)
                if recorded_initial is None
                else recorded_initial["root_ang_vel"][None]
            ),
            joint_pos=(
                np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None]
                if recorded_initial is None
                else recorded_initial["joint_pos"][None]
            ),
            joint_vel=(
                np.zeros((1, ACTION_DIM), dtype=np.float32)
                if recorded_initial is None
                else recorded_initial["joint_vel"][None]
            ),
            enable_dr=False,
        )
        controller.reset(_root_quat_wxyz(simulator)[0])
        default_joint_pos = _default_joint_pos(simulator)[0]

        actual_joint_pos = []
        reference_joint_pos = []
        requested_targets = []
        executed_targets = []
        residuals = []
        root_states = []
        root_heights = []
        projected_gravity = []
        base_ang_vel = []
        joint_vel = []
        qpos = []
        qvel = []
        contact_counts = []
        for frame in range(frame_count):
            root_quat = _root_quat_wxyz(simulator)[0]
            window = np.minimum(frame + np.arange(10), horizon - 1)
            output = controller.infer(
                reference_joint_pos_policy=trajectory["motion_joint_pos"][window],
                reference_joint_vel_policy=trajectory["motion_joint_vel"][window],
                reference_root_orientation_6d=trajectory["motion_root_orientation_6d"][window],
                projected_gravity=_numpy(simulator.projected_gravity)[0],
                base_ang_vel=_numpy(simulator.base_ang_vel)[0],
                joint_pos_control=_numpy(simulator.dof_pos)[0],
                joint_vel_control=_numpy(simulator.dof_vel)[0],
                root_quat_wxyz=root_quat,
                default_joint_pos_control=default_joint_pos,
            )
            target = output.absolute_joint_target_control[None]
            action, executed = simulator.absolute_joint_targets_to_action(target)
            simulator.step(action)

            actual_joint_pos.append(_numpy(simulator.dof_pos)[0].copy())
            reference_joint_pos.append(trajectory["motion_joint_pos"][frame][POLICY_TO_CONTROL])
            requested_targets.append(target[0].copy())
            executed_targets.append(executed[0].copy())
            residuals.append(output.residual_action_policy.copy())
            root_state = _numpy(simulator.robot_root_states)[0].copy()
            root_states.append(root_state)
            root_heights.append(float(root_state[2]))
            projected_gravity.append(_numpy(simulator.projected_gravity)[0].copy())
            base_ang_vel.append(_numpy(simulator.base_ang_vel)[0].copy())
            joint_vel.append(_numpy(simulator.dof_vel)[0].copy())
            qpos.append(simulator.qpos(0).copy())
            qvel.append(_numpy(simulator.robot.data.joint_vel[0]).copy())
            contact_force = _numpy(simulator.contact_forces)[0]
            contact_counts.append(
                int(np.count_nonzero(np.linalg.norm(contact_force, axis=-1) > 0.1))
            )

        actual_joint_pos = np.asarray(actual_joint_pos)
        reference_joint_pos = np.asarray(reference_joint_pos)
        requested_targets = np.asarray(requested_targets)
        executed_targets = np.asarray(executed_targets)
        residuals = np.asarray(residuals)
        root_states = np.asarray(root_states)
        projected_gravity = np.asarray(projected_gravity)
        base_ang_vel = np.asarray(base_ang_vel)
        joint_vel = np.asarray(joint_vel)
        qpos = np.asarray(qpos)
        qvel = np.asarray(qvel)
        joint_error = actual_joint_pos - reference_joint_pos
        target_error = executed_targets - actual_joint_pos
        fallen = (root_heights[-1] < 0.55) or (float(projected_gravity[-1, 2]) > -0.5)
        summary: dict[str, object] = {
            "trajectory": str(trajectory_path.resolve()),
            "mjcf_path": str(asset.mjcf_path.resolve()),
            "controller": str(controller_path.resolve()),
            "delay_mode": delay_mode,
            "initial_state": "recorded" if recorded_initial is not None else "standing",
            "device": device,
            "frames": frame_count,
            "control_hz": CONTROL_HZ,
            "max_abs_reference_error_rad": float(np.max(np.abs(joint_error))),
            "mean_abs_reference_error_rad": float(np.mean(np.abs(joint_error))),
            "p95_abs_reference_error_rad": float(np.percentile(np.abs(joint_error), 95)),
            "max_abs_target_tracking_error_rad": float(np.max(np.abs(target_error))),
            "mean_abs_target_tracking_error_rad": float(np.mean(np.abs(target_error))),
            "max_residual": float(np.max(np.abs(residuals))),
            "max_joint_speed_rad_s": float(np.max(np.abs(joint_vel))),
            "minimum_root_height_m": float(np.min(root_heights)),
            "final_root_position_m": root_states[-1, :3].tolist(),
            "root_xy_displacement_m": float(
                np.linalg.norm(root_states[-1, :2] - root_states[0, :2])
            ),
            "fallen": bool(fallen),
            "max_contact_count": int(max(contact_counts, default=0)),
            "build": build_info,
            "worst_joint_indices": np.argsort(np.mean(np.abs(joint_error), axis=0))[-8:][
                ::-1
            ].tolist(),
            "worst_joint_names": [
                CONTROL_JOINT_NAMES[index]
                for index in np.argsort(np.mean(np.abs(joint_error), axis=0))[-8:][::-1]
            ],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            actual_joint_pos=actual_joint_pos,
            reference_joint_pos=reference_joint_pos,
            requested_targets=requested_targets,
            executed_targets=executed_targets,
            residuals=residuals,
            root_states=root_states,
            projected_gravity=projected_gravity,
            base_ang_vel=base_ang_vel,
            joint_vel=joint_vel,
            qpos=qpos,
            qvel=qvel,
        )
        output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        simulator.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--controller",
        type=Path,
        default=REPO_ROOT
        / "checkpoints/2026-07-29_19-41-43_t2_scale_bones_f10d2a2_12kX8_2_model_15000.onnx",
    )
    parser.add_argument("--mjcf", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--delay-mode", choices=("training", "none"), default="training")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()
    print(
        json.dumps(
            replay(
                args.trajectory,
                args.output,
                args.controller,
                args.mjcf,
                args.device,
                args.delay_mode,
                args.frames,
                args.seed,
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
