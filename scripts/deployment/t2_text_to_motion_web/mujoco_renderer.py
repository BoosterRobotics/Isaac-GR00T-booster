#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fallback line-oriented T2 MJCF renderer for controller-disabled mode."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np


RENDER_WIDTH = 640
RENDER_HEIGHT = 438
RENDER_IMAGE_MIME = "image/jpeg"
RENDER_GHOST_MIME = "image/png"
RENDER_JPEG_QUALITY = 82


POLICY_JOINT_NAMES = (
    "aa_head_yaw_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "waist_yaw_joint",
    "left_elbow_yaw_joint",
    "right_elbow_yaw_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
)


def _quat_from_rotation_6d(value: np.ndarray) -> np.ndarray:
    columns = np.asarray(value, dtype=np.float64).reshape(3, 2)
    first = columns[:, 0]
    first_norm = np.linalg.norm(first)
    second_raw = columns[:, 1]
    if first_norm <= 1.0e-6 or np.linalg.norm(second_raw) <= 1.0e-6:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    first /= first_norm
    second = second_raw - np.dot(first, second_raw) * first
    second_norm = np.linalg.norm(second)
    if second_norm <= 1.0e-6:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    second /= second_norm
    third = np.cross(first, second)
    matrix = np.stack((first, second, third), axis=1)
    import scipy.spatial.transform

    xyzw = scipy.spatial.transform.Rotation.from_matrix(matrix).as_quat()
    return np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _run(mjcf_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, RENDER_WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, RENDER_HEIGHT)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.9
    camera.azimuth = 135
    camera.elevation = -13
    joint_qpos = {}
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is not None:
            joint_qpos[name] = int(model.jnt_qposadr[joint_id])
    missing = [name for name in POLICY_JOINT_NAMES if name not in joint_qpos]
    if missing:
        raise ValueError(f"MJCF is missing policy joints: {missing}")
    print(
        json.dumps(
            {
                "status": "ready",
                "nq": model.nq,
                "joint_order": list(POLICY_JOINT_NAMES),
                "render_image_mime": RENDER_IMAGE_MIME,
                "render_width": RENDER_WIDTH,
                "render_height": RENDER_HEIGHT,
            }
        ),
        flush=True,
    )

    floor_geom_ids = {
        geom_id
        for geom_id in range(model.ngeom)
        if (
            (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id))
            and any(token in name.lower() for token in ("floor", "ground"))
        )
    }

    def set_pose(positions: np.ndarray, orientation: np.ndarray, root: np.ndarray) -> None:
        if positions.shape != (31,) or orientation.shape != (6,) or root.shape != (3,):
            raise ValueError(
                "Expected joint_pos_policy [31], root_orientation_6d [6], "
                f"and root_position [3]; got {positions.shape}, {orientation.shape}, {root.shape}"
            )
        data.qpos[:] = 0.0
        data.qpos[:7] = [*root, 1.0, 0.0, 0.0, 0.0]
        data.qpos[3:7] = _quat_from_rotation_6d(orientation)
        for name, value in zip(POLICY_JOINT_NAMES, positions, strict=True):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            address = int(model.jnt_qposadr[joint_id])
            data.qpos[address] = value
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        camera.lookat[:] = [root[0], root[1], max(root[2], 0.55)]

    def render_rgb() -> np.ndarray:
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=camera)
        return renderer.render()[..., :3].copy()

    def render_ghost(
        positions: np.ndarray,
        orientations: np.ndarray,
        roots: np.ndarray | None,
    ) -> str:
        horizon = positions.shape[0]
        if horizon < 1 or orientations.shape != (horizon, 6):
            raise ValueError("Ghost trajectory has inconsistent horizon")
        if roots is None:
            roots = np.repeat(np.asarray([[0.0, 0.0, 0.979]], dtype=np.float64), horizon, axis=0)
        if roots.shape != (horizon, 3):
            raise ValueError("Ghost root trajectory must have shape [T, 3]")
        composite = np.zeros((RENDER_HEIGHT, RENDER_WIDTH, 4), dtype=np.float32)
        # Draw the farthest pose first so the current prediction remains the clearest ghost.
        for index in reversed(range(horizon)):
            set_pose(positions[index], orientations[index], roots[index])
            rgb = render_rgb().astype(np.float32) / 255.0
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera)
            segmentation = renderer.render()
            renderer.disable_segmentation_rendering()
            geom_ids = segmentation[..., 0]
            if floor_geom_ids:
                mask = ~np.isin(geom_ids, tuple(floor_geom_ids))
            else:
                mask = geom_ids > 0
            tint = np.asarray([0.36, 0.92, 0.58], dtype=np.float32)
            rgb = rgb * 0.42 + tint.reshape(1, 1, 3) * 0.58
            alpha = (0.025 + 0.12 * (1.0 - index / max(horizon - 1, 1))) * mask
            destination_alpha = composite[..., 3]
            output_alpha = alpha + destination_alpha * (1.0 - alpha)
            numerator = rgb * alpha[..., None] + composite[..., :3] * destination_alpha[
                ..., None
            ] * (1.0 - alpha[..., None])
            composite[..., :3] = np.divide(
                numerator,
                np.maximum(output_alpha[..., None], 1.0e-6),
                out=np.zeros_like(numerator),
                where=output_alpha[..., None] > 1.0e-6,
            )
            composite[..., 3] = output_alpha
        buffer = BytesIO()
        Image.fromarray(np.clip(composite * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGBA").save(
            buffer,
            format="PNG",
        )
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    for line in sys.stdin:
        try:
            request = json.loads(line)
            positions = np.asarray(request["joint_pos_policy"], dtype=np.float64)
            orientation = np.asarray(request["root_orientation_6d"], dtype=np.float64)
            command = request.get("command", "render")
            if command == "ghost":
                if positions.ndim != 2:
                    raise ValueError(
                        f"Expected ghost joint positions [T, 31], got {positions.shape}"
                    )
                if orientation.ndim != 2 or orientation.shape[0] != positions.shape[0]:
                    raise ValueError("Ghost orientation horizon does not match joint horizon")
                roots_value = request.get("root_position")
                roots = None if roots_value is None else np.asarray(roots_value, dtype=np.float64)
                image = render_ghost(positions, orientation, roots)
                result = {
                    "status": "ok",
                    "image_mime": RENDER_GHOST_MIME,
                    "image_base64": image,
                }
            else:
                root_position = np.asarray(
                    request.get("root_position") or [0.0, 0.0, 0.979], dtype=np.float64
                )
                set_pose(positions, orientation, root_position)
                rgb = render_rgb()
                buffer = BytesIO()
                Image.fromarray(rgb).save(
                    buffer,
                    format="JPEG",
                    quality=RENDER_JPEG_QUALITY,
                    subsampling=2,
                )
                result = {
                    "status": "ok",
                    "image_mime": RENDER_IMAGE_MIME,
                    "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }
            print(json.dumps(result), flush=True)
        except Exception as exc:
            print(
                json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}), flush=True
            )
    renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf-path", type=Path, required=True)
    _run(parser.parse_args().mjcf_path)
