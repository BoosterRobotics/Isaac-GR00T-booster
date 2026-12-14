# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render open-loop GR00T G1 action chunks as a MuJoCo comparison video."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_INPUT_PATH = Path("/tmp/groot_g1_text_to_motion.npz")
DEFAULT_MJCF_PATH = Path(
    "/home/ubuntu/projects/GMR/assets/unitree_g1/g1_mocap_29dof_with_hands.xml"
)
DEFAULT_OUTPUT_PATH = Path("/tmp/groot_g1_text_to_motion_mujoco.mp4")

ARM_JOINT_SUFFIXES = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_joint",
    "wrist_roll_joint",
    "wrist_pitch_joint",
    "wrist_yaw_joint",
)
HAND_JOINT_SUFFIXES = (
    "hand_index_0_joint",
    "hand_index_1_joint",
    "hand_middle_0_joint",
    "hand_middle_1_joint",
    "hand_thumb_0_joint",
    "hand_thumb_1_joint",
    "hand_thumb_2_joint",
)
WAIST_JOINT_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
LEG_NEUTRAL = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0], dtype=np.float64)
ACTION_DIMS = {"waist": 3, "left_arm": 7, "right_arm": 7, "left_hand": 7, "right_hand": 7}


@dataclass(frozen=True)
class MotionClip:
    prompt: str
    actions: dict[str, np.ndarray]

    @property
    def horizon(self) -> int:
        return next(iter(self.actions.values())).shape[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render a probe_g1_text_to_motion.py bundle in a bare G1 MuJoCo scene. "
            "The base and legs remain fixed; waist, arms, and hands are kinematic targets."
        )
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument(
        "--metadata-path",
        type=Path,
        help="Defaults to the input NPZ path with a .json suffix.",
    )
    parser.add_argument("--mjcf-path", type=Path, default=DEFAULT_MJCF_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--tile-height", type=int, default=480)
    parser.add_argument("--repeat-frames", type=int, default=2)
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument("--azimuth", type=float, default=180.0)
    parser.add_argument("--elevation", type=float, default=-7.0)
    parser.add_argument("--distance", type=float, default=2.25)
    return parser.parse_args()


def discover_motion_prefixes(keys: list[str]) -> list[str]:
    suffix = ".action.left_arm"
    prefixes = sorted(key[: -len(suffix)] for key in keys if key.endswith(suffix))
    if not prefixes:
        raise ValueError("Bundle contains no prompt action groups")
    return prefixes


def load_motion_bundle(npz_path: Path, metadata_path: Path | None = None) -> list[MotionClip]:
    npz_path = npz_path.expanduser().resolve()
    metadata_path = (
        metadata_path.expanduser().resolve()
        if metadata_path is not None
        else npz_path.with_suffix(".json")
    )
    if not npz_path.is_file():
        raise FileNotFoundError(f"Motion bundle does not exist: {npz_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Motion metadata does not exist: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prompts = metadata.get("prompts")
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) for p in prompts):
        raise ValueError("Metadata must contain a non-empty string list at 'prompts'")

    clips = []
    with np.load(npz_path) as bundle:
        prefixes = discover_motion_prefixes(bundle.files)
        if len(prefixes) != len(prompts):
            raise ValueError(
                f"Found {len(prefixes)} action groups but metadata contains {len(prompts)} prompts"
            )
        for prompt, prefix in zip(prompts, prefixes, strict=True):
            actions = {}
            horizons = set()
            for group, expected_dim in ACTION_DIMS.items():
                key = f"{prefix}.action.{group}"
                if key not in bundle:
                    raise ValueError(f"Motion bundle is missing {key}")
                value = np.asarray(bundle[key], dtype=np.float64)
                if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != expected_dim:
                    raise ValueError(
                        f"Expected {key} shape [1, T, {expected_dim}], got {value.shape}"
                    )
                if not np.isfinite(value).all():
                    raise ValueError(f"Motion bundle contains non-finite values in {key}")
                actions[group] = value[0]
                horizons.add(value.shape[1])
            if len(horizons) != 1:
                raise ValueError(f"Action groups for {prompt!r} have inconsistent horizons")
            clips.append(MotionClip(prompt=prompt, actions=actions))
    return clips


def timeline_indices(horizon: int, *, repeat_frames: int, hold_frames: int) -> list[int]:
    if horizon <= 0:
        raise ValueError("Motion horizon must be positive")
    if repeat_frames <= 0 or hold_frames < 0:
        raise ValueError("repeat_frames must be positive and hold_frames must be non-negative")
    return (
        [0] * hold_frames
        + np.repeat(np.arange(horizon), repeat_frames).tolist()
        + [horizon - 1] * hold_frames
    )


def _joint_names(side: str, suffixes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{side}_{suffix}" for suffix in suffixes)


def _joint_qpos_address(model: Any, mujoco: Any, joint_name: str) -> tuple[int, int]:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise ValueError(f"MJCF is missing required joint: {joint_name}")
    return joint_id, int(model.jnt_qposadr[joint_id])


def _set_joint_group(
    qpos: np.ndarray,
    values: np.ndarray,
    joint_names: tuple[str, ...],
    *,
    model: Any,
    mujoco: Any,
) -> int:
    clipped_count = 0
    for value, joint_name in zip(values, joint_names, strict=True):
        joint_id, qpos_address = _joint_qpos_address(model, mujoco, joint_name)
        target = float(value)
        if model.jnt_limited[joint_id]:
            lower, upper = model.jnt_range[joint_id]
            clipped = float(np.clip(target, lower, upper))
            clipped_count += int(clipped != target)
            target = clipped
        qpos[qpos_address] = target
    return clipped_count


def build_qpos_trajectories(
    clips: list[MotionClip], model: Any, mujoco: Any
) -> tuple[list[np.ndarray], list[int]]:
    trajectories = []
    clipped_counts = []
    for clip in clips:
        qpos_trajectory = np.zeros((clip.horizon, model.nq), dtype=np.float64)
        clipped_count = 0
        for step in range(clip.horizon):
            qpos = qpos_trajectory[step]
            qpos[:7] = (0.0, 0.0, 0.78, 1.0, 0.0, 0.0, 0.0)
            clipped_count += _set_joint_group(
                qpos,
                LEG_NEUTRAL,
                _joint_names(
                    "left",
                    (
                        "hip_pitch_joint",
                        "hip_roll_joint",
                        "hip_yaw_joint",
                        "knee_joint",
                        "ankle_pitch_joint",
                        "ankle_roll_joint",
                    ),
                ),
                model=model,
                mujoco=mujoco,
            )
            clipped_count += _set_joint_group(
                qpos,
                LEG_NEUTRAL,
                _joint_names(
                    "right",
                    (
                        "hip_pitch_joint",
                        "hip_roll_joint",
                        "hip_yaw_joint",
                        "knee_joint",
                        "ankle_pitch_joint",
                        "ankle_roll_joint",
                    ),
                ),
                model=model,
                mujoco=mujoco,
            )
            clipped_count += _set_joint_group(
                qpos, clip.actions["waist"][step], WAIST_JOINT_NAMES, model=model, mujoco=mujoco
            )
            for side in ("left", "right"):
                clipped_count += _set_joint_group(
                    qpos,
                    clip.actions[f"{side}_arm"][step],
                    _joint_names(side, ARM_JOINT_SUFFIXES),
                    model=model,
                    mujoco=mujoco,
                )
                clipped_count += _set_joint_group(
                    qpos,
                    clip.actions[f"{side}_hand"][step],
                    _joint_names(side, HAND_JOINT_SUFFIXES),
                    model=model,
                    mujoco=mujoco,
                )
        trajectories.append(qpos_trajectory)
        clipped_counts.append(clipped_count)
    return trajectories, clipped_counts


def _label_frame(cv2: Any, frame: np.ndarray, prompt: str) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (frame.shape[1] - 12, 58), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, dst=frame)
    cv2.putText(
        frame,
        prompt,
        (28, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )


def render_video(
    clips: list[MotionClip],
    *,
    mjcf_path: Path,
    output_path: Path,
    fps: float,
    tile_width: int,
    tile_height: int,
    repeat_frames: int,
    hold_seconds: float,
    azimuth: float,
    elevation: float,
    distance: float,
) -> None:
    import cv2
    import mujoco

    if len(clips) != 4:
        raise ValueError(f"The comparison renderer requires exactly four clips, got {len(clips)}")
    if fps <= 0 or tile_width <= 0 or tile_height <= 0 or hold_seconds < 0:
        raise ValueError(
            "FPS and tile dimensions must be positive; hold duration cannot be negative"
        )
    horizons = {clip.horizon for clip in clips}
    if len(horizons) != 1:
        raise ValueError(f"Clips have inconsistent horizons: {sorted(horizons)}")
    if not mjcf_path.is_file():
        raise FileNotFoundError(f"MJCF does not exist: {mjcf_path}")

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    trajectories, clipped_counts = build_qpos_trajectories(clips, model, mujoco)
    data = [mujoco.MjData(model) for _ in clips]
    renderer = mujoco.Renderer(model, height=tile_height, width=tile_width)

    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.0, 0.0, 0.64)
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (tile_width * 2, tile_height * 2),
    )
    if not writer.isOpened():
        renderer.close()
        raise RuntimeError(f"OpenCV could not open the MP4 writer: {output_path}")

    hold_frames = int(round(hold_seconds * fps))
    indices = timeline_indices(
        next(iter(horizons)), repeat_frames=repeat_frames, hold_frames=hold_frames
    )
    try:
        for step in indices:
            tiles = []
            for clip, qpos_trajectory, datum in zip(clips, trajectories, data, strict=True):
                datum.qpos[:] = qpos_trajectory[step]
                mujoco.mj_forward(model, datum)
                renderer.update_scene(datum, camera=camera)
                tile = renderer.render().copy()
                _label_frame(cv2, tile, clip.prompt)
                tiles.append(tile)
            grid = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
            writer.write(cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
        renderer.close()

    for clip, clipped_count in zip(clips, clipped_counts, strict=True):
        print(f"{clip.prompt}: clipped {clipped_count} joint targets to MJCF limits")
    print(f"Rendered {len(indices)} frames at {fps:g} FPS: {output_path}")


def main() -> None:
    args = parse_args()
    clips = load_motion_bundle(args.input_path, args.metadata_path)
    render_video(
        clips,
        mjcf_path=args.mjcf_path.expanduser().resolve(),
        output_path=args.output_path,
        fps=args.fps,
        tile_width=args.tile_width,
        tile_height=args.tile_height,
        repeat_frames=args.repeat_frames,
        hold_seconds=args.hold_seconds,
        azimuth=args.azimuth,
        elevation=args.elevation,
        distance=args.distance,
    )


if __name__ == "__main__":
    main()
