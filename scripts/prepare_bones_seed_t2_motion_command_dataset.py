#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert retargeted Bones Seed motions into T2 motion-reference data.

The resulting LeRobot v2.1 dataset has no video. Each frame contains deployment-
visible proprioception, a fine-grained text task, and a 71D reference: 31 joint
positions, 31 joint velocities, canonical world-frame root orientation 6D, and
canonical root position 3D. The loader converts position chunks into the current
root frame before normalization. Contiguous regions covered by atomic annotations
lasting 10 seconds or longer are excluded before episode boundaries are assigned.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from t2_booster_contract import CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS, POLICY_JOINT_NAMES
from t2_motion_command_adapter import (
    CONTROL_TO_POLICY,
    align_quat_to_first_yaw,
    quat_inverse_wxyz,
    quaternion_matrix_wxyz,
    rotation_6d_from_quat_wxyz,
    yaw_quat_wxyz,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "outputs/t2_eqd/bones_seed_annotation_manifest.parquet"
DEFAULT_MOTION_ROOT = Path("/Workspace2/hanjunwei/gitRepo/IM_retargeter/outputs2/Bones-npz")
DEFAULT_OUTPUT = REPO_ROOT / "outputs/t2_motion_command/bones_seed_lerobot_t2m"
FPS = 50.0
ACTION_HORIZON = 40
CHUNK_SIZE = 1000
DEFAULT_WORKERS = 16
DEFAULT_QUANTILE_STRIDE = 100
PROGRESS_INTERVAL_SECONDS = 10.0

STATE_GROUPS = {
    "joint_pos": (0, 31),
    "joint_vel": (31, 62),
    "root_orientation_6d": (62, 68),
    "base_ang_vel": (68, 71),
}
ACTION_GROUPS = {
    "motion_joint_pos": (0, 31),
    "motion_joint_vel": (31, 62),
    "motion_root_orientation_6d": (62, 68),
    "motion_root_position": (68, 71),
}


@dataclass(frozen=True)
class Segment:
    source_frame_start: int
    source_frame_end_exclusive: int
    state: np.ndarray
    action: np.ndarray
    root_position_stats_samples: np.ndarray
    task_indices: np.ndarray
    tasks: tuple[str, ...]


@dataclass(frozen=True)
class MotionResult:
    motion_id: str
    motion_relpath: str
    source_num_frames: int
    segments: tuple[Segment, ...]
    excluded_long_atomic_frames: int
    discarded_short_frames: int


class StreamingStats:
    """Exact moments/extrema with deterministic strided quantile samples."""

    def __init__(self, dimensions: dict[str, int], quantile_stride: int):
        if quantile_stride < 1:
            raise ValueError("quantile_stride must be positive")
        self.dimensions = dimensions
        self.quantile_stride = quantile_stride
        self.count = {key: 0 for key in dimensions}
        self.sum = {key: np.zeros(dim, dtype=np.float64) for key, dim in dimensions.items()}
        self.sum_sq = {key: np.zeros(dim, dtype=np.float64) for key, dim in dimensions.items()}
        self.minimum = {
            key: np.full(dim, np.inf, dtype=np.float64) for key, dim in dimensions.items()
        }
        self.maximum = {
            key: np.full(dim, -np.inf, dtype=np.float64) for key, dim in dimensions.items()
        }
        self.samples: dict[str, list[np.ndarray]] = {key: [] for key in dimensions}

    def update(self, key: str, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float32)
        expected_dim = self.dimensions[key]
        if values.ndim != 2 or values.shape[1] != expected_dim:
            raise ValueError(f"Invalid {key} values for statistics: {values.shape}")
        if len(values) == 0:
            return
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite values in {key}")

        start = self.count[key]
        self.count[key] += len(values)
        values64 = values.astype(np.float64)
        self.sum[key] += values64.sum(axis=0)
        self.sum_sq[key] += np.square(values64).sum(axis=0)
        self.minimum[key] = np.minimum(self.minimum[key], values64.min(axis=0))
        self.maximum[key] = np.maximum(self.maximum[key], values64.max(axis=0))
        sample_mask = (start + np.arange(len(values))) % self.quantile_stride == 0
        if np.any(sample_mask):
            self.samples[key].append(values[sample_mask].copy())

    def finish(self, feature_metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        fingerprints: dict[str, str] = {}
        for key, dim in self.dimensions.items():
            count = self.count[key]
            if count == 0:
                raise ValueError(f"Cannot compute statistics for empty feature {key}")
            mean = self.sum[key] / count
            variance = np.maximum(self.sum_sq[key] / count - np.square(mean), 0.0)
            samples = np.concatenate(self.samples[key], axis=0)
            if samples.ndim != 2 or samples.shape[1] != dim:
                raise AssertionError(f"Invalid quantile sample for {key}: {samples.shape}")
            result[key] = {
                "mean": mean.tolist(),
                "std": np.sqrt(variance).tolist(),
                "min": self.minimum[key].tolist(),
                "max": self.maximum[key].tolist(),
                "q01": np.quantile(samples, 0.01, axis=0).tolist(),
                "q99": np.quantile(samples, 0.99, axis=0).tolist(),
            }
            fingerprints[key] = _stats_fingerprint(key, feature_metadata[key])
        result["__fingerprints__"] = fingerprints
        return result


def _stats_fingerprint(feature_name: str, feature_metadata: dict[str, Any]) -> str:
    payload = {
        "feature": feature_name,
        "dtype": feature_metadata.get("dtype"),
        "shape": feature_metadata.get("shape"),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _fixed_list(array: np.ndarray) -> pa.FixedSizeListArray:
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a matrix, got {array.shape}")
    return pa.FixedSizeListArray.from_arrays(
        pa.array(array.reshape(-1), type=pa.float32()), array.shape[1]
    )


def _rotate_inverse_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1.0e-8):
        raise ValueError("Root quaternion contains a near-zero value")
    quaternion = quaternion / norm
    inverse_xyz = -quaternion[:, 1:]
    cross = 2.0 * np.cross(inverse_xyz, vector)
    return (vector + quaternion[:, :1] * cross + np.cross(inverse_xyz, cross)).astype(np.float32)


def _canonical_root_position(root_position: np.ndarray, root_quat: np.ndarray) -> np.ndarray:
    """Express world positions in the fixed frame defined by the first root yaw."""

    first_yaw_inverse = quat_inverse_wxyz(yaw_quat_wxyz(root_quat[0]))
    rotation = quaternion_matrix_wxyz(first_yaw_inverse)
    return ((root_position - root_position[0]) @ rotation.T).astype(np.float32)


def _sample_local_root_position_targets(
    root_position: np.ndarray,
    root_quat: np.ndarray,
    anchor_stride: int,
) -> np.ndarray:
    """Sample 40-step current-root-frame targets for normalization statistics."""

    num_anchors = len(root_position) - ACTION_HORIZON + 1
    anchors = np.arange(0, num_anchors, anchor_stride, dtype=np.int64)
    indices = anchors[:, None] + np.arange(ACTION_HORIZON, dtype=np.int64)[None]
    delta = root_position[indices] - root_position[anchors, None]
    current_rotation = quaternion_matrix_wxyz(root_quat[anchors])
    local = np.einsum("ati,aij->atj", delta, current_rotation)
    return local.reshape(-1, 3).astype(np.float32)


def _frame_labels(
    events: list[dict[str, Any]],
    fallback: str,
    num_frames: int,
    max_atomic_duration: float,
) -> tuple[list[str], np.ndarray]:
    labels = [fallback] * num_frames
    excluded = np.zeros(num_frames, dtype=bool)
    if not events:
        return labels, excluded

    duration = max(float(event["end_time"]) for event in events)
    timestamps = np.arange(num_frames, dtype=np.float64) / max(num_frames - 1, 1) * duration
    for event_index, event in enumerate(events):
        start = float(event["start_time"])
        end = float(event["end_time"])
        mask = np.logical_and(timestamps >= start, timestamps < end)
        if event_index == len(events) - 1:
            mask |= timestamps == end
        if end - start >= max_atomic_duration - 1.0e-9:
            excluded |= mask
        else:
            description = str(event["description"]).strip()
            for index in np.flatnonzero(mask):
                labels[int(index)] = description
    return labels, excluded


def _valid_ranges(valid: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    ranges: list[tuple[int, int]] = []
    discarded = 0
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start >= ACTION_HORIZON:
            ranges.append((int(start), int(end)))
        else:
            discarded += int(end - start)
    return ranges, discarded


def _load_motion(
    row: dict[str, Any],
    motion_root: Path,
    task_to_index: dict[str, int],
    max_atomic_duration: float,
    stats_anchor_stride: int,
) -> MotionResult:
    motion_id = str(row["motion_id"])
    motion_relpath = str(row["motion_relpath"])
    path = motion_root / motion_relpath
    with np.load(path, allow_pickle=False) as data:
        required = {
            "fps",
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "joint_names",
            "body_quat_w",
            "body_ang_vel_w",
            "body_names",
        }
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"Motion {path} is missing fields: {missing}")
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        joint_names = [str(value) for value in data["joint_names"].tolist()]
        body_names = [str(value) for value in data["body_names"].tolist()]
        if set(joint_names) != set(CONTROL_JOINT_NAMES):
            raise ValueError(f"Motion {path} joint names do not match Booster T2")
        if "trunk" not in body_names:
            raise ValueError(f"Motion {path} has no trunk body")
        joint_indices = [joint_names.index(name) for name in CONTROL_JOINT_NAMES]
        trunk_index = body_names.index("trunk")
        joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)[:, joint_indices]
        joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)[:, joint_indices]
        body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float32)
        root_quat = np.asarray(data["body_quat_w"], dtype=np.float32)[:, trunk_index]
        root_ang_vel = np.asarray(data["body_ang_vel_w"], dtype=np.float32)[:, trunk_index]
        root_pos = body_pos_w[:, trunk_index]

    if not math.isclose(fps, FPS, rel_tol=0.0, abs_tol=1.0e-4):
        raise ValueError(f"Motion {path} is {fps:g} Hz; expected {FPS:g} Hz")
    if joint_pos.shape != joint_vel.shape or joint_pos.ndim != 2 or joint_pos.shape[1] != 31:
        raise ValueError(f"Invalid joint arrays in {path}: {joint_pos.shape}, {joint_vel.shape}")
    if (
        root_quat.shape != (len(joint_pos), 4)
        or root_ang_vel.shape != (len(joint_pos), 3)
        or root_pos.shape != (len(joint_pos), 3)
    ):
        raise ValueError(
            f"Invalid root arrays in {path}: pos={root_pos.shape}, quat={root_quat.shape}, "
            f"ang_vel={root_ang_vel.shape}"
        )
    if not all(
        np.all(np.isfinite(value))
        for value in (joint_pos, joint_vel, root_pos, root_quat, root_ang_vel)
    ):
        raise ValueError(f"Motion {path} contains non-finite values")

    labels, excluded = _frame_labels(
        list(row["temporal_events"] or []),
        str(row["content_natural_desc_1"]).strip(),
        len(joint_pos),
        max_atomic_duration,
    )
    ranges, discarded = _valid_ranges(~excluded)
    base_ang_vel = _rotate_inverse_wxyz(root_quat, root_ang_vel)

    default_joint_pos_policy = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[CONTROL_TO_POLICY]
    joint_pos_policy = joint_pos[:, CONTROL_TO_POLICY]
    joint_vel_policy = joint_vel[:, CONTROL_TO_POLICY]
    segments = []
    for start, end in ranges:
        positions = joint_pos_policy[start:end]
        velocities = joint_vel_policy[start:end]
        canonical_root_quat = align_quat_to_first_yaw(root_quat[start:end])
        canonical_root_pos = _canonical_root_position(root_pos[start:end], root_quat[start:end])
        root_orientation_6d = rotation_6d_from_quat_wxyz(canonical_root_quat)
        state = np.concatenate(
            (
                positions - default_joint_pos_policy,
                velocities,
                root_orientation_6d,
                base_ang_vel[start:end],
            ),
            axis=1,
        ).astype(np.float32)
        action = np.concatenate(
            (positions, velocities, root_orientation_6d, canonical_root_pos), axis=1
        ).astype(np.float32)
        root_position_stats_samples = _sample_local_root_position_targets(
            canonical_root_pos,
            canonical_root_quat,
            stats_anchor_stride,
        )
        descriptions = labels[start:end]
        task_indices = np.asarray([task_to_index[value] for value in descriptions], dtype=np.int64)
        segments.append(
            Segment(
                source_frame_start=start,
                source_frame_end_exclusive=end,
                state=state,
                action=action,
                root_position_stats_samples=root_position_stats_samples,
                task_indices=task_indices,
                tasks=tuple(dict.fromkeys(descriptions)),
            )
        )
    return MotionResult(
        motion_id=motion_id,
        motion_relpath=motion_relpath,
        source_num_frames=len(joint_pos),
        segments=tuple(segments),
        excluded_long_atomic_frames=int(excluded.sum()),
        discarded_short_frames=discarded,
    )


def _episode_path(root: Path, episode_index: int) -> Path:
    return (
        root
        / "data"
        / f"chunk-{episode_index // CHUNK_SIZE:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _write_episode(
    root: Path,
    episode_index: int,
    global_frame_start: int,
    segment: Segment,
) -> None:
    length = len(segment.state)
    if segment.state.shape != (length, 71) or segment.action.shape != (length, 71):
        raise ValueError(
            f"Invalid episode arrays: state={segment.state.shape}, action={segment.action.shape}"
        )
    frame_index = np.arange(length, dtype=np.int64)
    table = pa.Table.from_arrays(
        [
            _fixed_list(segment.state),
            _fixed_list(segment.action),
            pa.array(frame_index / FPS, type=pa.float32()),
            pa.array(frame_index, type=pa.int64()),
            pa.array(np.full(length, episode_index, dtype=np.int64)),
            pa.array(global_frame_start + frame_index, type=pa.int64()),
            pa.array(segment.task_indices, type=pa.int64()),
        ],
        names=[
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ],
    )
    path = _episode_path(root, episode_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _state_names() -> list[str]:
    names = []
    for group in ("joint_pos", "joint_vel"):
        names.extend(f"{group}.{joint_name}" for joint_name in POLICY_JOINT_NAMES)
    names.extend(f"root_orientation_6d.{axis}" for axis in range(6))
    names.extend(("base_ang_vel.x", "base_ang_vel.y", "base_ang_vel.z"))
    if len(names) != 71:
        raise AssertionError(f"Expected 71 state names, got {len(names)}")
    return names


def _action_names() -> list[str]:
    names = [f"motion_joint_pos.{name}" for name in POLICY_JOINT_NAMES]
    names.extend(f"motion_joint_vel.{name}" for name in POLICY_JOINT_NAMES)
    names.extend(f"motion_root_orientation_6d.{axis}" for axis in range(6))
    names.extend(f"motion_root_position.{axis}" for axis in range(3))
    if len(names) != 71:
        raise AssertionError(f"Expected 71 action names, got {len(names)}")
    return names


def _feature_metadata() -> dict[str, dict[str, Any]]:
    scalar = {"dtype": "int64", "shape": [1], "names": None}
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": [71],
            "names": _state_names(),
        },
        "action": {
            "dtype": "float32",
            "shape": [71],
            "names": _action_names(),
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": scalar,
        "episode_index": scalar,
        "index": scalar,
        "task_index": scalar,
    }


def _modality() -> dict[str, Any]:
    return {
        "state": {
            key: {"start": start, "end": end, "original_key": "observation.state"}
            for key, (start, end) in STATE_GROUPS.items()
        },
        "action": {
            key: {"start": start, "end": end, "original_key": "action"}
            for key, (start, end) in ACTION_GROUPS.items()
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def _load_manifest(
    path: Path, max_motions: int | None, threshold_override: float | None
) -> tuple[list[dict[str, Any]], float]:
    table = pq.read_table(
        path,
        columns=[
            "motion_id",
            "motion_relpath",
            "content_natural_desc_1",
            "temporal_events",
        ],
    )
    if max_motions is not None:
        table = table.slice(0, max_motions)
    rows = table.to_pylist()
    metadata = table.schema.metadata or {}
    threshold = (
        threshold_override
        if threshold_override is not None
        else float(metadata.get(b"bones_seed.max_atomic_event_duration_seconds", b"10.0"))
    )
    if threshold <= 0:
        raise ValueError("Maximum atomic-event duration must be positive")
    return rows, threshold


def _task_index(rows: list[dict[str, Any]], max_atomic_duration: float) -> dict[str, int]:
    descriptions: set[str] = set()
    for row in rows:
        fallback = str(row["content_natural_desc_1"]).strip()
        if not fallback:
            raise ValueError(f"Motion {row['motion_id']} has an empty global description")
        descriptions.add(fallback)
        for event in row["temporal_events"] or []:
            duration = float(event["end_time"]) - float(event["start_time"])
            if duration < max_atomic_duration - 1.0e-9:
                description = str(event["description"]).strip()
                if not description:
                    raise ValueError(f"Motion {row['motion_id']} has an empty temporal label")
                descriptions.add(description)
    return {description: index for index, description in enumerate(sorted(descriptions))}


def _format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def convert(args: argparse.Namespace) -> dict[str, Any]:
    manifest = args.annotation_manifest.expanduser().resolve()
    motion_root = args.motion_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Annotation manifest does not exist: {manifest}")
    if not motion_root.is_dir():
        raise FileNotFoundError(f"Motion root does not exist: {motion_root}")
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    rows, max_atomic_duration = _load_manifest(
        manifest, args.max_motions, args.max_atomic_event_duration_seconds
    )
    if not rows:
        raise ValueError("The annotation manifest selected no motions")
    task_to_index = _task_index(rows, max_atomic_duration)
    temporary_root = Path(tempfile.mkdtemp(prefix=f".{output.name}.converting.", dir=output.parent))
    stats = StreamingStats(
        {"observation.state": 71, "action": 71, "timestamp": 1},
        quantile_stride=args.stats_quantile_stride,
    )
    root_position_stats = StreamingStats(
        {"motion_root_position": 3},
        quantile_stride=1,
    )
    episodes: list[dict[str, Any]] = []
    total_frames = 0
    excluded_frames = 0
    discarded_short_frames = 0
    motions_without_episode = 0
    started_at = time.monotonic()
    last_report_at = started_at

    def submit(executor: ThreadPoolExecutor, index: int) -> Future[MotionResult]:
        return executor.submit(
            _load_motion,
            rows[index],
            motion_root,
            task_to_index,
            max_atomic_duration,
            args.stats_quantile_stride,
        )

    try:
        with ThreadPoolExecutor(
            max_workers=args.workers, thread_name_prefix="t2-motion-command"
        ) as executor:
            pending: deque[tuple[int, Future[MotionResult]]] = deque()
            next_index = 0
            while next_index < min(len(rows), args.workers * 2):
                pending.append((next_index, submit(executor, next_index)))
                next_index += 1

            completed_motions = 0
            while pending:
                _row_index, future = pending.popleft()
                result = future.result()
                if next_index < len(rows):
                    pending.append((next_index, submit(executor, next_index)))
                    next_index += 1

                excluded_frames += result.excluded_long_atomic_frames
                discarded_short_frames += result.discarded_short_frames
                if not result.segments:
                    motions_without_episode += 1
                for segment_index, segment in enumerate(result.segments):
                    episode_index = len(episodes)
                    _write_episode(temporary_root, episode_index, total_frames, segment)
                    timestamps = np.arange(len(segment.state), dtype=np.float32)[:, None] / FPS
                    stats.update("observation.state", segment.state)
                    stats.update("action", segment.action)
                    root_position_stats.update(
                        "motion_root_position", segment.root_position_stats_samples
                    )
                    stats.update("timestamp", timestamps)
                    episodes.append(
                        {
                            "episode_index": episode_index,
                            "tasks": list(segment.tasks),
                            "length": len(segment.state),
                            "motion_id": result.motion_id,
                            "motion_relpath": result.motion_relpath,
                            "segment_index": segment_index,
                            "source_num_frames": result.source_num_frames,
                            "source_frame_start": segment.source_frame_start,
                            "source_frame_end_exclusive": segment.source_frame_end_exclusive,
                        }
                    )
                    total_frames += len(segment.state)

                completed_motions += 1
                now = time.monotonic()
                if now - last_report_at >= PROGRESS_INTERVAL_SECONDS or completed_motions == len(
                    rows
                ):
                    elapsed = now - started_at
                    rate = completed_motions / elapsed if elapsed else 0.0
                    eta = (len(rows) - completed_motions) / rate if rate else 0.0
                    print(
                        f"[t2-motion-command-data] motions={completed_motions}/{len(rows)} "
                        f"episodes={len(episodes)} frames={total_frames} rate={rate:.1f}/s "
                        f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}",
                        flush=True,
                    )
                    last_report_at = now

        if not episodes:
            raise ValueError("No motion segment is long enough for the 40-step action horizon")
        meta_dir = temporary_root / "meta"
        features = _feature_metadata()
        info = {
            "codebase_version": "v2.1",
            "robot_type": "booster_t2_motion_command",
            "total_episodes": len(episodes),
            "total_frames": total_frames,
            "total_tasks": len(task_to_index),
            "chunks_size": CHUNK_SIZE,
            "fps": int(FPS),
            "splits": {"train": f"0:{len(episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "features": features,
            "total_chunks": math.ceil(len(episodes) / CHUNK_SIZE),
            "total_videos": 0,
        }
        tasks = [
            {"task_index": index, "task": description}
            for description, index in sorted(task_to_index.items(), key=lambda item: item[1])
        ]
        _write_json(meta_dir / "info.json", info)
        _write_json(meta_dir / "modality.json", _modality())
        _write_jsonl(meta_dir / "episodes.jsonl", episodes)
        _write_jsonl(meta_dir / "tasks.jsonl", tasks)
        finished_stats = stats.finish(features)
        sampled_root_stats = root_position_stats.finish(
            {"motion_root_position": {"dtype": "float32", "shape": [3]}}
        )["motion_root_position"]
        for stat_name, values in sampled_root_stats.items():
            if stat_name == "__fingerprints__":
                continue
            finished_stats["action"][stat_name][68:71] = values

        # The yaw augmenter can rotate world-frame orientations through the full
        # circle, so percentile and min/max bounds must cover the representation,
        # rather than only the unaugmented motion headings.
        for modality in ("observation.state", "action"):
            orientation_start = 62 if modality == "observation.state" else 62
            orientation_end = 68
            for stat_name in ("min", "q01"):
                finished_stats[modality][stat_name][orientation_start:orientation_end] = [-1.0] * 6
            for stat_name in ("max", "q99"):
                finished_stats[modality][stat_name][orientation_start:orientation_end] = [1.0] * 6
        _write_json(meta_dir / "stats.json", finished_stats)
        report = {
            "annotation_manifest": str(manifest),
            "motion_root": str(motion_root),
            "output": str(output),
            "motions_selected": len(rows),
            "motions_without_usable_episode": motions_without_episode,
            "episodes": len(episodes),
            "frames": total_frames,
            "tasks": len(task_to_index),
            "fps": FPS,
            "state_dim": 71,
            "motion_reference_dim": 71,
            "root_trajectory_position_dim": 3,
            "controller_motion_command_dim": 680,
            "controller_future_frames": 10,
            "joint_order": list(POLICY_JOINT_NAMES),
            "action_horizon": ACTION_HORIZON,
            "max_atomic_event_duration_seconds": max_atomic_duration,
            "excluded_long_atomic_frames": excluded_frames,
            "discarded_short_valid_frames": discarded_short_frames,
            "stats_quantile_stride": args.stats_quantile_stride,
            "elapsed_seconds": time.monotonic() - started_at,
        }
        _write_json(meta_dir / "conversion_report.json", report)
        os.replace(temporary_root, output)
        print(f"[t2-motion-command-data] ready: {output}", flush=True)
        return report
    except BaseException:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--motion-root", type=Path, default=DEFAULT_MOTION_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-motions", type=int, default=None)
    parser.add_argument("--max-atomic-event-duration-seconds", type=float, default=None)
    parser.add_argument("--stats-quantile-stride", type=int, default=DEFAULT_QUANTILE_STRIDE)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.max_motions is not None and args.max_motions < 1:
        parser.error("--max-motions must be positive")
    if args.stats_quantile_stride < 1:
        parser.error("--stats-quantile-stride must be positive")
    return args


def main() -> None:
    convert(_parse_args())


if __name__ == "__main__":
    main()
