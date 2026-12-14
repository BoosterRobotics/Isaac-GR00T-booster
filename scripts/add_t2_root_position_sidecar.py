#!/usr/bin/env python3

"""Add current-root-frame position support to an existing T2 LeRobot dataset.

The original T2 conversion already stores every field except root position. This
utility keeps those Parquet files byte-for-byte unchanged and writes one memory-
mapped ``.npy`` sidecar per data chunk. Metadata is activated only after all
sidecar chunks and normalization statistics have been written successfully.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from prepare_bones_seed_t2_motion_command_dataset import (
    StreamingStats,
    _canonical_root_position,
    _sample_local_root_position_targets,
    _stats_fingerprint,
)
from t2_motion_command_adapter import align_quat_to_first_yaw


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = REPO_ROOT / "outputs/t2_motion_command/bones_seed_lerobot"
DEFAULT_MOTION_ROOT = Path("/Workspace2/hanjunwei/gitRepo/IM_retargeter/outputs2/Bones-npz")
CHUNK_SIZE = 1000


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(values, dtype=np.float32), allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@lru_cache(maxsize=4)
def _load_motion_root(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {"body_names", "body_pos_w", "body_quat_w"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"Motion {path} is missing fields: {missing}")
        body_names = [str(value) for value in data["body_names"].tolist()]
        if "trunk" not in body_names:
            raise ValueError(f"Motion {path} has no trunk body")
        trunk_index = body_names.index("trunk")
        root_pos = np.asarray(data["body_pos_w"], dtype=np.float32)[:, trunk_index]
        root_quat = np.asarray(data["body_quat_w"], dtype=np.float32)[:, trunk_index]
    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"Motion {path} root position has shape {root_pos.shape}, expected [T, 3]")
    if root_quat.ndim != 2 or root_quat.shape[1] != 4 or len(root_pos) != len(root_quat):
        raise ValueError(f"Motion {path} root position/quaternion lengths do not match")
    return root_pos, root_quat


def _validate_existing_dataset(dataset: Path) -> tuple[dict, dict, dict, list[dict]]:
    meta = dataset / "meta"
    info = json.loads((meta / "info.json").read_text())
    modality = json.loads((meta / "modality.json").read_text())
    stats = json.loads((meta / "stats.json").read_text())
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    if info.get("robot_type") != "booster_t2_motion_command":
        raise ValueError(f"Unexpected dataset robot_type: {info.get('robot_type')!r}")
    if info.get("chunks_size") != CHUNK_SIZE:
        raise ValueError(f"Expected chunks_size={CHUNK_SIZE}, got {info.get('chunks_size')}")
    if info.get("features", {}).get("action", {}).get("shape") != [68]:
        raise ValueError("This sidecar upgrader expects the original 68D T2 action feature")
    if info.get("features", {}).get("observation.state", {}).get("shape") != [105]:
        raise ValueError("This sidecar upgrader expects the original 105D T2 state feature")
    if modality.get("action", {}).get("motion_root_orientation_6d", {}).get("end") != 68:
        raise ValueError("Original action root orientation slice must end at 68")
    if modality.get("state", {}).get("root_orientation_6d", {}).get("start") != 99:
        raise ValueError("Original state root orientation slice must start at 99")
    for position, episode in enumerate(episodes):
        if int(episode.get("episode_index", -1)) != position:
            raise ValueError(
                "Root-position sidecars require contiguous episode indices in metadata order; "
                f"entry {position} declares {episode.get('episode_index')!r}"
            )
    return info, modality, stats, episodes


def _already_upgraded(dataset: Path, info: dict, modality: dict) -> bool:
    sidecar = info.get("array_sidecars", {}).get("root.position")
    return (
        sidecar is not None
        and modality.get("action", {}).get("motion_root_position", {}).get("original_key")
        == "root.position"
        and (dataset / "root_position").is_dir()
    )


def upgrade(args: argparse.Namespace) -> None:
    dataset = args.dataset.expanduser().resolve()
    motion_root = args.motion_root.expanduser().resolve()
    if not dataset.is_dir() or not motion_root.is_dir():
        raise FileNotFoundError(f"Missing dataset or motion root: {dataset}, {motion_root}")
    info, modality, stats, episodes = _validate_existing_dataset(dataset)
    if _already_upgraded(dataset, info, modality):
        print(f"[t2-root-position] sidecar already active: {dataset}", flush=True)
        return
    if (dataset / "root_position").exists():
        if not args.replace_incomplete:
            raise FileExistsError(
                f"Refusing to use incomplete root-position sidecar: {dataset / 'root_position'}; "
                "pass --replace-incomplete only for a sidecar generated by this utility"
            )
        shutil.rmtree(dataset / "root_position")
    if not episodes:
        raise ValueError("Dataset contains no episodes")
    if args.stats_anchor_stride < 1:
        raise ValueError("stats_anchor_stride must be positive")

    temporary_root = Path(tempfile.mkdtemp(prefix=".root_position.", dir=dataset))
    root_stats = StreamingStats({"root.position": 3}, quantile_stride=1)
    chunk_values: list[np.ndarray] = []
    total_rows = 0
    started = time.monotonic()

    try:
        for episode_index, episode in enumerate(episodes):
            chunk_index = episode_index // CHUNK_SIZE
            relpath = str(episode["motion_relpath"])
            source_path = motion_root / relpath
            root_pos, root_quat = _load_motion_root(source_path)
            start = int(episode["source_frame_start"])
            end = int(episode["source_frame_end_exclusive"])
            if start < 0 or end > len(root_pos) or end - start != int(episode["length"]):
                raise ValueError(
                    f"Episode {episode_index} source range [{start}, {end}) is invalid for {source_path}"
                )
            segment_pos = _canonical_root_position(root_pos[start:end], root_quat[start:end])
            segment_quat = align_quat_to_first_yaw(root_quat[start:end])
            chunk_values.append(segment_pos)
            root_stats.update(
                "root.position",
                _sample_local_root_position_targets(
                    segment_pos, segment_quat, args.stats_anchor_stride
                ),
            )
            total_rows += len(segment_pos)
            if (
                episode_index == len(episodes) - 1
                or chunk_index != (episode_index + 1) // CHUNK_SIZE
            ):
                _write_npy_atomic(
                    temporary_root / f"chunk-{chunk_index:03d}.npy",
                    np.concatenate(chunk_values, axis=0),
                )
                chunk_values = []
            if (episode_index + 1) % 1000 == 0 or episode_index + 1 == len(episodes):
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"[t2-root-position] episodes={episode_index + 1}/{len(episodes)} "
                    f"frames={total_rows} rate={(episode_index + 1) / elapsed:.1f}/s",
                    flush=True,
                )

        if total_rows != int(info.get("total_frames", -1)):
            raise ValueError(
                f"Sidecar has {total_rows} frames, metadata declares {info.get('total_frames')}"
            )
        os.replace(temporary_root, dataset / "root_position")
        temporary_root = None

        root_stats_finished = root_stats.finish(
            {"root.position": {"dtype": "float32", "shape": [3]}}
        )
        root_stats_result = root_stats_finished["root.position"]
        info.setdefault("features", {})["root.position"] = {
            "dtype": "float32",
            "shape": [3],
            "names": ["x", "y", "z"],
        }
        info.setdefault("array_sidecars", {})["root.position"] = {
            "path": "root_position/chunk-{episode_chunk:03d}.npy",
            "shape": [3],
        }
        modality.setdefault("action", {})["motion_root_position"] = {
            "start": 0,
            "end": 3,
            "original_key": "root.position",
        }
        stats["root.position"] = root_stats_result
        if not isinstance(stats.get("__fingerprints__"), dict):
            stats["__fingerprints__"] = {}
        stats["__fingerprints__"]["root.position"] = root_stats_finished["__fingerprints__"][
            "root.position"
        ]

        # Preserve the original dataset's cached statistics when the legacy
        # cache predates schema fingerprints. ``generate_stats`` can then
        # validate the cache without rescanning the immutable Parquet files.
        fingerprints = stats.setdefault("__fingerprints__", {})
        for feature_name, feature_meta in info.get("features", {}).items():
            values = stats.get(feature_name)
            expected_dim = int(feature_meta.get("shape", [0])[0])
            if (
                isinstance(values, dict)
                and all(field in values for field in ("mean", "std", "min", "max", "q01", "q99"))
                and all(
                    len(values[field]) == expected_dim
                    for field in ("mean", "std", "min", "max", "q01", "q99")
                )
            ):
                fingerprints[feature_name] = _stats_fingerprint(feature_name, feature_meta)

        # World-frame orientation is augmented over the full yaw circle at train time.
        for modality_name, start, end in (
            ("observation.state", 99, 105),
            ("action", 62, 68),
        ):
            for stat_name in ("min", "q01"):
                stats[modality_name][stat_name][start:end] = [-1.0] * 6
            for stat_name in ("max", "q99"):
                stats[modality_name][stat_name][start:end] = [1.0] * 6

        report = {
            "dataset": str(dataset),
            "motion_root": str(motion_root),
            "episodes": len(episodes),
            "frames": total_rows,
            "stats_anchor_stride": args.stats_anchor_stride,
            "sidecar": "root_position/chunk-{episode_chunk:03d}.npy",
        }
        _write_json_atomic(dataset / "meta" / "root_position_sidecar_report.json", report)
        _write_json_atomic(dataset / "meta" / "info.json", info)
        _write_json_atomic(dataset / "meta" / "stats.json", stats)
        # Activate the new modality key last; the original dataset remains usable
        # if any preceding metadata write fails.
        _write_json_atomic(dataset / "meta" / "modality.json", modality)
        print(f"[t2-root-position] ready: {dataset}", flush=True)
    except BaseException:
        if temporary_root is not None:
            shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--motion-root", type=Path, default=DEFAULT_MOTION_ROOT)
    parser.add_argument("--stats-anchor-stride", type=int, default=100)
    parser.add_argument(
        "--replace-incomplete",
        action="store_true",
        help="Remove an inactive root_position directory left by an interrupted run",
    )
    return parser.parse_args()


if __name__ == "__main__":
    upgrade(_parse_args())
