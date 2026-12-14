#!/usr/bin/env python3

"""Build a storage-efficient T2 dataset view without discontinuous episodes.

Parquet files are hard-linked into the output dataset. Only metadata, filtered
root-position sidecars, and normalization statistics consume new data blocks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
from prepare_bones_seed_t2_motion_command_dataset import _stats_fingerprint
import pyarrow.parquet as pq


ACTION_DIM = 68
STATE_DIM = 105
JOINT_DIM = 31
ROOT_ORIENTATION_START = 99
ROOT_ORIENTATION_END = 105
ACTION_ROOT_ORIENTATION_START = 62
ACTION_ROOT_ORIENTATION_END = 68
ACTION_HORIZON = 40


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def _write_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.save(stream, np.asarray(values, dtype=np.float32), allow_pickle=False)


def _fixed_list_to_numpy(table, name: str, width: int) -> np.ndarray:
    values = table[name].combine_chunks()
    return values.values.to_numpy(zero_copy_only=False).reshape(-1, width)


def _source_episode_path(source: Path, chunk_size: int, episode_index: int) -> Path:
    return (
        source
        / "data"
        / f"chunk-{episode_index // chunk_size:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _audit_chunk(task: tuple[str, int, int, float]) -> list[dict[str, Any]]:
    source_text, chunk_index, chunk_size, threshold = task
    source = Path(source_text)
    dropped = []
    chunk_dir = source / "data" / f"chunk-{chunk_index:03d}"
    for path in sorted(chunk_dir.glob("episode_*.parquet")):
        table = pq.read_table(path, columns=["action", "episode_index"])
        action = _fixed_list_to_numpy(table, "action", ACTION_DIM)
        episode_index = int(table["episode_index"][0].as_py())
        if not np.all(np.isfinite(action)):
            dropped.append(
                {
                    "source_episode_index": episode_index,
                    "reason": "nonfinite_action",
                }
            )
            continue
        joint_position_delta = np.abs(np.diff(action[:, :JOINT_DIM], axis=0))
        if joint_position_delta.size == 0:
            continue
        flat_index = int(np.argmax(joint_position_delta))
        frame_index, dimension = np.unravel_index(flat_index, joint_position_delta.shape)
        maximum = float(joint_position_delta[frame_index, dimension])
        if maximum > threshold:
            joint_velocity = np.abs(action[:, JOINT_DIM : 2 * JOINT_DIM])
            dropped.append(
                {
                    "source_episode_index": episode_index,
                    "reason": "joint_position_step",
                    "max_joint_position_step_rad": maximum,
                    "frame_index": int(frame_index + 1),
                    "joint_dimension": int(dimension),
                    "max_joint_velocity_rad_s": float(joint_velocity.max()),
                }
            )
    return dropped


def _empty_moments(dimension: int) -> dict[str, Any]:
    return {
        "count": 0,
        "sum": np.zeros(dimension, dtype=np.float64),
        "sum_sq": np.zeros(dimension, dtype=np.float64),
        "minimum": np.full(dimension, np.inf, dtype=np.float64),
        "maximum": np.full(dimension, -np.inf, dtype=np.float64),
        "samples": [],
    }


def _update_moments(
    moments: dict[str, Any], values: np.ndarray, sample_mask: np.ndarray | None = None
) -> None:
    values = np.asarray(values, dtype=np.float32)
    if len(values) == 0:
        return
    if not np.all(np.isfinite(values)):
        raise ValueError("Statistics input contains non-finite values")
    values64 = values.astype(np.float64)
    moments["count"] += len(values)
    moments["sum"] += values64.sum(axis=0)
    moments["sum_sq"] += np.square(values64).sum(axis=0)
    moments["minimum"] = np.minimum(moments["minimum"], values64.min(axis=0))
    moments["maximum"] = np.maximum(moments["maximum"], values64.max(axis=0))
    if sample_mask is None:
        moments["samples"].append(values.copy())
    elif np.any(sample_mask):
        moments["samples"].append(values[sample_mask].copy())


def _rotation_matrix_from_6d(rotation_6d: np.ndarray) -> np.ndarray:
    columns = np.asarray(rotation_6d, dtype=np.float32).reshape(-1, 3, 2)
    first = columns[:, :, 0]
    first_norm = np.linalg.norm(first, axis=1, keepdims=True)
    if np.any(first_norm <= 1.0e-6):
        raise ValueError("Root rotation first axis is degenerate")
    first = first / first_norm
    second = columns[:, :, 1].copy()
    second -= np.sum(first * second, axis=1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=1, keepdims=True)
    if np.any(second_norm <= 1.0e-6):
        raise ValueError("Root rotation axes are collinear")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1).astype(np.float32)


def _root_position_stats_samples(
    positions: np.ndarray, root_orientation_6d: np.ndarray, anchor_stride: int
) -> np.ndarray:
    num_anchors = len(positions) - ACTION_HORIZON + 1
    if num_anchors <= 0:
        return np.empty((0, 3), dtype=np.float32)
    anchors = np.arange(0, num_anchors, anchor_stride, dtype=np.int64)
    indices = anchors[:, None] + np.arange(ACTION_HORIZON, dtype=np.int64)[None]
    delta = positions[indices] - positions[anchors, None]
    current_rotation = _rotation_matrix_from_6d(root_orientation_6d[anchors])
    local = np.einsum("ati,aij->atj", delta, current_rotation)
    return local.reshape(-1, 3).astype(np.float32)


def _statistics_chunk(task: tuple[Any, ...]) -> dict[str, Any]:
    (
        source_text,
        chunk_index,
        chunk_size,
        episode_rows,
        retained_source_ids,
        global_frame_start,
        quantile_stride,
        root_anchor_stride,
    ) = task
    source = Path(source_text)
    retained = set(retained_source_ids)
    moments = {
        "action": _empty_moments(ACTION_DIM),
        "observation.state": _empty_moments(STATE_DIM),
        "timestamp": _empty_moments(1),
        "root.position": _empty_moments(3),
    }
    sidecar_path = source / "root_position" / f"chunk-{chunk_index:03d}.npy"
    sidecar = np.load(sidecar_path, mmap_mode="r")
    source_sidecar_offset = 0
    retained_frame_offset = 0
    for episode in episode_rows:
        source_episode_index = int(episode["episode_index"])
        length = int(episode["length"])
        positions = np.asarray(
            sidecar[source_sidecar_offset : source_sidecar_offset + length], dtype=np.float32
        )
        source_sidecar_offset += length
        if source_episode_index not in retained:
            continue
        path = _source_episode_path(source, chunk_size, source_episode_index)
        table = pq.read_table(path, columns=["action", "observation.state", "timestamp"])
        action = _fixed_list_to_numpy(table, "action", ACTION_DIM)
        state = _fixed_list_to_numpy(table, "observation.state", STATE_DIM)
        timestamp = table["timestamp"].combine_chunks().to_numpy(zero_copy_only=False)[:, None]
        if len(action) != length or len(state) != length or len(positions) != length:
            raise ValueError(f"Episode {source_episode_index} length mismatch")
        sample_mask = (
            global_frame_start + retained_frame_offset + np.arange(length)
        ) % quantile_stride == 0
        _update_moments(moments["action"], action, sample_mask)
        _update_moments(moments["observation.state"], state, sample_mask)
        _update_moments(moments["timestamp"], timestamp, sample_mask)
        root_samples = _root_position_stats_samples(
            positions, state[:, ROOT_ORIENTATION_START:ROOT_ORIENTATION_END], root_anchor_stride
        )
        _update_moments(moments["root.position"], root_samples)
        retained_frame_offset += length
    if source_sidecar_offset != len(sidecar):
        raise ValueError(
            f"Root sidecar chunk {chunk_index} has {len(sidecar)} rows, "
            f"metadata consumed {source_sidecar_offset}"
        )
    return moments


def _merge_moments(target: dict[str, Any], partial: dict[str, Any]) -> None:
    target["count"] += partial["count"]
    target["sum"] += partial["sum"]
    target["sum_sq"] += partial["sum_sq"]
    target["minimum"] = np.minimum(target["minimum"], partial["minimum"])
    target["maximum"] = np.maximum(target["maximum"], partial["maximum"])
    target["samples"].extend(partial["samples"])


def _finish_moments(moments: dict[str, Any]) -> dict[str, list[float]]:
    count = int(moments["count"])
    if count == 0:
        raise ValueError("Cannot finish empty statistics")
    mean = moments["sum"] / count
    variance = np.maximum(moments["sum_sq"] / count - np.square(mean), 0.0)
    samples = np.concatenate(moments["samples"], axis=0)
    return {
        "mean": mean.tolist(),
        "std": np.sqrt(variance).tolist(),
        "min": moments["minimum"].tolist(),
        "max": moments["maximum"].tolist(),
        "q01": np.quantile(samples, 0.01, axis=0).tolist(),
        "q99": np.quantile(samples, 0.99, axis=0).tolist(),
    }


def _link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, destination)


def _validate_source(source: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    info = _read_json(source / "meta" / "info.json")
    episodes = _read_jsonl(source / "meta" / "episodes.jsonl")
    if info.get("features", {}).get("action", {}).get("shape") != [ACTION_DIM]:
        raise ValueError(f"Expected action shape [{ACTION_DIM}]")
    if info.get("features", {}).get("observation.state", {}).get("shape") != [STATE_DIM]:
        raise ValueError(f"Expected observation.state shape [{STATE_DIM}]")
    if "root.position" not in info.get("array_sidecars", {}):
        raise ValueError("Source dataset has no root.position sidecar")
    if [int(row["episode_index"]) for row in episodes] != list(range(len(episodes))):
        raise ValueError("Source episode indices must be contiguous")
    if int(info.get("total_episodes", -1)) != len(episodes):
        raise ValueError("Source total_episodes does not match episodes.jsonl")
    return info, episodes


def build_filtered_dataset(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    info, episodes = _validate_source(source)
    chunk_size = int(info["chunks_size"])
    total_chunks = math.ceil(len(episodes) / chunk_size)
    workers = min(args.workers, total_chunks, os.cpu_count() or 1)

    print(
        f"[t2-filter] auditing {len(episodes)} episodes across {total_chunks} chunks "
        f"with {workers} workers",
        flush=True,
    )
    audit_tasks = [
        (str(source), chunk_index, chunk_size, args.max_joint_position_step_rad)
        for chunk_index in range(total_chunks)
    ]
    dropped_records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_index, records in enumerate(pool.map(_audit_chunk, audit_tasks), 1):
            dropped_records.extend(records)
            if chunk_index % 10 == 0 or chunk_index == total_chunks:
                print(
                    f"[t2-filter] audit {chunk_index}/{total_chunks} chunks, "
                    f"dropped={len(dropped_records)}",
                    flush=True,
                )

    dropped_ids = {int(record["source_episode_index"]) for record in dropped_records}
    retained_rows = [row for row in episodes if int(row["episode_index"]) not in dropped_ids]
    retained_ids = {int(row["episode_index"]) for row in retained_rows}
    retained_frames = sum(int(row["length"]) for row in retained_rows)

    episode_rows_by_chunk = [
        episodes[start : start + chunk_size] for start in range(0, len(episodes), chunk_size)
    ]
    retained_ids_by_chunk = [
        [int(row["episode_index"]) for row in rows if int(row["episode_index"]) in retained_ids]
        for rows in episode_rows_by_chunk
    ]
    retained_frame_starts = []
    frame_offset = 0
    for rows in episode_rows_by_chunk:
        retained_frame_starts.append(frame_offset)
        frame_offset += sum(
            int(row["length"]) for row in rows if int(row["episode_index"]) in retained_ids
        )
    if frame_offset != retained_frames:
        raise AssertionError("Retained frame prefix calculation is inconsistent")

    print(f"[t2-filter] recomputing statistics over {retained_frames} frames", flush=True)
    stats_tasks = [
        (
            str(source),
            chunk_index,
            chunk_size,
            episode_rows_by_chunk[chunk_index],
            retained_ids_by_chunk[chunk_index],
            retained_frame_starts[chunk_index],
            args.stats_quantile_stride,
            args.root_stats_anchor_stride,
        )
        for chunk_index in range(total_chunks)
    ]
    merged = {
        "action": _empty_moments(ACTION_DIM),
        "observation.state": _empty_moments(STATE_DIM),
        "timestamp": _empty_moments(1),
        "root.position": _empty_moments(3),
    }
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_index, partial in enumerate(pool.map(_statistics_chunk, stats_tasks), 1):
            for feature_name in merged:
                _merge_moments(merged[feature_name], partial[feature_name])
            if chunk_index % 10 == 0 or chunk_index == total_chunks:
                print(f"[t2-filter] stats {chunk_index}/{total_chunks} chunks", flush=True)

    stats = {feature_name: _finish_moments(values) for feature_name, values in merged.items()}
    for feature_name, start, end in (
        ("observation.state", ROOT_ORIENTATION_START, ROOT_ORIENTATION_END),
        ("action", ACTION_ROOT_ORIENTATION_START, ACTION_ROOT_ORIENTATION_END),
    ):
        for stat_name in ("min", "q01"):
            stats[feature_name][stat_name][start:end] = [-1.0] * (end - start)
        for stat_name in ("max", "q99"):
            stats[feature_name][stat_name][start:end] = [1.0] * (end - start)
    stats["__fingerprints__"] = {
        feature_name: _stats_fingerprint(feature_name, info["features"][feature_name])
        for feature_name in stats
        if feature_name != "__fingerprints__"
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (temporary / "data").mkdir()
        (temporary / "meta").mkdir()
        (temporary / "root_position").mkdir()

        for name in ("tasks.jsonl", "modality.json", "relative_stats.json"):
            source_path = source / "meta" / name
            if source_path.is_file():
                _link(source_path, temporary / "meta" / name)
        source_report = source / "meta" / "conversion_report.json"
        if source_report.is_file():
            _link(source_report, temporary / "meta" / "source_conversion_report.json")

        new_episodes = []
        new_sidecar_values = []
        current_source_chunk = -1
        source_sidecar = None
        source_sidecar_offsets: dict[int, int] = {}
        linked_bytes = 0
        for new_episode_index, source_episode in enumerate(retained_rows):
            source_episode_index = int(source_episode["episode_index"])
            source_chunk = source_episode_index // chunk_size
            if source_chunk != current_source_chunk:
                current_source_chunk = source_chunk
                source_sidecar = np.load(
                    source / "root_position" / f"chunk-{source_chunk:03d}.npy", mmap_mode="r"
                )
                source_sidecar_offsets = {}
                offset = 0
                for row in episode_rows_by_chunk[source_chunk]:
                    source_sidecar_offsets[int(row["episode_index"])] = offset
                    offset += int(row["length"])
                if offset != len(source_sidecar):
                    raise ValueError(f"Source root sidecar chunk {source_chunk} is inconsistent")

            source_path = _source_episode_path(source, chunk_size, source_episode_index)
            destination_path = (
                temporary
                / "data"
                / f"chunk-{new_episode_index // chunk_size:03d}"
                / f"episode_{new_episode_index:06d}.parquet"
            )
            _link(source_path, destination_path)
            linked_bytes += source_path.stat().st_size

            new_row = dict(source_episode)
            new_row["source_episode_index"] = source_episode_index
            new_row["episode_index"] = new_episode_index
            new_episodes.append(new_row)

            length = int(source_episode["length"])
            start = source_sidecar_offsets[source_episode_index]
            new_sidecar_values.append(np.asarray(source_sidecar[start : start + length]))
            if (new_episode_index + 1) % chunk_size == 0:
                new_chunk = new_episode_index // chunk_size
                _write_npy(
                    temporary / "root_position" / f"chunk-{new_chunk:03d}.npy",
                    np.concatenate(new_sidecar_values, axis=0),
                )
                new_sidecar_values = []
            if (new_episode_index + 1) % 10000 == 0:
                print(
                    f"[t2-filter] linked {new_episode_index + 1}/{len(retained_rows)} episodes",
                    flush=True,
                )
        if new_sidecar_values:
            new_chunk = (len(retained_rows) - 1) // chunk_size
            _write_npy(
                temporary / "root_position" / f"chunk-{new_chunk:03d}.npy",
                np.concatenate(new_sidecar_values, axis=0),
            )

        new_info = dict(info)
        new_info["total_episodes"] = len(new_episodes)
        new_info["total_frames"] = retained_frames
        new_info["total_chunks"] = math.ceil(len(new_episodes) / chunk_size)
        new_info["splits"] = {"train": f"0:{len(new_episodes)}"}
        new_info["filtered_view"] = {
            "source_dataset": str(source),
            "filter": "max_abs_joint_position_step",
            "threshold_rad_per_frame": args.max_joint_position_step_rad,
            "source_episodes": len(episodes),
            "dropped_episodes": len(dropped_ids),
            "parquet_storage": "hard_link",
        }
        report = {
            "source_dataset": str(source),
            "output_dataset": str(output),
            "source_episodes": len(episodes),
            "retained_episodes": len(new_episodes),
            "dropped_episodes": len(dropped_ids),
            "source_frames": int(info["total_frames"]),
            "retained_frames": retained_frames,
            "dropped_frames": int(info["total_frames"]) - retained_frames,
            "max_joint_position_step_rad": args.max_joint_position_step_rad,
            "stats_quantile_stride": args.stats_quantile_stride,
            "root_stats_anchor_stride": args.root_stats_anchor_stride,
            "linked_parquet_logical_bytes": linked_bytes,
            "new_root_sidecar_bytes": sum(
                path.stat().st_size for path in (temporary / "root_position").glob("*.npy")
            ),
            "dropped": sorted(dropped_records, key=lambda row: row["source_episode_index"]),
        }
        _write_json(temporary / "meta" / "info.json", new_info)
        _write_jsonl(temporary / "meta" / "episodes.jsonl", new_episodes)
        _write_json(temporary / "meta" / "stats.json", stats)
        _write_json(temporary / "meta" / "discontinuity_filter_report.json", report)
        _write_json(
            temporary / "meta" / "root_position_sidecar_report.json",
            {
                "dataset": str(output),
                "source_dataset": str(source),
                "episodes": len(new_episodes),
                "frames": retained_frames,
                "sidecar": "root_position/chunk-{episode_chunk:03d}.npy",
                "stats_anchor_stride": args.root_stats_anchor_stride,
            },
        )

        parquet_count = sum(1 for _ in (temporary / "data").glob("*/*.parquet"))
        if parquet_count != len(new_episodes):
            raise ValueError(f"Expected {len(new_episodes)} Parquet links, found {parquet_count}")
        sidecar_rows = sum(
            len(np.load(path, mmap_mode="r"))
            for path in sorted((temporary / "root_position").glob("*.npy"))
        )
        if sidecar_rows != retained_frames:
            raise ValueError(f"Expected {retained_frames} sidecar rows, found {sidecar_rows}")
        if any(
            not np.all(np.isfinite(stats[name][field])) for name in merged for field in stats[name]
        ):
            raise ValueError("Filtered statistics contain non-finite values")
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        f"[t2-filter] ready: {output} ({len(retained_rows)} episodes, "
        f"{retained_frames} frames, dropped {len(dropped_ids)} episodes)",
        flush=True,
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-joint-position-step-rad", type=float, default=1.0)
    parser.add_argument("--stats-quantile-stride", type=int, default=100)
    parser.add_argument("--root-stats-anchor-stride", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.max_joint_position_step_rad <= 0:
        parser.error("--max-joint-position-step-rad must be positive")
    if args.stats_quantile_stride < 1 or args.root_stats_anchor_stride < 1:
        parser.error("statistics strides must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main() -> None:
    build_filtered_dataset(_parse_args())


if __name__ == "__main__":
    main()
