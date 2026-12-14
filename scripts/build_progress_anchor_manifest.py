#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strict positive-progress anchor manifest for a LeRobot dataset.

An anchor is retained only when every frame in its action horizon is explicitly
labelled ``positive``. Frames in annotation gaps remain unknown and therefore
cannot enter the manifest. The source parquet/video files are never modified.

Example:
    python scripts/build_progress_anchor_manifest.py \
      --dataset-path /path/to/progress-merged-v2 \
      --output-path /tmp/g1_positive_anchors.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


DEFAULT_BATCH_RANGES = {"D1": (0, 100), "D2": (101, 159), "D3": (160, 209)}
VALID_PROGRESS = {"positive", "negative", "no_progress"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _frame_boundary(seconds: float, fps: float) -> int:
    # Segment endpoints are frame-time boundaries. The epsilon makes exact
    # values such as 7.12 * 50 stable across binary floating-point rounding.
    return math.ceil(seconds * fps - 1e-9)


def _batch_id(episode_index: int, batch_ranges: dict[str, tuple[int, int]]) -> str:
    for batch_id, (start, end) in batch_ranges.items():
        if start <= episode_index <= end:
            return batch_id
    raise ValueError(f"Episode {episode_index} is outside all configured batch ranges")


def _parse_batch_range(value: str) -> tuple[str, tuple[int, int]]:
    try:
        batch_id, bounds = value.split("=", 1)
        start, end = bounds.split(":", 1)
        parsed = (int(start), int(end))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("expected NAME=START:END") from exc
    if not batch_id or parsed[0] < 0 or parsed[1] < parsed[0]:
        raise argparse.ArgumentTypeError("batch range must satisfy 0 <= START <= END")
    return batch_id, parsed


def build_manifest(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    progress_path: str | Path | None = None,
    action_horizon: int = 40,
    batch_ranges: dict[str, tuple[int, int]] | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and write a positive-progress anchor manifest."""

    dataset_path = Path(dataset_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    progress_path = (
        Path(progress_path).expanduser().resolve()
        if progress_path is not None
        else dataset_path / "meta" / "episode_progress.jsonl"
    )
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    batch_ranges = batch_ranges or DEFAULT_BATCH_RANGES

    with (dataset_path / "meta" / "info.json").open() as stream:
        info = json.load(stream)
    fps = float(info.get("fps", 30))
    if fps <= 0:
        raise ValueError(f"Dataset fps must be positive, got {fps}")

    episodes = _read_jsonl(dataset_path / "meta" / "episodes.jsonl")
    progress_rows = _read_jsonl(progress_path)
    episode_by_index = {int(row["episode_index"]): row for row in episodes}
    progress_by_index = {int(row["episode_index"]): row for row in progress_rows}
    if set(episode_by_index) != set(progress_by_index):
        missing = sorted(set(episode_by_index) - set(progress_by_index))
        extra = sorted(set(progress_by_index) - set(episode_by_index))
        raise ValueError(f"Progress coverage mismatch: missing={missing[:10]}, extra={extra[:10]}")

    anchors: list[dict[str, Any]] = []
    positive_frames = 0
    unknown_frames = 0
    label_counts = {"positive": 0, "negative": 0, "no_progress": 0, "unknown": 0}
    for episode_index in sorted(episode_by_index):
        length = int(episode_by_index[episode_index]["length"])
        labels: list[str | None] = [None] * length
        segment_indices: list[int | None] = [None] * length
        previous_end = 0.0
        for segment in progress_by_index[episode_index].get("segments", []):
            progress = str(segment["progress"])
            start_seconds = float(segment["start_seconds"])
            end_seconds = float(segment["end_seconds"])
            if progress not in VALID_PROGRESS:
                raise ValueError(f"Unknown progress label {progress!r} in episode {episode_index}")
            if start_seconds < previous_end - 1e-9 or end_seconds <= start_seconds:
                raise ValueError(
                    f"Invalid or overlapping segment in episode {episode_index}: {segment}"
                )
            previous_end = end_seconds
            start_frame = max(0, _frame_boundary(start_seconds, fps))
            end_frame = min(length, _frame_boundary(end_seconds, fps))
            for frame_index in range(start_frame, end_frame):
                if labels[frame_index] is not None:
                    raise ValueError(f"Overlapping progress segments in episode {episode_index}")
                labels[frame_index] = progress
                segment_indices[frame_index] = int(segment.get("segment_index", -1))

        positive_frames += sum(label == "positive" for label in labels)
        unknown_frames += sum(label is None for label in labels)
        for label in labels:
            label_counts[label or "unknown"] += 1

        batch_id = _batch_id(episode_index, batch_ranges)
        effective_length = max(0, length - action_horizon + 1)
        for step_index in range(effective_length):
            window = labels[step_index : step_index + action_horizon]
            if len(window) != action_horizon or not all(label == "positive" for label in window):
                continue
            segments = sorted(
                {
                    index
                    for index in segment_indices[step_index : step_index + action_horizon]
                    if index is not None
                }
            )
            anchors.append(
                {
                    "record_type": "anchor",
                    "episode_index": episode_index,
                    "step_index": step_index,
                    "batch_id": batch_id,
                    "progress": "positive",
                    "positive_segment_indices": segments,
                }
            )

    header = {
        "record_type": "header",
        "schema_version": 1,
        "dataset_path": str(dataset_path),
        "fps": fps,
        "action_horizon": action_horizon,
        "batch_ranges": {key: list(value) for key, value in batch_ranges.items()},
        "anchor_count": len(anchors),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary_path.open("w") as stream:
            stream.write(json.dumps(header, sort_keys=True) + "\n")
            for anchor in anchors:
                stream.write(json.dumps(anchor, sort_keys=True) + "\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    report = {
        **header,
        "episode_count": len(episode_by_index),
        "positive_frame_count": positive_frames,
        "unknown_frame_count": unknown_frames,
        "frame_label_counts": label_counts,
        "anchors_by_batch": {
            batch_id: sum(anchor["batch_id"] == batch_id for anchor in anchors)
            for batch_id in batch_ranges
        },
    }
    if report_path is None:
        report_path = output_path.with_suffix(".report.json")
    report_path = Path(report_path).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--progress-path")
    parser.add_argument("--action-horizon", type=int, default=40)
    parser.add_argument("--report-path")
    parser.add_argument(
        "--batch-range",
        action="append",
        type=_parse_batch_range,
        metavar="NAME=START:END",
        help="Override a batch range; may be repeated (default: D1=0:100 D2=101:159 D3=160:209)",
    )
    args = parser.parse_args()
    batch_ranges = dict(args.batch_range) if args.batch_range else DEFAULT_BATCH_RANGES
    report = build_manifest(
        args.dataset_path,
        args.output_path,
        progress_path=args.progress_path,
        action_horizon=args.action_horizon,
        batch_ranges=batch_ranges,
        report_path=args.report_path,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
