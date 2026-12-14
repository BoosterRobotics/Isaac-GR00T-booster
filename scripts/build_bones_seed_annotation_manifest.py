#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Join Bones retargeted NPZ motions with global and temporal text annotations."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


METADATA_FILENAME = "seed_metadata_v004.parquet"
TEMPORAL_FILENAME = "seed_metadata_v002_temporal_labels.jsonl"
TEMPORAL_MAPPING = "normalized_reference_phase_with_global_fallback_for_gaps"
TEMPORAL_FALLBACK_FIELD = "content_natural_desc_1"
DEFAULT_MAX_ATOMIC_EVENT_DURATION_SECONDS = 10.0

EVENT_TYPE = pa.list_(
    pa.struct(
        [
            pa.field("start_time", pa.float64(), nullable=False),
            pa.field("end_time", pa.float64(), nullable=False),
            pa.field("description", pa.string(), nullable=False),
        ]
    )
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _motion_id(take_date: Any, filename: str) -> str:
    return f"{int(take_date):06d}/{filename}"


def _load_temporal_annotations(path: Path) -> dict[str, dict[str, Any]]:
    annotations: dict[str, dict[str, Any]] = {}
    with path.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            filename = row["filename"]
            if filename in annotations:
                raise ValueError(
                    f"Duplicate temporal annotation filename {filename!r} at line {line_number}"
                )
            events = row["events"]
            if row["num_events"] != len(events):
                raise ValueError(
                    f"Temporal annotation {filename!r} declares {row['num_events']} events "
                    f"but contains {len(events)}"
                )
            previous_start = -1.0
            previous_end = -1.0
            for event in events:
                start = float(event["start_time"])
                end = float(event["end_time"])
                description = event["description"]
                if start < 0 or end < start or start < previous_start:
                    raise ValueError(f"Invalid temporal event ordering for {filename!r}: {event}")
                if start < previous_end - 1e-9:
                    raise ValueError(f"Overlapping temporal events for {filename!r}: {events}")
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(f"Empty temporal event description for {filename!r}: {event}")
                previous_start = start
                previous_end = end
            annotations[filename] = row
    return annotations


def temporal_description_at_frame(
    events: list[dict[str, Any]],
    frame_index: int,
    num_frames: int,
    fallback_description: str | None = None,
) -> str | None:
    """Resolve a fine-grained label by normalized reference-motion phase.

    Temporal labels use source-motion seconds while retargeted NPZs are resampled.
    Mapping by phase preserves event boundaries despite small duration differences.
    Frames outside an annotated event return ``fallback_description``. The rollout
    converter should pass the motion's ``content_natural_desc_1`` so annotation
    gaps do not inherit an inaccurate neighboring event.
    """
    if not events:
        raise ValueError("Cannot resolve a temporal description from an empty event list")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if not 0 <= frame_index < num_frames:
        raise IndexError(f"frame_index {frame_index} is outside [0, {num_frames})")

    duration = max(float(event["end_time"]) for event in events)
    phase = frame_index / max(num_frames - 1, 1)
    timestamp = phase * duration
    for index, event in enumerate(events):
        start = float(event["start_time"])
        end = float(event["end_time"])
        is_final_endpoint = index == len(events) - 1 and timestamp == end
        if start <= timestamp < end or is_final_endpoint:
            return str(event["description"])

    return fallback_description


def _temporal_quality(temporal: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total_events = 0
    descriptions: set[str] = set()
    motions_with_nonzero_start = 0
    motions_with_gaps = 0
    max_gap_seconds = 0.0
    for row in temporal.values():
        events = row["events"]
        total_events += len(events)
        descriptions.update(event["description"] for event in events)
        if events and float(events[0]["start_time"]) > 1e-9:
            motions_with_nonzero_start += 1
        has_gap = False
        for left, right in zip(events, events[1:]):
            gap = float(right["start_time"]) - float(left["end_time"])
            if gap > 1e-9:
                has_gap = True
                max_gap_seconds = max(max_gap_seconds, gap)
        motions_with_gaps += has_gap
    return {
        "total_events": total_events,
        "unique_event_descriptions": len(descriptions),
        "motions_with_nonzero_event_start": motions_with_nonzero_start,
        "motions_with_event_gaps": motions_with_gaps,
        "max_event_gap_seconds": max_gap_seconds,
    }


def _write_parquet_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(table, temporary_path, compression="zstd")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_json_atomic(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def build_manifest(
    annotations_dir: Path,
    motion_dir: Path,
    output_path: Path,
    unmatched_output_path: Path,
    report_path: Path,
    *,
    max_atomic_event_duration_seconds: float = DEFAULT_MAX_ATOMIC_EVENT_DURATION_SECONDS,
    excluded_long_atomic_output_path: Path | None = None,
) -> dict[str, Any]:
    annotations_dir = annotations_dir.resolve()
    motion_dir = motion_dir.resolve()
    output_path = output_path.resolve()
    unmatched_output_path = unmatched_output_path.resolve()
    report_path = report_path.resolve()
    if max_atomic_event_duration_seconds <= 0:
        raise ValueError("max_atomic_event_duration_seconds must be positive")
    if excluded_long_atomic_output_path is None:
        excluded_long_atomic_output_path = output_path.with_name(
            f"{output_path.stem}_excluded_long_atomic.parquet"
        )
    excluded_long_atomic_output_path = excluded_long_atomic_output_path.resolve()
    metadata_path = annotations_dir / METADATA_FILENAME
    temporal_path = annotations_dir / TEMPORAL_FILENAME

    if not metadata_path.is_file() or not temporal_path.is_file():
        raise FileNotFoundError(
            f"Expected {METADATA_FILENAME} and {TEMPORAL_FILENAME} under {annotations_dir}"
        )
    if not motion_dir.is_dir():
        raise FileNotFoundError(f"Motion directory does not exist: {motion_dir}")

    metadata = pq.read_table(metadata_path)
    if TEMPORAL_FALLBACK_FIELD not in metadata.column_names:
        raise ValueError(f"Metadata is missing fallback field {TEMPORAL_FALLBACK_FIELD!r}")
    filenames = metadata["filename"].to_pylist()
    take_dates = metadata["take_date"].to_pylist()
    fallback_descriptions = metadata[TEMPORAL_FALLBACK_FIELD].to_pylist()
    if any(not isinstance(value, str) or not value.strip() for value in fallback_descriptions):
        raise ValueError(f"Metadata field {TEMPORAL_FALLBACK_FIELD!r} contains empty values")
    annotation_ids = [_motion_id(date, filename) for date, filename in zip(take_dates, filenames)]
    annotation_counts = Counter(annotation_ids)
    duplicate_annotation_ids = sorted(key for key, count in annotation_counts.items() if count > 1)
    if duplicate_annotation_ids:
        raise ValueError(f"Duplicate annotation motion IDs: {duplicate_annotation_ids[:20]}")

    temporal = _load_temporal_annotations(temporal_path)
    filename_counts = Counter(filenames)
    duplicate_filenames = sorted(key for key, count in filename_counts.items() if count > 1)
    if duplicate_filenames:
        raise ValueError(
            "Temporal annotations are filename-keyed, but metadata filenames are not unique: "
            f"{duplicate_filenames[:20]}"
        )
    missing_temporal = sorted(set(filenames) - set(temporal))
    extra_temporal = sorted(set(temporal) - set(filenames))
    if missing_temporal or extra_temporal:
        raise ValueError(
            f"Temporal/global annotation mismatch: missing={missing_temporal[:20]}, "
            f"extra={extra_temporal[:20]}"
        )

    motion_paths = sorted(motion_dir.rglob("*.npz"))
    motion_relpaths = [path.relative_to(motion_dir).as_posix() for path in motion_paths]
    motion_ids = [str(Path(relative_path).with_suffix("")) for relative_path in motion_relpaths]
    motion_counts = Counter(motion_ids)
    duplicate_motion_ids = sorted(key for key, count in motion_counts.items() if count > 1)
    if duplicate_motion_ids:
        raise ValueError(f"Duplicate motion IDs: {duplicate_motion_ids[:20]}")

    annotation_index = {motion_id: index for index, motion_id in enumerate(annotation_ids)}
    motions_without_annotations = sorted(set(motion_ids) - set(annotation_ids))
    if motions_without_annotations:
        raise ValueError(
            f"{len(motions_without_annotations)} motions have no annotation: "
            f"{motions_without_annotations[:20]}"
        )

    all_matched_indices = [annotation_index[motion_id] for motion_id in motion_ids]
    all_matched_events = [temporal[filenames[index]]["events"] for index in all_matched_indices]
    max_event_durations = [
        max(
            (float(event["end_time"]) - float(event["start_time"]) for event in events),
            default=0.0,
        )
        for events in all_matched_events
    ]
    overlong_event_counts = [
        sum(
            float(event["end_time"]) - float(event["start_time"])
            >= max_atomic_event_duration_seconds - 1e-9
            for event in events
        )
        for events in all_matched_events
    ]
    long_atomic_positions = [
        position for position, count in enumerate(overlong_event_counts) if count > 0
    ]
    matched = metadata.take(pa.array(all_matched_indices, type=pa.int64()))
    matched_events = all_matched_events
    matched_event_counts = [len(events) for events in matched_events]
    matched = matched.append_column("motion_id", pa.array(motion_ids, type=pa.string()))
    matched = matched.append_column("motion_relpath", pa.array(motion_relpaths, type=pa.string()))
    matched = matched.append_column("num_events", pa.array(matched_event_counts, type=pa.int32()))
    matched = matched.append_column("temporal_events", pa.array(matched_events, type=EVENT_TYPE))

    schema_metadata = dict(matched.schema.metadata or {})
    schema_metadata.update(
        {
            b"bones_seed.motion_root": str(motion_dir).encode(),
            b"bones_seed.metadata_source": str(metadata_path).encode(),
            b"bones_seed.temporal_source": str(temporal_path).encode(),
            b"bones_seed.temporal_mapping": TEMPORAL_MAPPING.encode(),
            b"bones_seed.temporal_fallback_field": TEMPORAL_FALLBACK_FIELD.encode(),
            b"bones_seed.max_atomic_event_duration_seconds": str(
                max_atomic_event_duration_seconds
            ).encode(),
        }
    )
    matched = matched.replace_schema_metadata(schema_metadata)
    _write_parquet_atomic(matched, output_path)

    unmatched_ids = sorted(set(annotation_ids) - set(motion_ids))
    unmatched_indices = [annotation_index[motion_id] for motion_id in unmatched_ids]
    unmatched = metadata.take(pa.array(unmatched_indices, type=pa.int64()))
    unmatched = unmatched.append_column("motion_id", pa.array(unmatched_ids, type=pa.string()))
    _write_parquet_atomic(unmatched, unmatched_output_path)

    excluded_indices = [all_matched_indices[position] for position in long_atomic_positions]
    excluded = metadata.take(pa.array(excluded_indices, type=pa.int64()))
    excluded = excluded.append_column(
        "motion_id",
        pa.array([motion_ids[position] for position in long_atomic_positions], type=pa.string()),
    )
    excluded = excluded.append_column(
        "motion_relpath",
        pa.array(
            [motion_relpaths[position] for position in long_atomic_positions], type=pa.string()
        ),
    )
    excluded = excluded.append_column(
        "max_atomic_event_duration_seconds",
        pa.array(
            [max_event_durations[position] for position in long_atomic_positions],
            type=pa.float64(),
        ),
    )
    excluded = excluded.append_column(
        "num_overlong_atomic_events",
        pa.array(
            [overlong_event_counts[position] for position in long_atomic_positions], type=pa.int32()
        ),
    )
    _write_parquet_atomic(excluded, excluded_long_atomic_output_path)

    event_count_distribution = Counter(matched_event_counts)
    retained_event_descriptions = {
        str(event["description"])
        for events in matched_events
        for event in events
        if float(event["end_time"]) - float(event["start_time"])
        < max_atomic_event_duration_seconds - 1e-9
    }
    retained_event_durations = [
        float(event["end_time"]) - float(event["start_time"])
        for events in matched_events
        for event in events
        if float(event["end_time"]) - float(event["start_time"])
        < max_atomic_event_duration_seconds - 1e-9
    ]
    excluded_sample = [
        {
            "motion_id": motion_ids[position],
            "max_atomic_event_duration_seconds": max_event_durations[position],
            "num_overlong_atomic_events": overlong_event_counts[position],
        }
        for position in long_atomic_positions[:50]
    ]
    report = {
        "annotations_dir": str(annotations_dir),
        "motion_dir": str(motion_dir),
        "output_path": str(output_path),
        "unmatched_output_path": str(unmatched_output_path),
        "long_atomic_audit_output_path": str(excluded_long_atomic_output_path),
        "metadata_sha256": _sha256(metadata_path),
        "temporal_sha256": _sha256(temporal_path),
        "annotation_rows": metadata.num_rows,
        "motion_files": len(motion_ids),
        "annotated_motions": len(motion_ids),
        "annotation_coverage": 1.0,
        "matched_motions": len(motion_ids),
        "motion_coverage": 1.0,
        "max_atomic_event_duration_seconds": max_atomic_event_duration_seconds,
        "motions_with_long_atomic_events": len(long_atomic_positions),
        "excluded_long_atomic_events": sum(overlong_event_counts),
        "long_atomic_motion_sample": excluded_sample,
        "retained_temporal_events": len(retained_event_durations),
        "retained_unique_event_descriptions": len(retained_event_descriptions),
        "retained_max_atomic_event_duration_seconds": max(retained_event_durations, default=0.0),
        "annotations_without_motion": len(unmatched_ids),
        "annotations_without_motion_sample": unmatched_ids[:50],
        "mirrored_motions": sum(motion_id.endswith("_M") for motion_id in motion_ids),
        "non_mirrored_motions": sum(not motion_id.endswith("_M") for motion_id in motion_ids),
        "event_count_distribution": {
            str(count): frequency for count, frequency in sorted(event_count_distribution.items())
        },
        "temporal_mapping": TEMPORAL_MAPPING,
        "temporal_fallback_field": TEMPORAL_FALLBACK_FIELD,
        "temporal_quality": _temporal_quality(temporal),
    }
    _write_json_atomic(report, report_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unmatched-output", type=Path, default=None)
    parser.add_argument("--excluded-long-atomic-output", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--max-atomic-event-duration-seconds",
        type=float,
        default=DEFAULT_MAX_ATOMIC_EVENT_DURATION_SECONDS,
        help="Exclude a motion when any atomic temporal event lasts at least this duration.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output = args.output.resolve()
    unmatched_output = args.unmatched_output
    if unmatched_output is None:
        unmatched_output = output.with_name(f"{output.stem}_unmatched_annotations.parquet")
    report = args.report
    if report is None:
        report = output.with_name(f"{output.stem}_report.json")

    result = build_manifest(
        args.annotations_dir,
        args.motion_dir,
        output,
        unmatched_output,
        report,
        max_atomic_event_duration_seconds=args.max_atomic_event_duration_seconds,
        excluded_long_atomic_output_path=args.excluded_long_atomic_output,
    )
    print(f"Manifest: {result['output_path']}")
    print(f"Matched motions: {result['matched_motions']} / {result['motion_files']}")
    print(f"Motions with excluded long atoms: {result['motions_with_long_atomic_events']}")
    print(f"Annotations without retargeted motion: {result['annotations_without_motion']}")
    print(f"Report: {report.resolve()}")


if __name__ == "__main__":
    main()
