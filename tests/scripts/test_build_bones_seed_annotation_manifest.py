# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts.build_bones_seed_annotation_manifest import (
    build_manifest,
    temporal_description_at_frame,
)


def _write_fixture(tmp_path):
    annotations_dir = tmp_path / "annotations"
    motion_dir = tmp_path / "motions"
    annotations_dir.mkdir()
    (motion_dir / "240101").mkdir(parents=True)
    metadata = pa.table(
        {
            "filename": ["walk__A001", "unused__A001"],
            "take_date": [240101, 240101],
            "content_natural_desc_1": ["walk naturally", "unused motion"],
            "is_mirror": [False, False],
        }
    )
    pq.write_table(metadata, annotations_dir / "seed_metadata_v004.parquet")
    temporal_rows = [
        {
            "filename": "walk__A001",
            "num_events": 2,
            "events": [
                {"start_time": 0.0, "end_time": 1.0, "description": "start walking"},
                {"start_time": 1.0, "end_time": 2.0, "description": "stop walking"},
            ],
        },
        {
            "filename": "unused__A001",
            "num_events": 1,
            "events": [{"start_time": 0.0, "end_time": 1.0, "description": "stand"}],
        },
    ]
    with (annotations_dir / "seed_metadata_v002_temporal_labels.jsonl").open("w") as stream:
        for row in temporal_rows:
            stream.write(json.dumps(row) + "\n")
    (motion_dir / "240101" / "walk__A001.npz").touch()
    return annotations_dir, motion_dir


def test_build_manifest_preserves_global_and_temporal_annotations(tmp_path):
    annotations_dir, motion_dir = _write_fixture(tmp_path)
    output = tmp_path / "manifest.parquet"
    unmatched = tmp_path / "unmatched.parquet"
    report_path = tmp_path / "report.json"

    report = build_manifest(annotations_dir, motion_dir, output, unmatched, report_path)

    manifest = pq.read_table(output).to_pylist()
    assert len(manifest) == 1
    assert manifest[0]["motion_id"] == "240101/walk__A001"
    assert manifest[0]["motion_relpath"] == "240101/walk__A001.npz"
    assert manifest[0]["content_natural_desc_1"] == "walk naturally"
    assert manifest[0]["num_events"] == 2
    assert manifest[0]["temporal_events"][1]["description"] == "stop walking"
    assert pq.read_table(unmatched)["motion_id"].to_pylist() == ["240101/unused__A001"]
    assert report["matched_motions"] == 1
    assert report["annotations_without_motion"] == 1
    assert json.loads(report_path.read_text())["motion_coverage"] == 1.0


def test_manifest_fails_when_a_motion_has_no_annotation(tmp_path):
    annotations_dir, motion_dir = _write_fixture(tmp_path)
    (motion_dir / "240101" / "missing__A001.npz").touch()

    with pytest.raises(ValueError, match="motions have no annotation"):
        build_manifest(
            annotations_dir,
            motion_dir,
            tmp_path / "manifest.parquet",
            tmp_path / "unmatched.parquet",
            tmp_path / "report.json",
        )


def test_manifest_audits_motion_with_atomic_event_at_least_ten_seconds(tmp_path):
    annotations_dir, motion_dir = _write_fixture(tmp_path)
    temporal_path = annotations_dir / "seed_metadata_v002_temporal_labels.jsonl"
    rows = [json.loads(line) for line in temporal_path.read_text().splitlines()]
    rows[0]["events"] = [{"start_time": 0.0, "end_time": 10.0, "description": "long walk"}]
    rows[0]["num_events"] = 1
    temporal_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    output = tmp_path / "manifest.parquet"
    report = build_manifest(
        annotations_dir,
        motion_dir,
        output,
        tmp_path / "unmatched.parquet",
        tmp_path / "report.json",
    )

    assert pq.read_table(output).num_rows == 1
    excluded = pq.read_table(tmp_path / "manifest_excluded_long_atomic.parquet").to_pylist()
    assert excluded == [
        {
            "filename": "walk__A001",
            "take_date": 240101,
            "content_natural_desc_1": "walk naturally",
            "is_mirror": False,
            "motion_id": "240101/walk__A001",
            "motion_relpath": "240101/walk__A001.npz",
            "max_atomic_event_duration_seconds": 10.0,
            "num_overlong_atomic_events": 1,
        }
    ]
    assert report["matched_motions"] == 1
    assert report["motions_with_long_atomic_events"] == 1
    assert report["excluded_long_atomic_events"] == 1
    assert report["retained_temporal_events"] == 0


def test_manifest_keeps_atomic_event_below_threshold(tmp_path):
    annotations_dir, motion_dir = _write_fixture(tmp_path)
    temporal_path = annotations_dir / "seed_metadata_v002_temporal_labels.jsonl"
    rows = [json.loads(line) for line in temporal_path.read_text().splitlines()]
    rows[0]["events"] = [{"start_time": 0.0, "end_time": 9.99, "description": "short walk"}]
    rows[0]["num_events"] = 1
    temporal_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    output = tmp_path / "manifest.parquet"
    report = build_manifest(
        annotations_dir,
        motion_dir,
        output,
        tmp_path / "unmatched.parquet",
        tmp_path / "report.json",
    )

    assert pq.read_table(output).num_rows == 1
    assert report["motions_with_long_atomic_events"] == 0
    assert report["retained_temporal_events"] == 1


def test_temporal_description_uses_normalized_phase_and_covers_tail():
    events = [
        {"start_time": 0.0, "end_time": 1.0, "description": "first"},
        {"start_time": 1.0, "end_time": 2.0, "description": "second"},
    ]

    assert temporal_description_at_frame(events, 0, 5) == "first"
    assert temporal_description_at_frame(events, 2, 5) == "second"
    assert temporal_description_at_frame(events, 4, 5) == "second"


def test_temporal_description_uses_global_fallback_in_annotation_gap():
    events = [
        {"start_time": 1.0, "end_time": 2.0, "description": "fine event"},
        {"start_time": 3.0, "end_time": 4.0, "description": "later event"},
    ]

    assert temporal_description_at_frame(events, 0, 5) is None
    assert (
        temporal_description_at_frame(events, 0, 5, fallback_description="whole motion")
        == "whole motion"
    )
    assert (
        temporal_description_at_frame(events, 2, 5, fallback_description="whole motion")
        == "whole motion"
    )
