# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from gr00t.data.progress import load_progress_anchor_manifest
from scripts.build_progress_anchor_manifest import build_manifest


def _write_dataset(tmp_path, segments, length=12):
    dataset = tmp_path / "dataset"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 10}))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": length}) + "\n")
    (meta / "episode_progress.jsonl").write_text(
        json.dumps({"episode_index": 0, "segments": segments}) + "\n"
    )
    return dataset


def test_build_manifest_requires_a_complete_positive_horizon(tmp_path):
    dataset = _write_dataset(
        tmp_path,
        [
            {"start_seconds": 0.0, "end_seconds": 0.2, "progress": "positive"},
            {"start_seconds": 0.2, "end_seconds": 0.6, "progress": "negative"},
            {"start_seconds": 0.6, "end_seconds": 1.2, "progress": "positive"},
        ],
    )
    output = tmp_path / "anchors.jsonl"
    report = build_manifest(
        dataset,
        output,
        action_horizon=4,
        batch_ranges={"D1": (0, 0)},
    )

    # The final six frames form one complete positive horizon. The unknown
    # prefix and negative interval cannot contribute any anchor.
    assert report["anchor_count"] == 3
    anchors = [json.loads(line) for line in output.read_text().splitlines()[1:]]
    assert [row["step_index"] for row in anchors] == [6, 7, 8]
    assert all(row["batch_id"] == "D1" for row in anchors)

    by_episode, metadata, header = load_progress_anchor_manifest(
        output,
        dataset_path=dataset,
        expected_action_horizon=4,
    )
    assert by_episode[0].tolist() == [6, 7, 8]
    assert metadata[(0, 6)]["progress"] == "positive"
    assert header["anchor_count"] == 3


def test_build_manifest_keeps_unknown_annotation_gaps_out(tmp_path):
    dataset = _write_dataset(
        tmp_path,
        [
            {"start_seconds": 0.0, "end_seconds": 0.4, "progress": "positive"},
            {"start_seconds": 0.5, "end_seconds": 1.2, "progress": "positive"},
        ],
    )
    report = build_manifest(
        dataset,
        tmp_path / "anchors.jsonl",
        action_horizon=4,
        batch_ranges={"D1": (0, 0)},
    )

    assert report["anchor_count"] == 5
    assert report["unknown_frame_count"] == 1
