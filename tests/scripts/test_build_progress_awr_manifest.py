# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
from pathlib import Path

from gr00t.data.offline_rl import _label_episode_frames, build_offline_awr_manifest
from gr00t.data.progress import load_offline_rl_manifest
import pytest


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _build_dataset(root: Path) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 10}))
    _write_jsonl(
        meta / "episodes.jsonl",
        [
            {"episode_index": 0, "length": 10, "outcome": "success"},
            {"episode_index": 1, "length": 4, "outcome": "failure"},
        ],
    )
    _write_jsonl(
        meta / "episode_outcomes.jsonl",
        [
            {"episode_index": 0, "outcome": "success"},
            {"episode_index": 1, "outcome": "failure"},
        ],
    )
    _write_jsonl(
        meta / "episode_progress.jsonl",
        [
            {
                "episode_index": 0,
                "segments": [
                    {"start_seconds": 0.0, "end_seconds": 0.2, "progress": "positive"},
                    {"start_seconds": 0.2, "end_seconds": 0.4, "progress": "no_progress"},
                    {"start_seconds": 0.6, "end_seconds": 1.0, "progress": "negative"},
                ],
            },
            {"episode_index": 1, "segments": []},
        ],
    )


def test_builds_per_timestep_rewards_returns_and_terminal_once(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _build_dataset(dataset)
    output = tmp_path / "awr.jsonl"

    report = build_offline_awr_manifest(
        dataset,
        output,
        action_horizon=4,
        stride=1,
        gamma=0.5,
        batch_ranges={"D": (0, 1)},
    )

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    header, anchors = rows[0], rows[1:]
    assert header["objective"] == "offline_awr"
    assert header["return_horizon"] == "episode"
    assert header["critic_sampling"] == "all_outcomes"
    assert header["actor_sampling"] == "success_only"
    assert math.isclose(header["frame_gamma"], 0.5**0.25)
    assert [row["step_index"] for row in anchors if row["episode_index"] == 0] == list(range(7))

    success = [row for row in anchors if row["episode_index"] == 0]
    assert [row["awr_actor_mask"] for row in success] == [1] * 7
    assert [row["awr_progress_reward_raw"] for row in success] == [
        0.25,
        0.25,
        -0.25,
        -0.25,
        0.0,
        0.0,
        -1.25,
    ]
    assert [row["awr_takeover_reward_raw"] for row in success] == [0.0] * 7
    assert [row["awr_reward_valid_fraction"] for row in success] == [1.0] * 4 + [0.0] * 2 + [1.0]
    assert [row["awr_terminal_reward_raw"] for row in success] == [0.0] * 7
    assert [row["awr_reward_raw"] for row in success] == [
        0.25,
        0.25,
        -0.25,
        -0.25,
        0.0,
        0.0,
        -1.25,
    ]
    frame_rewards = [
        0.25,
        0.25,
        -0.25,
        -0.25,
        0.0,
        0.0,
        -1.25,
        -1.25,
        -1.25,
        498.75,
    ]
    frame_gamma = 0.5**0.25
    expected_returns = []
    running = 0.0
    for reward in reversed(frame_rewards):
        running = reward + frame_gamma * running
        expected_returns.append(running)
    assert [row["awr_return_raw"] for row in success] == list(reversed(expected_returns))[:7]
    assert [row["awr_terminal_return_raw"] for row in success] == pytest.approx(
        [500.0 * frame_gamma ** (9 - step_index) for step_index in range(7)]
    )
    assert [row["awr_done"] for row in success] == [0] * 6 + [1]
    assert [row["next_step_index"] for row in success] == list(range(1, 7)) + [-1]

    failure = [row for row in anchors if row["episode_index"] == 1]
    assert len(failure) == 1
    assert failure[0]["awr_actor_mask"] == 0
    assert failure[-1]["awr_reward_raw"] == 0.0
    assert failure[0]["awr_takeover_reward_raw"] == 0.0
    assert failure[-1]["awr_return_raw"] == pytest.approx(-500.0 * frame_gamma**3)
    assert failure[-1]["awr_terminal_return_raw"] == pytest.approx(-500.0 * frame_gamma**3)
    assert all(row["awr_reward_valid_fraction"] == 0.0 for row in failure)
    assert report["outcomes"] == {"success": 1, "failure": 1}
    assert report["frame_label_counts"]["unknown"] == 6

    anchor_indices, metadata, loaded_header = load_offline_rl_manifest(
        output,
        dataset_path=dataset,
        expected_action_horizon=4,
    )
    assert anchor_indices[0].tolist() == list(range(7))
    assert metadata[(0, 0)]["awr_return_raw"] == success[0]["awr_return_raw"]
    assert loaded_header["return_horizon"] == "episode"


def test_allows_overlapping_action_chunks(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _build_dataset(dataset)

    report = build_offline_awr_manifest(
        dataset,
        tmp_path / "awr.jsonl",
        action_horizon=4,
        stride=2,
        batch_ranges={"D": (0, 1)},
    )
    assert report["stride"] == 2


def test_terminal_return_propagates_beyond_action_horizon(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    meta = dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": 10}))
    _write_jsonl(meta / "episodes.jsonl", [{"episode_index": 0, "length": 100}])
    _write_jsonl(meta / "episode_outcomes.jsonl", [{"episode_index": 0, "outcome": "success"}])
    _write_jsonl(meta / "episode_progress.jsonl", [{"episode_index": 0, "segments": []}])

    output = tmp_path / "awr.jsonl"
    build_offline_awr_manifest(
        dataset,
        output,
        action_horizon=4,
        gamma=0.5,
        batch_ranges={"D": (0, 0)},
    )

    first_anchor = json.loads(output.read_text().splitlines()[1])
    frame_gamma = 0.5**0.25
    assert first_anchor["step_index"] == 0
    assert first_anchor["awr_terminal_return_raw"] == pytest.approx(500.0 * frame_gamma**99)
    assert first_anchor["awr_terminal_return_raw"] > 0.0


def test_rejects_outcome_disagreement(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _build_dataset(dataset)
    outcomes = dataset / "meta" / "episode_outcomes.jsonl"
    rows = [json.loads(line) for line in outcomes.read_text().splitlines()]
    rows[0]["outcome"] = "failure"
    _write_jsonl(outcomes, rows)

    with pytest.raises(ValueError, match="Outcome mismatch"):
        build_offline_awr_manifest(
            dataset,
            tmp_path / "awr.jsonl",
            action_horizon=4,
            stride=4,
            batch_ranges={"D": (0, 1)},
        )


def test_takeover_reward_is_added_to_frame_target() -> None:
    rewards, valid, counts = _label_episode_frames(
        episode_index=0,
        length=5,
        fps=10,
        progress_row={
            "segments": [{"start_seconds": 0.0, "end_seconds": 0.5, "progress": "positive"}]
        },
        progress_rewards={"positive": 1.0, "no_progress": -1.0, "negative": -5.0},
        takeover_frames=[2],
        takeover_reward=-250.0,
    )

    assert rewards == [1.0, 1.0, -249.0, 1.0, 1.0]
    assert valid == [True, True, True, True, True]
    assert counts["takeover"] == 1
