# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline AWR targets derived from frame-level progress annotations."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_BATCH_RANGES = {"D1": (0, 100), "D2": (101, 159), "D3": (160, 209)}
DEFAULT_PROGRESS_REWARDS = {"positive": 1.0, "no_progress": -1.0, "negative": -5.0}
DEFAULT_TERMINAL_REWARDS = {"success": 500.0, "failure": -500.0}
DEFAULT_TAKEOVER_REWARD = -250.0
INTERVENTION_CONTROL_SOURCE = "intervention.control_source"
HUMAN_CONTROL_SOURCE = 1
OFFLINE_AWR_OBJECTIVE = "offline_awr"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _frame_boundary(seconds: float, fps: float) -> int:
    return math.ceil(seconds * fps - 1e-9)


def _batch_id(episode_index: int, batch_ranges: dict[str, tuple[int, int]]) -> str:
    for batch_id, (start, end) in batch_ranges.items():
        if start <= episode_index <= end:
            return batch_id
    raise ValueError(f"Episode {episode_index} is outside all configured batch ranges")


def _index_rows(rows: list[dict[str, Any]], source: Path) -> dict[int, dict[str, Any]]:
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        episode_index = int(row["episode_index"])
        if episode_index in indexed:
            raise ValueError(f"Duplicate episode {episode_index} in {source}")
        indexed[episode_index] = row
    return indexed


def _validate_coverage(expected: set[int], actual: set[int], *, source: Path, label: str) -> None:
    if expected == actual:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    raise ValueError(
        f"{label} coverage mismatch in {source}: missing={missing[:10]}, extra={extra[:10]}"
    )


def _label_episode_frames(
    *,
    episode_index: int,
    length: int,
    fps: float,
    progress_row: dict[str, Any],
    progress_rewards: dict[str, float],
    takeover_frames: list[int] | None = None,
    takeover_reward: float = DEFAULT_TAKEOVER_REWARD,
) -> tuple[list[float], list[bool], dict[str, int]]:
    rewards = [0.0] * length
    valid = [False] * length
    label_counts = {**{label: 0 for label in progress_rewards}, "takeover": 0, "unknown": 0}
    previous_end = 0.0

    for segment in progress_row.get("segments", []):
        label = str(segment["progress"])
        if label not in progress_rewards:
            raise ValueError(f"Unknown progress label {label!r} in episode {episode_index}")
        start_seconds = float(segment["start_seconds"])
        end_seconds = float(segment["end_seconds"])
        if not math.isfinite(start_seconds) or not math.isfinite(end_seconds):
            raise ValueError(f"Non-finite progress segment in episode {episode_index}: {segment}")
        if start_seconds < previous_end - 1e-9 or end_seconds <= start_seconds:
            raise ValueError(
                f"Invalid or overlapping progress segment in episode {episode_index}: {segment}"
            )
        previous_end = end_seconds
        start_frame = max(0, _frame_boundary(start_seconds, fps))
        end_frame = min(length, _frame_boundary(end_seconds, fps))
        for frame_index in range(start_frame, end_frame):
            if valid[frame_index]:
                raise ValueError(f"Overlapping progress segments in episode {episode_index}")
            rewards[frame_index] = progress_rewards[label]
            valid[frame_index] = True
            label_counts[label] += 1

    for frame_index in takeover_frames or []:
        if not 0 <= frame_index < length:
            raise ValueError(
                f"Takeover frame {frame_index} is outside episode {episode_index} length {length}"
            )
        rewards[frame_index] += takeover_reward
        valid[frame_index] = True
        label_counts["takeover"] += 1

    label_counts["unknown"] = sum(not is_valid for is_valid in valid)
    return rewards, valid, label_counts


def _load_takeover_frames(
    dataset_path: Path,
    info: dict[str, Any],
    *,
    episode_index: int,
    expected_length: int,
) -> list[int]:
    """Find frames where control enters active human control.

    ``control_source=2`` is a switching/transition state. The first subsequent
    ``control_source=1`` frame is the takeover event. Episodes that start under
    human control have no takeover event because there is no transition to label.
    """

    if INTERVENTION_CONTROL_SOURCE not in info.get("features", {}):
        return []
    data_path_pattern = info.get("data_path")
    chunks_size = info.get("chunks_size")
    if not data_path_pattern or not chunks_size:
        raise ValueError(
            "Dataset info must define data_path and chunks_size when intervention metadata exists"
        )
    parquet_path = dataset_path / data_path_pattern.format(
        episode_chunk=episode_index // int(chunks_size), episode_index=episode_index
    )
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Episode parquet is missing: {parquet_path}")
    values = pd.read_parquet(parquet_path, columns=[INTERVENTION_CONTROL_SOURCE])[
        INTERVENTION_CONTROL_SOURCE
    ].to_numpy()
    control_source = np.asarray(
        [int(np.asarray(value).reshape(-1)[0]) for value in values], dtype=np.int64
    )
    if len(control_source) != expected_length:
        raise ValueError(
            f"Episode {episode_index} has {len(control_source)} control-source frames, "
            f"expected {expected_length}"
        )
    return [
        frame_index
        for frame_index in range(1, len(control_source))
        if control_source[frame_index] == HUMAN_CONTROL_SOURCE
        and control_source[frame_index - 1] != HUMAN_CONTROL_SOURCE
    ]


def _macro_anchor_indices(length: int, action_horizon: int, stride: int) -> list[int]:
    effective_length = length - action_horizon + 1
    if effective_length <= 0:
        return []
    anchors = list(range(0, effective_length, stride))
    final_anchor = effective_length - 1
    if not anchors or anchors[-1] != final_anchor:
        anchors.append(final_anchor)
    return anchors


def build_offline_awr_manifest(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    progress_path: str | Path | None = None,
    outcomes_path: str | Path | None = None,
    report_path: str | Path | None = None,
    action_horizon: int = 40,
    stride: int = 1,
    gamma: float = 0.99,
    progress_rewards: dict[str, float] | None = None,
    terminal_rewards: dict[str, float] | None = None,
    takeover_reward: float = DEFAULT_TAKEOVER_REWARD,
    batch_ranges: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Build per-timestep offline AWR rewards and Monte Carlo returns.

    Every valid action start is an anchor by default.  The action target still
    contains ``action_horizon`` frames, so neighbouring samples intentionally
    overlap.  The reward, however, is a one-step frame reward; this prevents
    the same 40-frame window from being counted once per anchor in the return.
    ``stride`` remains available for controlled subsampling experiments.
    """

    dataset_path = Path(dataset_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    progress_path = (
        Path(progress_path).expanduser().resolve()
        if progress_path is not None
        else dataset_path / "meta" / "episode_progress.jsonl"
    )
    outcomes_path = (
        Path(outcomes_path).expanduser().resolve()
        if outcomes_path is not None
        else dataset_path / "meta" / "episode_outcomes.jsonl"
    )
    if action_horizon <= 0 or stride <= 0:
        raise ValueError("action_horizon and stride must be positive")
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}")
    frame_gamma = gamma ** (1.0 / action_horizon)

    progress_rewards = dict(progress_rewards or DEFAULT_PROGRESS_REWARDS)
    terminal_rewards = dict(terminal_rewards or DEFAULT_TERMINAL_REWARDS)
    batch_ranges = batch_ranges or DEFAULT_BATCH_RANGES
    if set(progress_rewards) != set(DEFAULT_PROGRESS_REWARDS):
        raise ValueError(f"Progress rewards must define {sorted(DEFAULT_PROGRESS_REWARDS)}")
    if set(terminal_rewards) != set(DEFAULT_TERMINAL_REWARDS):
        raise ValueError(f"Terminal rewards must define {sorted(DEFAULT_TERMINAL_REWARDS)}")
    if not all(
        math.isfinite(value) for value in (*progress_rewards.values(), *terminal_rewards.values())
    ):
        raise ValueError("All reward values must be finite")
    if not math.isfinite(takeover_reward):
        raise ValueError("takeover_reward must be finite")

    with (dataset_path / "meta" / "info.json").open() as stream:
        info = json.load(stream)
    fps = float(info.get("fps", 0.0))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Dataset fps must be positive and finite, got {fps}")

    episodes_path = dataset_path / "meta" / "episodes.jsonl"
    episodes = _index_rows(_read_jsonl(episodes_path), episodes_path)
    progress = _index_rows(_read_jsonl(progress_path), progress_path)
    outcomes = _index_rows(_read_jsonl(outcomes_path), outcomes_path)
    episode_indices = set(episodes)
    _validate_coverage(episode_indices, set(progress), source=progress_path, label="Progress")
    _validate_coverage(episode_indices, set(outcomes), source=outcomes_path, label="Outcome")

    records: list[dict[str, Any]] = []
    anchors_by_batch = {batch_id: 0 for batch_id in batch_ranges}
    outcomes_count = {outcome: 0 for outcome in terminal_rewards}
    frame_label_counts = {**{label: 0 for label in progress_rewards}, "takeover": 0, "unknown": 0}
    takeover_event_count = 0
    skipped_short_episodes: list[int] = []
    returns: list[float] = []
    rewards: list[float] = []

    for episode_index in sorted(episodes):
        episode = episodes[episode_index]
        length = int(episode["length"])
        if length <= 0:
            raise ValueError(f"Episode {episode_index} has invalid length {length}")
        outcome = str(outcomes[episode_index]["outcome"]).lower()
        if outcome not in terminal_rewards:
            raise ValueError(f"Unknown outcome {outcome!r} in episode {episode_index}")
        embedded_outcome = episode.get("outcome")
        if embedded_outcome is not None and str(embedded_outcome).lower() != outcome:
            raise ValueError(
                f"Outcome mismatch for episode {episode_index}: "
                f"episodes.jsonl={embedded_outcome!r}, sidecar={outcome!r}"
            )
        outcomes_count[outcome] += 1

        takeover_frames = _load_takeover_frames(
            dataset_path,
            info,
            episode_index=episode_index,
            expected_length=length,
        )
        frame_rewards, frame_valid, episode_label_counts = _label_episode_frames(
            episode_index=episode_index,
            length=length,
            fps=fps,
            progress_row=progress[episode_index],
            progress_rewards=progress_rewards,
            takeover_frames=takeover_frames,
            takeover_reward=takeover_reward,
        )
        for label, count in episode_label_counts.items():
            frame_label_counts[label] += count
        takeover_event_count += len(takeover_frames)

        takeover_frames_set = set(takeover_frames)
        progress_frame_rewards = [
            (reward - (takeover_reward if frame_index in takeover_frames_set else 0.0))
            / action_horizon
            for frame_index, reward in enumerate(frame_rewards)
        ]
        takeover_frame_rewards = [
            takeover_reward if frame_index in takeover_frames_set else 0.0
            for frame_index in range(length)
        ]
        terminal_frame_rewards = [0.0] * length
        terminal_frame_rewards[-1] = terminal_rewards[outcome]
        total_frame_rewards = [
            progress + takeover + terminal
            for progress, takeover, terminal in zip(
                progress_frame_rewards,
                takeover_frame_rewards,
                terminal_frame_rewards,
                strict=True,
            )
        ]

        def discounted_returns(frame_values: list[float]) -> list[float]:
            result = [0.0] * length
            running = 0.0
            for frame_index in range(length - 1, -1, -1):
                running = frame_values[frame_index] + frame_gamma * running
                result[frame_index] = running
            return result

        progress_returns = discounted_returns(progress_frame_rewards)
        takeover_returns = discounted_returns(takeover_frame_rewards)
        terminal_returns = discounted_returns(terminal_frame_rewards)
        episode_returns = discounted_returns(total_frame_rewards)

        anchor_indices = _macro_anchor_indices(length, action_horizon, stride)
        if not anchor_indices:
            skipped_short_episodes.append(episode_index)
            continue
        batch_id = _batch_id(episode_index, batch_ranges)
        anchors_by_batch[batch_id] += len(anchor_indices)
        episode_records: list[dict[str, Any]] = []
        for anchor_position, step_index in enumerate(anchor_indices):
            done = anchor_position == len(anchor_indices) - 1
            next_step_index = anchor_indices[anchor_position + 1] if not done else -1
            progress_reward = progress_frame_rewards[step_index]
            takeover_reward_raw = takeover_frame_rewards[step_index]
            terminal_reward = terminal_frame_rewards[step_index]
            valid_fraction = float(frame_valid[step_index])
            reward = progress_reward + takeover_reward_raw + terminal_reward
            episode_records.append(
                {
                    "record_type": "anchor",
                    "episode_index": episode_index,
                    "step_index": step_index,
                    "next_step_index": next_step_index,
                    "batch_id": batch_id,
                    "outcome": outcome,
                    "awr_actor_mask": int(outcome == "success"),
                    "awr_progress_reward_raw": progress_reward,
                    "awr_takeover_reward_raw": takeover_reward_raw,
                    "awr_terminal_reward_raw": terminal_reward,
                    "awr_reward_raw": reward,
                    "awr_reward_valid_fraction": valid_fraction,
                    "awr_reward_frame_index": step_index,
                    "awr_progress_return_raw": progress_returns[step_index],
                    "awr_takeover_return_raw": takeover_returns[step_index],
                    "awr_terminal_return_raw": terminal_returns[step_index],
                    "awr_return_raw": episode_returns[step_index],
                    "awr_done": int(done),
                }
            )
        for record in episode_records:
            returns.append(float(record["awr_return_raw"]))
            rewards.append(float(record["awr_reward_raw"]))
        records.extend(episode_records)

    header = {
        "record_type": "header",
        "schema_version": 1,
        "objective": OFFLINE_AWR_OBJECTIVE,
        "dataset_path": str(dataset_path),
        "fps": fps,
        "action_horizon": action_horizon,
        "stride": stride,
        "reward_unit": "frame",
        "return_horizon": "episode",
        "anchor_sampling": "valid_action_start",
        "critic_sampling": "all_outcomes",
        "actor_sampling": "success_only",
        "gamma": gamma,
        "gamma_time_basis_frames": action_horizon,
        "frame_gamma": frame_gamma,
        "progress_rewards": progress_rewards,
        "unknown_progress_reward": 0.0,
        "terminal_rewards": terminal_rewards,
        "takeover_reward": takeover_reward,
        "takeover_control_source": HUMAN_CONTROL_SOURCE,
        "takeover_event_count": takeover_event_count,
        "recommended_reward_scale": max(abs(value) for value in terminal_rewards.values()),
        "batch_ranges": {key: list(value) for key, value in batch_ranges.items()},
        "anchor_count": len(records),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary_path.open("w") as stream:
            stream.write(json.dumps(header, sort_keys=True) + "\n")
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    report = {
        **header,
        "episode_count": len(episodes),
        "skipped_short_episodes": skipped_short_episodes,
        "anchors_by_batch": anchors_by_batch,
        "outcomes": outcomes_count,
        "frame_label_counts": frame_label_counts,
        "reward_raw_min": min(rewards) if rewards else None,
        "reward_raw_max": max(rewards) if rewards else None,
        "return_raw_min": min(returns) if returns else None,
        "return_raw_max": max(returns) if returns else None,
    }
    report_path = (
        Path(report_path).expanduser().resolve()
        if report_path is not None
        else output_path.with_suffix(".report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
