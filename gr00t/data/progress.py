# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progress-anchor manifest loading shared by data preparation and training."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


PROGRESS_MANIFEST_SCHEMA_VERSION = 1
OFFLINE_AWR_OBJECTIVE = "offline_awr"


def load_progress_anchor_manifest(
    manifest_path: str | Path,
    *,
    dataset_path: str | Path,
    expected_action_horizon: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    """Load and validate a positive-progress anchor manifest.

    The manifest is JSONL. Its first record is a ``header`` containing the
    dataset identity and action horizon; subsequent records are ``anchor``
    records with episode and step indices.  Returning numpy arrays keeps the
    hot path in ``ShardedSingleStepDataset`` allocation-free.
    """

    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Progress anchor manifest does not exist: {path}")

    try:
        with path.open() as stream:
            header = json.loads(next(stream))
            records = [json.loads(line) for line in stream if line.strip()]
    except (StopIteration, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid progress anchor manifest: {path}") from exc

    if header.get("record_type") != "header":
        raise ValueError(f"First record in {path} must have record_type='header'")
    if header.get("schema_version") != PROGRESS_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported progress manifest schema in {path}: {header.get('schema_version')!r}"
        )

    manifest_dataset = header.get("dataset_path")
    if manifest_dataset is not None:
        expected_dataset = Path(dataset_path).expanduser().resolve()
        if Path(manifest_dataset).expanduser().resolve() != expected_dataset:
            raise ValueError(
                f"Progress manifest {path} was built for {manifest_dataset!r}, "
                f"but training dataset is {str(expected_dataset)!r}"
            )

    manifest_horizon = header.get("action_horizon")
    if expected_action_horizon is not None and manifest_horizon != expected_action_horizon:
        raise ValueError(
            f"Progress manifest action_horizon={manifest_horizon!r} does not match "
            f"the model action horizon {expected_action_horizon}"
        )

    anchors_by_episode: dict[int, list[int]] = defaultdict(list)
    metadata_by_anchor: dict[tuple[int, int], dict[str, Any]] = {}
    for line_number, record in enumerate(records, start=2):
        if record.get("record_type") != "anchor":
            raise ValueError(f"Unexpected record_type at {path}:{line_number}")
        try:
            episode_index = int(record["episode_index"])
            step_index = int(record["step_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid anchor indices at {path}:{line_number}") from exc
        if episode_index < 0 or step_index < 0:
            raise ValueError(f"Anchor indices must be non-negative at {path}:{line_number}")
        key = (episode_index, step_index)
        if key in metadata_by_anchor:
            raise ValueError(f"Duplicate anchor {key} at {path}:{line_number}")
        anchors_by_episode[episode_index].append(step_index)
        metadata_by_anchor[key] = {
            key: value
            for key, value in record.items()
            if key not in {"record_type", "episode_index", "step_index"}
        }

    normalized = {
        episode_index: np.asarray(sorted(step_indices), dtype=np.int64)
        for episode_index, step_indices in anchors_by_episode.items()
    }
    expected_count = header.get("anchor_count")
    if expected_count is not None and expected_count != len(metadata_by_anchor):
        raise ValueError(
            f"Progress manifest header says anchor_count={expected_count}, "
            f"but contains {len(metadata_by_anchor)} anchors"
        )
    return normalized, metadata_by_anchor, header


def load_offline_rl_manifest(
    manifest_path: str | Path,
    *,
    dataset_path: str | Path,
    expected_action_horizon: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[tuple[int, int], dict[str, Any]], dict[str, Any]]:
    """Load an offline AWR manifest and validate its training targets."""

    anchors, metadata, header = load_progress_anchor_manifest(
        manifest_path,
        dataset_path=dataset_path,
        expected_action_horizon=expected_action_horizon,
    )
    path = Path(manifest_path).expanduser().resolve()
    if header.get("objective") != OFFLINE_AWR_OBJECTIVE:
        raise ValueError(
            f"Offline RL manifest {path} must declare objective={OFFLINE_AWR_OBJECTIVE!r}"
        )
    stride = header.get("stride")
    if not isinstance(stride, int) or stride <= 0:
        raise ValueError(f"Offline RL manifest {path} must have a positive integer stride")
    if header.get("reward_unit") != "frame" or header.get("return_horizon") != "episode":
        raise ValueError(
            f"Offline RL manifest {path} must use per-frame rewards and full-episode returns; "
            f"reward_unit={header.get('reward_unit')!r}, "
            f"return_horizon={header.get('return_horizon')!r}. Rebuild the manifest."
        )
    if (
        header.get("critic_sampling") != "all_outcomes"
        or header.get("actor_sampling") != "success_only"
    ):
        raise ValueError(
            f"Offline RL manifest {path} must train the critic on all outcomes and the actor "
            "on successes only; rebuild the manifest with the current builder"
        )

    terminal_count: dict[int, int] = defaultdict(int)
    required_float_fields = {
        "awr_progress_reward_raw",
        "awr_progress_return_raw",
        "awr_takeover_return_raw",
        "awr_terminal_reward_raw",
        "awr_terminal_return_raw",
        "awr_reward_raw",
        "awr_reward_valid_fraction",
        "awr_return_raw",
    }
    for (episode_index, step_index), values in metadata.items():
        missing = sorted(required_float_fields - values.keys())
        required_int_fields = {"awr_done", "awr_actor_mask"}
        missing_int = sorted(required_int_fields - values.keys())
        if missing or missing_int:
            raise ValueError(
                f"Offline RL anchor {(episode_index, step_index)} in {path} is missing "
                f"fields {missing + missing_int}"
            )
        for field in required_float_fields:
            try:
                value = float(values[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Offline RL anchor {(episode_index, step_index)} has invalid {field}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(
                    f"Offline RL anchor {(episode_index, step_index)} has non-finite {field}"
                )
        if "awr_takeover_reward_raw" in values:
            try:
                takeover_reward = float(values["awr_takeover_reward_raw"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Offline RL anchor {(episode_index, step_index)} has invalid "
                    "awr_takeover_reward_raw"
                ) from exc
            if not math.isfinite(takeover_reward):
                raise ValueError(
                    f"Offline RL anchor {(episode_index, step_index)} has non-finite "
                    "awr_takeover_reward_raw"
                )
        valid_fraction = float(values["awr_reward_valid_fraction"])
        if not 0.0 <= valid_fraction <= 1.0:
            raise ValueError(
                f"Offline RL anchor {(episode_index, step_index)} has invalid "
                f"awr_reward_valid_fraction={valid_fraction}"
            )
        done = values["awr_done"]
        if done not in (0, 1, False, True):
            raise ValueError(
                f"Offline RL anchor {(episode_index, step_index)} has invalid awr_done={done!r}"
            )
        actor_mask = values["awr_actor_mask"]
        if actor_mask not in (0, 1, False, True):
            raise ValueError(
                f"Offline RL anchor {(episode_index, step_index)} has invalid "
                f"awr_actor_mask={actor_mask!r}"
            )
        outcome = str(values.get("outcome", "")).lower()
        expected_actor_mask = int(outcome == "success")
        if outcome not in {"success", "failure"} or int(actor_mask) != expected_actor_mask:
            raise ValueError(
                f"Offline RL anchor {(episode_index, step_index)} has inconsistent "
                f"outcome={outcome!r}, awr_actor_mask={actor_mask!r}"
            )
        terminal_count[episode_index] += int(done)

    invalid_terminal_counts = {
        episode_index: terminal_count[episode_index]
        for episode_index in anchors
        if terminal_count[episode_index] != 1
    }
    if invalid_terminal_counts:
        raise ValueError(
            f"Offline RL manifest {path} must contain one terminal anchor per episode; "
            f"invalid={invalid_terminal_counts}"
        )
    return anchors, metadata, header
