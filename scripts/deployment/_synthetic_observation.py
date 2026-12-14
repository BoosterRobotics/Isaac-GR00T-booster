# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic observations for TensorRT shape capture and local benchmarking."""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_SYNTHETIC_PROMPT = "Transfer the box to the target location."


def prepare_synthetic_observation(
    policy: Any,
    *,
    image_height: int = 480,
    image_width: int = 640,
    prompt: str = DEFAULT_SYNTHETIC_PROMPT,
) -> dict[str, dict[str, Any]]:
    """Build one valid observation from a policy's modality config and statistics.

    TensorRT export only needs a representative inference to capture tensor
    shapes. State dimensions come from the checkpoint statistics, while image
    and language values are deterministic placeholders.
    """
    if image_height <= 0 or image_width <= 0:
        raise ValueError("Synthetic image dimensions must be positive")

    modality_configs = policy.get_modality_config()
    embodiment = policy.embodiment_tag.value
    all_statistics = getattr(policy.processor, "statistics", {})
    if not all_statistics:
        state_action_processor = getattr(policy.processor, "state_action_processor", None)
        all_statistics = getattr(state_action_processor, "statistics", {})
    try:
        state_statistics = all_statistics[embodiment]["state"]
    except KeyError as exc:
        raise ValueError(
            f"Checkpoint statistics do not contain state dimensions for {embodiment!r}"
        ) from exc

    observation: dict[str, dict[str, Any]] = {
        "video": {},
        "state": {},
        "language": {},
    }

    video_horizon = len(modality_configs["video"].delta_indices)
    for key in modality_configs["video"].modality_keys:
        observation["video"][key] = np.zeros(
            (1, video_horizon, image_height, image_width, 3), dtype=np.uint8
        )

    state_horizon = len(modality_configs["state"].delta_indices)
    for key in modality_configs["state"].modality_keys:
        if key not in state_statistics:
            raise ValueError(
                f"Checkpoint statistics do not contain required state key {key!r} "
                f"for {embodiment!r}"
            )
        stats = state_statistics[key]
        values = next(
            (stats[name] for name in ("mean", "q50", "min") if stats.get(name) is not None),
            None,
        )
        if values is None:
            raise ValueError(f"State statistics for {key!r} do not contain usable values")
        state = np.asarray(values, dtype=np.float32).reshape(-1)
        if state.size == 0:
            raise ValueError(f"State statistics for {key!r} are empty")
        observation["state"][key] = np.broadcast_to(
            state, (1, state_horizon, state.shape[0])
        ).copy()

    language_horizon = len(modality_configs["language"].delta_indices)
    for key in modality_configs["language"].modality_keys:
        observation["language"][key] = [[prompt] * language_horizon]

    policy.check_observation(observation)
    return observation
