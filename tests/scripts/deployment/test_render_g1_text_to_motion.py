# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys

import numpy as np
import pytest


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from render_g1_text_to_motion import (  # noqa: E402
    ACTION_DIMS,
    discover_motion_prefixes,
    load_motion_bundle,
    timeline_indices,
)


def test_discover_motion_prefixes_sorts_prompt_groups():
    keys = [
        "prompt.001_second.action.left_arm",
        "input.state.left_arm",
        "prompt.000_first.action.left_arm",
    ]

    assert discover_motion_prefixes(keys) == ["prompt.000_first", "prompt.001_second"]


def test_load_motion_bundle_validates_and_unbatches_actions(tmp_path: Path):
    npz_path = tmp_path / "motion.npz"
    arrays = {}
    prompts = ["First", "Second"]
    for index in range(2):
        prefix = f"prompt.{index:03d}_clip"
        for group, dimension in ACTION_DIMS.items():
            arrays[f"{prefix}.action.{group}"] = np.full((1, 4, dimension), index, dtype=np.float32)
    np.savez(npz_path, **arrays)
    npz_path.with_suffix(".json").write_text(json.dumps({"prompts": prompts}))

    clips = load_motion_bundle(npz_path)

    assert [clip.prompt for clip in clips] == prompts
    assert clips[0].horizon == 4
    np.testing.assert_array_equal(clips[1].actions["right_hand"], np.ones((4, 7)))


def test_load_motion_bundle_rejects_non_finite_actions(tmp_path: Path):
    npz_path = tmp_path / "motion.npz"
    arrays = {}
    for group, dimension in ACTION_DIMS.items():
        arrays[f"prompt.000_clip.action.{group}"] = np.zeros((1, 2, dimension))
    arrays["prompt.000_clip.action.waist"][0, 1, 1] = np.nan
    np.savez(npz_path, **arrays)
    npz_path.with_suffix(".json").write_text(json.dumps({"prompts": ["Only"]}))

    with pytest.raises(ValueError, match="non-finite"):
        load_motion_bundle(npz_path)


def test_timeline_indices_adds_holds_and_repeats():
    assert timeline_indices(3, repeat_frames=2, hold_frames=1) == [0, 0, 0, 1, 1, 2, 2, 2]
