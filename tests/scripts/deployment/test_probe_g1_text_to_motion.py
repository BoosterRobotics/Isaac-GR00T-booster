# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from probe_g1_text_to_motion import (  # noqa: E402
    set_observation_image,
    summarize_action,
    validate_and_summarize_actions,
)


def test_set_observation_image_repeats_across_batch_and_horizon():
    observation = {
        "video": {"ego_view": np.zeros((2, 3, 4, 5, 3), dtype=np.uint8)},
        "state": {},
        "language": {},
    }
    image = np.full((6, 7, 3), 123, dtype=np.uint8)

    set_observation_image(observation, image)

    assert observation["video"]["ego_view"].shape == (2, 3, 6, 7, 3)
    np.testing.assert_array_equal(observation["video"]["ego_view"][1, 2], image)


def test_summarize_action_reports_temporal_motion():
    action = np.array([[[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]], dtype=np.float32)

    summary = summarize_action(action)

    assert summary.shape == [1, 3, 2]
    assert summary.mean_step_l2 == pytest.approx(5.0)
    assert summary.start_to_end_l2 == pytest.approx(10.0)


def test_validate_and_summarize_actions_checks_keys_and_horizons():
    actions = {
        "left_arm": np.zeros((1, 4, 7), dtype=np.float32),
        "right_arm": np.zeros((1, 3, 7), dtype=np.float32),
    }

    with pytest.raises(ValueError, match="inconsistent horizons"):
        validate_and_summarize_actions(actions, ["left_arm", "right_arm"])

    with pytest.raises(ValueError, match="missing action keys"):
        validate_and_summarize_actions(actions, ["left_arm", "right_hand"])


def test_summarize_action_rejects_non_finite_values():
    action = np.zeros((1, 2, 3), dtype=np.float32)
    action[0, 1, 2] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        summarize_action(action)
