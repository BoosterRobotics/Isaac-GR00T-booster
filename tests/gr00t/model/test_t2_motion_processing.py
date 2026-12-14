# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
    _augment_world_yaw,
    _prepare_root_frame_actions,
    _rotation_matrix_from_6d,
)
import numpy as np


def _rotation_6d(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=np.float32)[..., :2].reshape(6)


def test_root_positions_are_relative_to_current_full_root_frame():
    yaw_90 = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float32)
    state = {"root_orientation_6d": _rotation_6d(yaw_90)[None]}
    action = {
        "motion_root_position": np.asarray(
            ((3.0, 5.0, 0.5), (3.0, 6.0, 0.5), (2.0, 5.0, 1.5)), dtype=np.float32
        )
    }
    config = SimpleNamespace(
        root_frame_position_keys={"motion_root_position": "root_orientation_6d"}
    )

    _prepare_root_frame_actions(state, action, config)

    np.testing.assert_allclose(
        action["motion_root_position"],
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 1.0))),
        atol=1.0e-6,
    )


def test_world_yaw_augmentation_is_shared_across_history_and_future():
    identity_6d = _rotation_6d(np.eye(3, dtype=np.float32))
    state = {"root_orientation_6d": np.tile(identity_6d, (6, 1))}
    action = {"motion_root_orientation_6d": np.tile(identity_6d, (40, 1))}
    state_config = SimpleNamespace(random_yaw_rotation_6d_keys=["root_orientation_6d"])
    action_config = SimpleNamespace(random_yaw_rotation_6d_keys=["motion_root_orientation_6d"])

    _augment_world_yaw(state, action, state_config, action_config, np.pi / 2.0)

    expected = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float32)
    state_matrices = _rotation_matrix_from_6d(state["root_orientation_6d"])
    action_matrices = _rotation_matrix_from_6d(action["motion_root_orientation_6d"])
    np.testing.assert_allclose(state_matrices, np.broadcast_to(expected, (6, 3, 3)), atol=1e-6)
    np.testing.assert_allclose(action_matrices, np.broadcast_to(expected, (40, 3, 3)), atol=1e-6)


def test_root_position_conversion_is_skipped_for_inference_without_actions():
    config = SimpleNamespace(
        root_frame_position_keys={"motion_root_position": "root_orientation_6d"}
    )
    _prepare_root_frame_actions({}, {}, config)
