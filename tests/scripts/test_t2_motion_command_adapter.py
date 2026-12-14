# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from t2_motion_command_adapter import (  # noqa: E402
    DEFAULT_JOINT_POS_CONTROL,
    GR00T_STATE_DIM,
    GR00T_STATE_HISTORY,
    Gr00tStateHistory,
    align_root_orientation_chunk,
    finite_difference_joint_velocity,
    make_gr00t_state_row,
    quaternion_from_matrix_wxyz,
    quaternion_matrix_wxyz,
    rotation_6d_from_quat_wxyz,
    rotation_matrix_from_6d,
)


def test_gr00t_state_history_matches_training_offsets_and_initial_padding():
    history = Gr00tStateHistory()
    first = history.push(np.full(GR00T_STATE_DIM, 3.0, dtype=np.float32))
    np.testing.assert_array_equal(
        first, np.full((GR00T_STATE_HISTORY, GR00T_STATE_DIM), 3.0, dtype=np.float32)
    )

    history.reset()
    for frame in range(51):
        sampled = history.push(np.full(GR00T_STATE_DIM, frame, dtype=np.float32))
    np.testing.assert_array_equal(sampled[:, 0], np.asarray((0, 10, 20, 30, 40, 50)))


def test_align_root_orientation_chunk_preserves_relative_motion():
    yaw_90 = np.asarray([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float32)
    yaw_100_radians = np.deg2rad(100.0)
    yaw_100 = np.asarray(
        [np.cos(yaw_100_radians / 2), 0.0, 0.0, np.sin(yaw_100_radians / 2)],
        dtype=np.float32,
    )
    chunk = rotation_6d_from_quat_wxyz(np.stack((yaw_90, yaw_100)))[None]
    identity = rotation_6d_from_quat_wxyz(np.asarray([1.0, 0.0, 0.0, 0.0]))

    aligned = align_root_orientation_chunk(chunk, identity)
    aligned_matrices = rotation_matrix_from_6d(aligned)
    np.testing.assert_allclose(aligned_matrices[0, 0], np.eye(3), atol=1.0e-6)
    relative = aligned_matrices[0, 0].T @ aligned_matrices[0, 1]
    np.testing.assert_allclose(
        np.rad2deg(np.arctan2(relative[1, 0], relative[0, 0])), 10.0, atol=2.0e-5
    )


def test_make_gr00t_state_row_has_deployment_available_contract():
    row = make_gr00t_state_row(
        base_ang_vel=np.asarray((0.1, 0.2, 0.3)),
        joint_pos_control=DEFAULT_JOINT_POS_CONTROL + 1.0,
        joint_vel_control=np.full(31, 2.0),
        root_quat_canonical_wxyz=np.asarray((1.0, 0.0, 0.0, 0.0)),
    )

    assert row.shape == (71,)
    np.testing.assert_allclose(row[:31], 1.0)
    np.testing.assert_allclose(row[31:62], 2.0)
    np.testing.assert_allclose(row[68:71], (0.1, 0.2, 0.3))


def test_rotation_matrix_quaternion_round_trip():
    angle = np.float32(0.73)
    matrix = np.asarray(
        (
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    quaternion = quaternion_from_matrix_wxyz(matrix)
    np.testing.assert_allclose(quaternion_matrix_wxyz(quaternion), matrix, atol=1.0e-6)


def test_finite_difference_joint_velocity_uses_forward_then_backward_differences():
    positions = np.zeros((4, 31), dtype=np.float32)
    positions[:, 0] = np.asarray((0.0, 0.1, 0.3, 0.6), dtype=np.float32)

    velocity = finite_difference_joint_velocity(positions, fps=10.0)

    np.testing.assert_allclose(velocity[:, 0], (1.0, 1.0, 2.0, 3.0), atol=1.0e-6)
    np.testing.assert_array_equal(velocity[:, 1:], 0.0)
