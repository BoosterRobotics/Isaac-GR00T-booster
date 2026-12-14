# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SCRIPT_DIR = Path(__file__).parents[3] / "scripts" / "deployment"
BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(BOOSTER_ROOT))

from t2_data_protocol import CONTROL_PHASE_ACTIVE, CONTROL_SOURCE_VLA  # noqa: E402
from t2_gr00t_motion_command_adapter import (  # noqa: E402
    HandStateFrame,
    RobotSnapshot,
    _action_chunk_to_references,
    _effective_rtc_frozen_frames,
    _hand_observation_rows,
    _hand_state_frame,
    _roll_normalized_action,
)


def test_rtc_frozen_prefix_covers_the_predicted_switch_frame() -> None:
    assert (
        _effective_rtc_frozen_frames(
            configured_frames=4,
            overlap_frames=20,
            previous_drop_frames=12,
        )
        == 13
    )
    assert (
        _effective_rtc_frozen_frames(
            configured_frames=4,
            overlap_frames=20,
            previous_drop_frames=2,
        )
        == 4
    )
    assert (
        _effective_rtc_frozen_frames(
            configured_frames=4,
            overlap_frames=20,
            previous_drop_frames=30,
        )
        == 19
    )


def test_rtc_switch_frame_continues_the_previous_chunk_timeline() -> None:
    previous = np.zeros((1, 40, 2), dtype=np.float32)
    previous[0, :, 0] = np.arange(40, dtype=np.float32)
    rolled = _roll_normalized_action(previous, cursor=3, overlap_frames=20)
    frozen = _effective_rtc_frozen_frames(
        configured_frames=4,
        overlap_frames=20,
        previous_drop_frames=12,
    )

    # The model copies rolled[-20:] to the new chunk's RTC prefix.  If the
    # prior chunk ended on frame 14, new frame 12 must continue with frame 15.
    rtc_prefix = rolled[0, -20:, 0]
    assert frozen == 13
    assert rtc_prefix[12] == 15.0


def test_direct_references_are_annotated_as_active_vla() -> None:
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    action = {
        "motion_joint_pos": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_joint_vel": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_root_orientation_6d": np.broadcast_to(identity_6d, (1, 40, 6)).copy(),
        "hand_left": np.zeros((1, 40, 6), dtype=np.float32),
        "hand_right": np.zeros((1, 40, 6), dtype=np.float32),
    }
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=1_000_000_000,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )

    references = _action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        sample_idx_start=10,
        joint_velocity_source="difference",
    )

    assert {frame.control_source for frame in references} == {CONTROL_SOURCE_VLA}
    assert {frame.control_phase for frame in references} == {CONTROL_PHASE_ACTIVE}


def test_hand_state_frame_reorders_joint_names_to_collection_contract() -> None:
    names = [
        "hand_left_index_joint",
        "hand_left_thumb_joint",
        "hand_left_pinky_joint",
        "hand_left_middle_joint",
        "hand_left_thumb_aux_joint",
        "hand_left_ring_joint",
    ]
    frame = _hand_state_frame(
        {
            "seq": 7,
            "side": "left",
            "source_wall_ns": 123,
            "joint_names": names,
            "position": [2, 0, 5, 3, 1, 4],
            "velocity": [12, 10, 15, 13, 11, 14],
            "effort": [22, 20, 25, 23, 21, 24],
        }
    )

    np.testing.assert_array_equal(frame.position, np.arange(6, dtype=np.float32))
    np.testing.assert_array_equal(frame.velocity, np.arange(10, 16, dtype=np.float32))
    np.testing.assert_array_equal(frame.effort, np.arange(20, 26, dtype=np.float32))


def test_hand_observation_rows_use_latest_when_history_is_missing_or_stale() -> None:
    contract = SimpleNamespace(
        needs_hand_state=True,
        hand_state_keys=("hand_left_position", "hand_right_effort"),
        state_delta_indices=(-5, 0, 10),
    )

    def frame(side: str, source_ns: int, value: float) -> HandStateFrame:
        values = np.full(6, value, dtype=np.float32)
        return HandStateFrame(
            seq=int(value),
            received_ns=source_ns,
            source_ns=source_ns,
            side=side,
            position=values,
            velocity=values + 10,
            effort=values + 20,
        )

    histories = {
        "left": deque([frame("left", 900_000_000, 1), frame("left", 1_000_000_000, 2)]),
        "right": deque([frame("right", 1_000_000_000, 3)]),
    }
    rows = _hand_observation_rows(contract, histories, anchor_ns=1_000_000_000)

    assert rows is not None
    # -5 frames selects the left historical sample; +10 is newer than all
    # cached feedback and therefore reuses the latest sample.
    np.testing.assert_array_equal(rows["hand_left_position"][:, 0], [1, 2, 2])
    # The right side has no sample at the historical timestamp, so it also
    # falls back to its latest cached feedback instead of synthesizing zeros.
    np.testing.assert_array_equal(rows["hand_right_effort"][:, 0], [23, 23, 23])


def test_hand_observation_rows_wait_until_each_required_side_has_feedback() -> None:
    contract = SimpleNamespace(
        needs_hand_state=True,
        hand_state_keys=("hand_left_position", "hand_right_position"),
        state_delta_indices=(0,),
    )
    left = HandStateFrame(
        seq=1,
        received_ns=1,
        source_ns=1,
        side="left",
        position=np.zeros(6, dtype=np.float32),
        velocity=np.zeros(6, dtype=np.float32),
        effort=np.zeros(6, dtype=np.float32),
    )

    assert (
        _hand_observation_rows(
            contract,
            {"left": deque([left]), "right": deque()},
            anchor_ns=1,
            require_hand_feedback=True,
        )
        is None
    )
