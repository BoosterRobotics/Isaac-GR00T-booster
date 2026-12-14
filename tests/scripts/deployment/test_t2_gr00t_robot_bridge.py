# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SCRIPT_DIR = Path(__file__).parents[3] / "scripts" / "deployment"
BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(BOOSTER_ROOT))

from t2_gr00t_robot_bridge import (  # noqa: E402
    DIAGNOSTIC_JOINT_NAMES,
    Gr00tStateHistorySampler,
    RobotSnapshot,
    _named_joint_values,
    action_chunk_to_references,
    angular_velocity_from_quat_delta,
    make_gr00t_observation,
    make_gr00t_state_row_from_snapshots,
    rpy_to_quat_wxyz,
    schedule_action_chunk,
)


def test_observation_matches_t2_checkpoint_contract() -> None:
    rows = np.arange(6 * 71, dtype=np.float32).reshape(6, 71)
    observation = make_gr00t_observation(rows, "walk forward")
    assert observation["state"]["joint_pos"].shape == (1, 6, 31)
    assert observation["state"]["joint_vel"].shape == (1, 6, 31)
    assert observation["state"]["root_orientation_6d"].shape == (1, 6, 6)
    assert observation["state"]["base_ang_vel"].shape == (1, 6, 3)
    assert set(observation["state"]) == {
        "joint_pos",
        "joint_vel",
        "root_orientation_6d",
        "base_ang_vel",
    }
    assert observation["language"]["annotation.human.task_description"] == [["walk forward"]]


def test_low_state_row_uses_actual_snapshot_dt_for_velocity() -> None:
    previous = RobotSnapshot(
        seq=1,
        recv_ns=1_000_000_000,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    current = RobotSnapshot(
        seq=2,
        recv_ns=1_100_000_000,
        joint_pos_control=np.ones(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    row, _ = make_gr00t_state_row_from_snapshots(
        current,
        previous,
        initial_yaw_inverse=None,
        state_velocity_source="diff",
        default_joint_pos_control=np.zeros(31, dtype=np.float32),
    )
    np.testing.assert_allclose(row[:31], 1.0)
    np.testing.assert_allclose(row[31:62], 10.0)


def test_difference_velocity_does_not_fall_back_to_reported_first_sample() -> None:
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=1_000_000_000,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.full(31, 123.0, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.full(3, 456.0, dtype=np.float32),
    )
    row, _ = make_gr00t_state_row_from_snapshots(
        snapshot,
        None,
        initial_yaw_inverse=None,
        state_velocity_source="diff",
        default_joint_pos_control=np.zeros(31, dtype=np.float32),
    )
    np.testing.assert_array_equal(row[31:62], np.zeros(31, dtype=np.float32))
    np.testing.assert_array_equal(row[68:71], np.zeros(3, dtype=np.float32))


def test_quaternion_difference_returns_body_rate() -> None:
    current = rpy_to_quat_wxyz(np.asarray([0.0, 0.0, 0.02], dtype=np.float32))
    velocity = angular_velocity_from_quat_delta(
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), current, dt=0.02
    )
    np.testing.assert_allclose(velocity, [0.0, 0.0, 1.0], atol=1.0e-4)


def test_action_chunk_is_reanchored_and_mapped_to_control_order() -> None:
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    action = {
        "motion_joint_pos": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_joint_vel": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_root_orientation_6d": np.broadcast_to(identity_6d, (1, 40, 6)).copy(),
        "motion_root_position": np.zeros((1, 40, 3), dtype=np.float32),
    }
    action["motion_joint_pos"][0, :, 0] = np.arange(40, dtype=np.float32)
    action["motion_root_position"][0, :, 0] = np.arange(40, dtype=np.float32) * 0.02
    snapshot = RobotSnapshot(
        seq=7,
        recv_ns=100,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.asarray([1.0, 2.0, 0.9], dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    contract = SimpleNamespace(policy_to_control=np.arange(31, dtype=np.int64))
    frames = action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        contract=contract,
        sample_idx_start=20,
    )
    assert len(frames) == 40
    assert frames[0].sample_idx == 20
    np.testing.assert_allclose(frames[0].root_pos, snapshot.root_position_w)
    np.testing.assert_allclose(frames[-1].root_pos, [1.78, 2.0, 0.9], atol=1.0e-5)
    np.testing.assert_allclose(frames[-1].joint_pos[0], 39.0)


def test_motion_command_action_without_root_position_keeps_current_root() -> None:
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    action = {
        "motion_joint_pos": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_joint_vel": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_root_orientation_6d": np.broadcast_to(identity_6d, (1, 40, 6)).copy(),
        "hand_left": np.zeros((1, 40, 6), dtype=np.float32),
        "hand_right": np.zeros((1, 40, 6), dtype=np.float32),
    }
    root = np.asarray([0.2, -0.4, 0.9], dtype=np.float32)
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=100,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=root,
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    frames = action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        contract=SimpleNamespace(policy_to_control=np.arange(31, dtype=np.int64)),
        sample_idx_start=0,
    )
    assert len(frames) == 40
    for frame in frames:
        np.testing.assert_allclose(frame.root_pos, root)


def test_schedule_action_chunk_drops_expired_prefix_without_reanchoring_root() -> None:
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    action = {
        "motion_joint_pos": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_joint_vel": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_root_orientation_6d": np.broadcast_to(identity_6d, (1, 40, 6)).copy(),
        "motion_root_position": np.zeros((1, 40, 3), dtype=np.float32),
    }
    action["motion_joint_pos"][0, :, 0] = np.arange(40, dtype=np.float32)
    action["motion_root_position"][0, :, 0] = np.arange(40, dtype=np.float32) * 0.02
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=100,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.asarray([1.0, 2.0, 0.9], dtype=np.float32),
        root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    scheduled = schedule_action_chunk(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        contract=SimpleNamespace(policy_to_control=np.arange(31, dtype=np.int64)),
        desired_start_idx=10,
        first_unsent_idx=13,
    )
    assert scheduled[0].sample_idx == 13
    np.testing.assert_allclose(scheduled[0].joint_pos[0], 3.0)
    np.testing.assert_allclose(scheduled[0].root_pos, [1.06, 2.0, 0.9], atol=1.0e-5)
    assert scheduled[-1].sample_idx == 52


def test_initial_root_frame_removes_yaw_only() -> None:
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=1_000_000_000,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=rpy_to_quat_wxyz(np.asarray([0.2, -0.1, 0.7], dtype=np.float32)),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    row, _ = make_gr00t_state_row_from_snapshots(
        snapshot,
        None,
        initial_yaw_inverse=None,
        state_velocity_source="diff",
        default_joint_pos_control=np.zeros(31, dtype=np.float32),
    )
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    assert not np.allclose(row[62:68], identity_6d, atol=1.0e-3)


def test_500hz_low_state_is_sampled_on_the_50hz_training_grid() -> None:
    sampler = Gr00tStateHistorySampler(
        state_velocity_source="diff",
        default_joint_pos_control=np.zeros(31, dtype=np.float32),
    )
    accepted = 0
    for tick in range(501):
        elapsed_s = tick * 0.002
        snapshot = RobotSnapshot(
            seq=tick + 1,
            recv_ns=1_000_000_000 + tick * 2_000_000,
            joint_pos_control=np.full(31, elapsed_s, dtype=np.float32),
            reported_joint_vel_control=np.zeros(31, dtype=np.float32),
            root_position_w=np.zeros(3, dtype=np.float32),
            root_quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            reported_base_ang_vel=np.zeros(3, dtype=np.float32),
        )
        accepted += int(sampler.push(snapshot))

    assert accepted == 51
    assert sampler.sample_count == 51
    assert sampler.latest_history is not None
    np.testing.assert_allclose(
        sampler.latest_history[:, 0],
        np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(sampler.latest_history[1:, 31], 1.0, atol=1.0e-5)


def test_action_root_orientation_restores_startup_yaw_without_measured_tilt() -> None:
    identity_6d = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    action = {
        "motion_joint_pos": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_joint_vel": np.zeros((1, 40, 31), dtype=np.float32),
        "motion_root_orientation_6d": np.broadcast_to(identity_6d, (1, 40, 6)).copy(),
        "motion_root_position": np.zeros((1, 40, 3), dtype=np.float32),
    }
    snapshot = RobotSnapshot(
        seq=1,
        recv_ns=100,
        joint_pos_control=np.zeros(31, dtype=np.float32),
        reported_joint_vel_control=np.zeros(31, dtype=np.float32),
        root_position_w=np.zeros(3, dtype=np.float32),
        root_quat_wxyz=rpy_to_quat_wxyz(np.asarray([0.2, -0.1, 0.7], dtype=np.float32)),
        reported_base_ang_vel=np.zeros(3, dtype=np.float32),
    )
    world_yaw = rpy_to_quat_wxyz(np.asarray([0.0, 0.0, 0.7], dtype=np.float32))
    frames = action_chunk_to_references(
        action,
        snapshot=snapshot,
        world_yaw_wxyz=world_yaw,
        contract=SimpleNamespace(policy_to_control=np.arange(31, dtype=np.int64)),
        sample_idx_start=0,
    )
    np.testing.assert_allclose(frames[0].root_quat, world_yaw, atol=1.0e-6)


def test_robot_bridge_defaults_to_paths_inside_its_bundle() -> None:
    source = (SCRIPT_DIR / "t2_gr00t_robot_bridge.py").read_text()
    assert "DEFAULT_BOOSTER_ROOT = BUNDLE_ROOT" in source
    assert 'BUNDLE_ROOT / "checkpoints" / (' in " ".join(source.split())
    assert "model_125800_motion_token.onnx" in source
    assert 'parser.add_argument("--policy-host", required=True)' in source


def test_robot_bridge_uses_local_policy_client_constructor() -> None:
    source = (SCRIPT_DIR / "t2_gr00t_robot_bridge.py").read_text()
    assert "strict=False" not in source


def test_diagnostic_joint_values_preserve_control_order() -> None:
    names = (
        "left_knee_pitch_joint",
        "waist_pitch_joint",
        "right_knee_pitch_joint",
    )
    values = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    assert _named_joint_values(values, names, DIAGNOSTIC_JOINT_NAMES) == {
        "waist_pitch_joint": 2.0,
        "left_knee_pitch_joint": 1.0,
        "right_knee_pitch_joint": 3.0,
    }


def test_robot_bridge_exposes_read_only_prediction_endpoint() -> None:
    source = (SCRIPT_DIR / "t2_gr00t_robot_bridge.py").read_text()
    assert 'self.path == "/prediction"' in source
    assert "def prediction(self)" in source
