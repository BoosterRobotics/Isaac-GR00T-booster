# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
import threading

from gr00t.data.utils import unnormalize_values_minmax
import numpy as np
import pytest
from scripts.deployment.t2_text_to_motion_web import (
    ACTION_DIMS,
    KNOWN_ACTION_DIMS,
    POLICY_DEFAULT_JOINT_POS,
    POLICY_TO_CONTROL,
    RobotBridgeClient,
    RTCReadyPlan,
    RuntimeState,
    T2MotionRuntime,
    _action_dims_from_policy,
    _base_ang_vel_from_orientations,
    _bspline_smooth_time,
    _motion_joint_velocity,
    _projected_gravity,
    _rotation_6d_from_matrix,
    _rotation_6d_from_quaternion_wxyz,
    _rotation_matrix_from_6d,
    _smooth_t2_action_chunk,
    _summary,
    _world_root_positions,
    align_root_orientation_chunk,
)


_CONTROLLER_WORKER_SPEC = importlib.util.spec_from_file_location(
    "t2_controller_worker_test",
    Path(__file__).parents[3] / "scripts/deployment/t2_text_to_motion_web/controller_worker.py",
)
assert _CONTROLLER_WORKER_SPEC is not None and _CONTROLLER_WORKER_SPEC.loader is not None
_CONTROLLER_WORKER = importlib.util.module_from_spec(_CONTROLLER_WORKER_SPEC)
_CONTROLLER_WORKER_SPEC.loader.exec_module(_CONTROLLER_WORKER)
T2MujocoRollout = _CONTROLLER_WORKER.T2MujocoRollout


def _identity_root(horizon: int) -> np.ndarray:
    return np.broadcast_to(
        np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32), (1, horizon, 6)
    ).copy()


def _trajectory(horizon: int = 40) -> dict[str, np.ndarray]:
    return {
        "motion_joint_pos": np.broadcast_to(
            POLICY_DEFAULT_JOINT_POS.reshape(1, 1, 31), (1, horizon, 31)
        ).copy(),
        "motion_joint_vel": np.zeros((1, horizon, 31), dtype=np.float32),
        "motion_root_orientation_6d": _identity_root(horizon),
    }


def _trajectory_with_root_position(horizon: int = 40) -> dict[str, np.ndarray]:
    trajectory = _trajectory(horizon)
    trajectory["motion_root_position"] = np.zeros((1, horizon, 3), dtype=np.float32)
    return trajectory


def test_summary_accepts_receding_horizon_buffer() -> None:
    summary = _summary(_trajectory(79))
    assert summary["horizon"] == 79
    assert summary["action_dim"] == sum(ACTION_DIMS.values())


def test_position_only_action_derives_joint_velocity_for_runtime_views() -> None:
    trajectory = _trajectory(3)
    trajectory.pop("motion_joint_vel")
    trajectory["motion_joint_pos"][0, :, 0] = [0.0, 0.1, 0.3]

    velocity = _motion_joint_velocity(trajectory)

    assert velocity.shape == (1, 3, 31)
    np.testing.assert_allclose(velocity[0, :, 0], [0.0, 5.0, 10.0])
    np.testing.assert_allclose(velocity[0, :, 1:], 0.0)


def test_action_smoothing_sigma_zero_is_an_exact_copy() -> None:
    trajectory = _trajectory(5)
    trajectory["motion_joint_pos"][0, 2, 0] = 3.0

    smoothed = _smooth_t2_action_chunk(trajectory, 0.0)

    for key in trajectory:
        np.testing.assert_array_equal(smoothed[key], trajectory[key])
        assert smoothed[key] is not trajectory[key]


def test_gaussian_action_smoothing_reduces_temporal_spike() -> None:
    trajectory = _trajectory(7)
    trajectory["motion_joint_pos"][:] = 0.0
    trajectory["motion_joint_pos"][0, 3, 0] = 10.0

    smoothed = _smooth_t2_action_chunk(trajectory, 1.0)

    assert 0.0 < smoothed["motion_joint_pos"][0, 2, 0]
    assert smoothed["motion_joint_pos"][0, 3, 0] < 10.0
    assert smoothed["motion_joint_pos"][0, 4, 0] > 0.0


def test_bspline_action_smoothing_reduces_temporal_spike() -> None:
    values = np.zeros((1, 21, 1), dtype=np.float32)
    values[0, 10, 0] = 10.0

    smoothed = _bspline_smooth_time(values, 6.0)

    assert np.isfinite(smoothed).all()
    assert smoothed[0, 10, 0] < 10.0
    assert np.max(np.abs(smoothed)) < 10.0


def test_bspline_lambda_controls_smoothing_strength() -> None:
    values = np.zeros((1, 21, 1), dtype=np.float32)
    values[0, 10, 0] = 10.0

    lightly_smoothed = _bspline_smooth_time(values, 6.0, smoothing_lambda=1.0)
    heavily_smoothed = _bspline_smooth_time(values, 6.0, smoothing_lambda=200.0)

    assert heavily_smoothed[0, 10, 0] < lightly_smoothed[0, 10, 0]


def test_action_smoothing_preserves_current_frame_anchor() -> None:
    trajectory = _trajectory(5)
    trajectory["motion_joint_pos"][0, 0, 0] = 2.5
    trajectory["motion_joint_pos"][0, 1, 0] = 9.0

    smoothed = _smooth_t2_action_chunk(trajectory, 1.0)

    np.testing.assert_array_equal(
        smoothed["motion_joint_pos"][:, 0], trajectory["motion_joint_pos"][:, 0]
    )
    np.testing.assert_array_equal(
        smoothed["motion_root_orientation_6d"][:, 0],
        trajectory["motion_root_orientation_6d"][:, 0],
    )


def test_action_smoothing_recomputes_joint_velocity_from_position() -> None:
    trajectory = _trajectory(4)
    trajectory["motion_joint_pos"][:] = 0.0
    trajectory["motion_joint_pos"][0, :, 0] = [0.0, 1.0, 3.0, 2.0]
    trajectory["motion_joint_vel"][:] = 123.0

    smoothed = _smooth_t2_action_chunk(trajectory, 1.0)
    expected = np.zeros_like(smoothed["motion_joint_pos"])
    expected[:, 1:] = np.diff(smoothed["motion_joint_pos"], axis=1) * 50.0

    np.testing.assert_allclose(smoothed["motion_joint_vel"], expected)


def test_action_smoothing_uses_executed_history_at_chunk_boundary() -> None:
    trajectory = _trajectory(5)
    trajectory["motion_joint_pos"][:] = 10.0
    history = _trajectory(4)
    history["motion_joint_pos"][:] = 0.0

    without_history = _smooth_t2_action_chunk(trajectory, 1.0)
    with_history = _smooth_t2_action_chunk(trajectory, 1.0, history=history)

    np.testing.assert_array_equal(
        with_history["motion_joint_pos"][:, 0], trajectory["motion_joint_pos"][:, 0]
    )
    assert with_history["motion_joint_pos"][0, 1, 0] < without_history["motion_joint_pos"][0, 1, 0]
    assert with_history["motion_joint_pos"][0, 1, 0] >= 0.0


def test_runtime_smoothing_history_is_from_executed_state_rows() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.action_smoothing_sigma = 1.0
    runtime.action_dims = dict(ACTION_DIMS)
    runtime._executed_action_history = []
    for value in (1.0, 2.0, 3.0):
        runtime._executed_action_history.append(
            {
                key: np.full((dimension,), value, dtype=np.float32)
                for key, dimension in ACTION_DIMS.items()
            }
        )

    history = runtime._smoothing_history_for_frame(_trajectory(), 2)

    assert history is not None
    assert history["motion_joint_pos"].shape == (1, 3, 31)
    np.testing.assert_array_equal(history["motion_joint_pos"][0, :, 0], [1.0, 2.0, 3.0])


def test_snapshot_accepts_position_only_action_without_web_image() -> None:
    trajectory = _trajectory_with_root_position(3)
    trajectory.pop("motion_joint_vel")
    trajectory["motion_joint_pos"][0, :, 0] = [0.0, 0.1, 0.3]
    runtime = object.__new__(T2MotionRuntime)
    runtime.action_dims = {
        "motion_joint_pos": 31,
        "motion_root_orientation_6d": 6,
        "motion_root_position": 3,
    }
    runtime.state = RuntimeState(trajectory=trajectory, cursor=2, simulate=False)
    runtime.status = lambda: {}

    snapshot = runtime._snapshot_locked(compact=True)
    np.testing.assert_allclose(snapshot["frame"]["joint_vel"][0], 10.0)
    assert "mjcf_image" not in snapshot


def test_checkpoint_action_contract_can_include_root_position() -> None:
    policy = type(
        "Policy",
        (),
        {
            "modality_configs": {
                "action": type(
                    "Action",
                    (),
                    {"modality_keys": list(KNOWN_ACTION_DIMS)},
                )()
            }
        },
    )()
    action_dims = _action_dims_from_policy(policy)
    summary = _summary(_trajectory_with_root_position(), action_dims)
    assert action_dims["motion_root_position"] == 3
    assert summary["action_dim"] == 71


def test_local_root_positions_are_anchored_in_render_world() -> None:
    yaw_90 = np.asarray([0.0, -1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    local = np.asarray([[[9.0, 9.0, 9.0], [10.0, 9.0, 9.0], [9.0, 9.0, 10.0]]])
    world = _world_root_positions(local, np.asarray([3.0, 4.0, 1.0]), yaw_90)

    np.testing.assert_allclose(
        world[0],
        np.asarray([[3.0, 4.0, 1.0], [3.0, 5.0, 1.0], [3.0, 4.0, 2.0]]),
        atol=1.0e-6,
    )


def test_quaternion_to_t2_orientation_6d() -> None:
    result = _rotation_6d_from_quaternion_wxyz(np.asarray([1, 0, 0, 0], dtype=np.float32))
    np.testing.assert_allclose(result, [1, 0, 0, 1, 0, 0])


def test_robot_bridge_client_requires_http_url() -> None:
    assert not RobotBridgeClient("").configured
    with pytest.raises(ValueError, match="http"):
        RobotBridgeClient("robot.local:8090")


def test_mujoco_rollout_preserves_out_of_limit_pd_target() -> None:
    """The web plant must expose the exact ONNX target; MJCF limits are not a PD clamp."""

    rollout = object.__new__(T2MujocoRollout)
    rollout.substeps = 0
    rollout.state = lambda: {}
    target = np.zeros(31, dtype=np.float32)
    target[3] = 99.0
    result = rollout.step(target)
    np.testing.assert_array_equal(result["target_control"], target)
    np.testing.assert_array_equal(result["applied_target_control"], target)


def test_kinematic_replan_preserves_world_root_prefix() -> None:
    runtime = object.__new__(T2MotionRuntime)
    old_trajectory = _trajectory_with_root_position()
    next_chunk = _trajectory_with_root_position()
    next_chunk["motion_root_position"][0, :, 0] = 5.0 + np.arange(40, dtype=np.float32)
    old_world = np.zeros((1, 40, 3), dtype=np.float32)
    old_world[0, :, 0] = np.arange(40, dtype=np.float32)
    runtime.state = RuntimeState(
        trajectory=old_trajectory,
        cursor=10,
        simulate=False,
        kinematic_root_position=old_world.copy(),
    )

    runtime._append_kinematic_root_chunk(old_trajectory, next_chunk, current_frame=10)

    np.testing.assert_array_equal(runtime.state.kinematic_root_position[:, :11], old_world[:, :11])
    np.testing.assert_allclose(runtime.state.kinematic_root_position[0, 11], [11.0, 0.0, 0.0])


def test_orientation_state_derivation() -> None:
    identity = _rotation_matrix_from_6d(np.asarray([1, 0, 0, 1, 0, 0], dtype=np.float32))
    assert np.allclose(_projected_gravity(identity), [0, 0, -1])

    quarter_turn = np.asarray([0, -1, 1, 0, 0, 0], dtype=np.float32)
    rotated = _rotation_matrix_from_6d(quarter_turn)
    assert np.allclose(_rotation_6d_from_matrix(rotated), quarter_turn)
    angular_velocity = _base_ang_vel_from_orientations(identity, rotated, dt=0.02)
    assert angular_velocity[2] > 70.0


def test_replanned_orientation_chunk_is_rigidly_aligned_to_anchor() -> None:
    yaw_degrees = np.asarray([90.0, 100.0], dtype=np.float32)
    yaw_radians = np.deg2rad(yaw_degrees)
    rotations = np.zeros((1, 2, 3, 3), dtype=np.float32)
    rotations[0, :, 0, 0] = np.cos(yaw_radians)
    rotations[0, :, 0, 1] = -np.sin(yaw_radians)
    rotations[0, :, 1, 0] = np.sin(yaw_radians)
    rotations[0, :, 1, 1] = np.cos(yaw_radians)
    rotations[0, :, 2, 2] = 1.0

    aligned = align_root_orientation_chunk(
        _rotation_6d_from_matrix(rotations), _identity_root(1)[0, 0]
    )
    aligned_matrices = _rotation_matrix_from_6d(aligned)
    np.testing.assert_allclose(aligned_matrices[0, 0], np.eye(3), atol=1.0e-6)

    relative = aligned_matrices[0, 0].T @ aligned_matrices[0, 1]
    relative_yaw_degrees = np.rad2deg(np.arctan2(relative[1, 0], relative[0, 0]))
    np.testing.assert_allclose(relative_yaw_degrees, 10.0, atol=1.0e-5)


def test_action_unnormalization_can_extrapolate_for_diagnostic_ab() -> None:
    params = {"min": np.asarray([0.0]), "max": np.asarray([10.0])}
    normalized = np.asarray([[2.0]], dtype=np.float32)
    assert np.allclose(unnormalize_values_minmax(normalized, params), [[10.0]])
    assert np.allclose(unnormalize_values_minmax(normalized, params, clip=False), [[15.0]])


class _FakePolicy:
    embodiment_tag = type("Tag", (), {"value": "booster_t2_motion_command"})()
    modality_configs = {
        "state": type(
            "State",
            (),
            {
                "delta_indices": [0],
                "modality_keys": [
                    "projected_gravity",
                    "base_ang_vel",
                    "joint_pos",
                    "joint_vel",
                    "last_action",
                    "root_orientation_6d",
                ],
            },
        )(),
        "language": type("Language", (), {"modality_keys": ["task"]})(),
    }

    def check_observation(self, observation) -> None:
        assert observation["state"]["joint_pos"].shape == (1, 1, 31)


class _HistoryPolicy:
    modality_configs = {
        "state": type(
            "State",
            (),
            {
                "delta_indices": [-50, -40, -30, -20, -10, 0],
                "modality_keys": [
                    "joint_pos",
                    "joint_vel",
                    "root_orientation_6d",
                    "base_ang_vel",
                ],
            },
        )(),
    }

    def check_observation(self, observation) -> None:
        assert observation["state"]["joint_pos"].shape == (1, 6, 31)


def test_multiframe_state_history_advances_at_control_rate() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.policy = _HistoryPolicy()
    runtime.state_horizon = 6
    runtime.state_history_sample_indices = np.asarray([0, 10, 20, 30, 40, 50])
    dimensions = {"joint_pos": 31, "joint_vel": 31, "root_orientation_6d": 6, "base_ang_vel": 3}
    runtime.state_history_rows = {
        key: np.zeros((51, dimension), dtype=np.float32) for key, dimension in dimensions.items()
    }
    runtime.observation = {
        "state": {
            key: np.zeros((1, 6, dimension), dtype=np.float32)
            for key, dimension in dimensions.items()
        }
    }

    values = None
    for frame in range(1, 52):
        values = {
            key: np.full(dimension, frame, dtype=np.float32)
            for key, dimension in dimensions.items()
        }
        runtime._record_state_history(values)
    assert values is not None
    runtime._write_gr00t_state(values)

    assert np.array_equal(
        runtime.observation["state"]["joint_pos"][0, :, 0],
        np.asarray([1, 11, 21, 31, 41, 51], dtype=np.float32),
    )


def test_replan_replaces_only_unexecuted_suffix() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = None
    runtime.policy = _FakePolicy()
    runtime.observation = {
        "state": {"root_orientation_6d": _identity_root(1)},
        "language": {"task": [["old prompt"]]},
    }
    runtime.state = RuntimeState(
        trajectory=_trajectory(), cursor=10, inference_count=1, last_replan_cursor=0
    )

    def fake_infer_chunk():
        runtime.state.inference_count += 1
        return _trajectory()

    runtime._infer_chunk = fake_infer_chunk
    runtime._replan(prompt="new prompt")

    assert runtime.state.cursor == 10
    assert runtime.state.trajectory["motion_joint_pos"].shape == (1, 50, 31)
    assert runtime.state.inference_count == 2
    assert runtime.state.last_replan_cursor == 10
    assert runtime.observation["language"]["task"] == [["new prompt"]]


def test_step_replans_at_every_crossed_interval() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = None
    runtime._lock = threading.RLock()
    runtime.state = RuntimeState(
        trajectory=_trajectory(), cursor=0, replan_interval_frames=2, last_replan_cursor=0
    )
    replan_frames = []

    def fake_replan():
        replan_frames.append(runtime.state.cursor)
        runtime.state.last_replan_cursor = runtime.state.cursor
        runtime.state.trajectory = _trajectory(
            runtime.state.trajectory["motion_joint_pos"].shape[1] + 39
        )

    runtime._replan = fake_replan
    runtime.snapshot = lambda *, compact=False: {
        "cursor": runtime.state.cursor,
        "compact": compact,
    }

    assert runtime.step(5) == {"cursor": 5, "compact": False}
    assert replan_frames == [2, 4]


def test_compact_step_requests_compact_snapshot() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = None
    runtime._lock = threading.RLock()
    runtime.state = RuntimeState(
        trajectory=_trajectory(), cursor=0, replan_interval_frames=10, last_replan_cursor=0
    )
    runtime._execute_controller_frame = lambda frame, render=False: None
    runtime.snapshot = lambda *, compact=False: {
        "cursor": runtime.state.cursor,
        "compact": compact,
    }

    assert runtime.step(3, compact=True) == {"cursor": 3, "compact": True}


def _async_runtime() -> T2MotionRuntime:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = None
    runtime.policy = object()
    runtime.action_dims = dict(ACTION_DIMS)
    runtime.observation = {"language": {"task": [["prompt"]]}}
    runtime._lock = threading.RLock()
    runtime._play_event = threading.Event()
    runtime._planner_request_id = 0
    runtime._rollout_id = 1
    runtime._queued_replan = False
    runtime._queued_replan_seed = None
    runtime.state = RuntimeState(
        trajectory=_trajectory(),
        prompt="prompt",
        cursor=10,
        inference_count=1,
        replan_interval_frames=10,
    )
    runtime._prepare_replan_observation_locked = lambda prompt: {"language": {"task": [[prompt]]}}
    runtime._execute_controller_frame = lambda frame, render=False: None
    return runtime


def _rtc_runtime() -> T2MotionRuntime:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = None
    runtime.policy = object()
    runtime.action_dims = dict(ACTION_DIMS)
    runtime.action_horizon = 40
    runtime.observation = {"language": {"task": [["prompt"]]}}
    runtime._lock = threading.RLock()
    runtime._play_event = threading.Event()
    runtime._planner_request_id = 0
    runtime._rollout_id = 1
    runtime._queued_replan = False
    runtime._queued_replan_seed = None
    runtime._normalized_trajectory = np.zeros((1, 40, 132), dtype=np.float32)
    runtime._rtc_ready_plan = None
    runtime.state = RuntimeState(
        trajectory=_trajectory(),
        prompt="prompt",
        cursor=19,
        execution_frame=19,
        chunk_start_execution_frame=0,
        inference_count=1,
        inference_schedule="realtime_chunking",
        rtc_overlap_frames=20,
        rtc_frozen_frames=4,
        rtc_ramp_rate=6.0,
    )
    runtime._prepare_replan_observation_locked = lambda prompt: {"language": {"task": [[prompt]]}}
    runtime._execute_controller_frame = lambda frame, render=False: None
    return runtime


def test_async_replan_skips_frames_consumed_during_inference() -> None:
    runtime = _async_runtime()
    old_trajectory = runtime.state.trajectory
    assert old_trajectory is not None
    old_trajectory["motion_joint_pos"][0, :, 0] = np.arange(40, dtype=np.float32)
    next_chunk = _trajectory()
    next_chunk["motion_joint_pos"][0, :, 0] = 100 + np.arange(40, dtype=np.float32)
    runtime.state.cursor = 13

    assert runtime._apply_async_replan_locked(next_chunk, start_cursor=10)

    trajectory = runtime.state.trajectory
    assert trajectory is not None
    np.testing.assert_array_equal(
        trajectory["motion_joint_pos"][0, :14, 0],
        np.arange(14, dtype=np.float32),
    )
    assert trajectory["motion_joint_pos"][0, 14, 0] == 104
    assert trajectory["motion_joint_pos"].shape[1] == 50
    assert runtime.state.replan_latency_frames == 3
    assert runtime.state.trajectory_revision == 1


def test_async_inference_does_not_hold_control_state_lock() -> None:
    runtime = _async_runtime()
    inference_started = threading.Event()
    release_inference = threading.Event()

    def blocking_inference(observation, *, denoising_steps, seed=None):
        inference_started.set()
        assert release_inference.wait(1.0)
        return _trajectory(), 60.0

    runtime._infer_observation = blocking_inference
    with runtime._lock:
        assert runtime._schedule_async_replan_locked(force=True)
    assert inference_started.wait(1.0)

    with runtime._lock:
        runtime._advance_deployment_tick_locked(render=False)
        runtime._advance_deployment_tick_locked(render=False)
        runtime._advance_deployment_tick_locked(render=False)
    assert runtime.state.cursor == 13

    release_inference.set()
    runtime._planner_thread.join(timeout=1.0)
    assert not runtime._planner_thread.is_alive()
    assert runtime.state.inference_count == 2
    assert runtime.state.replan_latency_frames == 3


def test_stale_async_result_is_discarded_after_rollout_invalidation() -> None:
    runtime = _async_runtime()
    inference_started = threading.Event()
    release_inference = threading.Event()
    replacement = _trajectory()
    replacement["motion_joint_pos"][:] = 5.0

    def blocking_inference(observation, *, denoising_steps, seed=None):
        inference_started.set()
        assert release_inference.wait(1.0)
        return replacement, 80.0

    runtime._infer_observation = blocking_inference
    original = runtime.state.trajectory
    with runtime._lock:
        assert runtime._schedule_async_replan_locked(force=True)
    assert inference_started.wait(1.0)
    with runtime._lock:
        runtime._invalidate_async_work_locked()
    release_inference.set()
    runtime._planner_thread.join(timeout=1.0)

    assert runtime.state.trajectory is original
    assert runtime.state.inference_count == 1
    assert not runtime.state.replan_pending


def test_manual_step_is_rejected_while_async_playback_is_active() -> None:
    runtime = _async_runtime()
    runtime.state.playing = True

    try:
        runtime.step(1)
    except ValueError as exc:
        assert "Pause asynchronous playback" in str(exc)
    else:
        raise AssertionError("manual step unexpectedly advanced an active deployment loop")


def test_rtc_uses_the_latest_state_instead_of_waiting_for_a_chunk_boundary() -> None:
    runtime = _rtc_runtime()
    runtime.state.cursor = 5
    runtime.state.execution_frame = 5
    runtime._normalized_trajectory[0, :, 0] = np.arange(40, dtype=np.float32)
    next_chunk = _trajectory()
    next_chunk["motion_joint_pos"][:] = 3.0
    normalized = np.ones((1, 40, 132), dtype=np.float32)
    captured = {}

    def fake_inference(observation, *, denoising_steps, seed=None, **kwargs):
        captured.update(kwargs)
        return next_chunk, 55.0, normalized

    runtime._infer_observation = fake_inference
    with runtime._lock:
        assert runtime._schedule_async_replan_locked()
    runtime._planner_thread.join(timeout=1.0)

    assert captured["rtc_previous_normalized_action"].shape == (1, 40, 132)
    assert captured["rtc_overlap_frames"] == 20
    np.testing.assert_array_equal(
        captured["rtc_previous_normalized_action"][0, -20:, 0],
        np.arange(5, 25, dtype=np.float32),
    )
    assert not runtime.state.rtc_plan_ready
    assert runtime.state.cursor == 0
    assert runtime.state.chunk_start_execution_frame == 5
    assert runtime.state.trajectory["motion_joint_pos"][0, 0, 0] == 3.0


def test_rtc_switches_at_mapped_overlap_cursor_and_keeps_fixed_horizon() -> None:
    runtime = _rtc_runtime()
    next_chunk = _trajectory()
    next_chunk["motion_joint_pos"][:] = 7.0
    normalized = np.ones((1, 40, 132), dtype=np.float32)
    runtime.state.execution_frame = 35
    runtime.state.cursor = 35
    runtime._rtc_ready_plan = RTCReadyPlan(
        trajectory=next_chunk,
        normalized_action=normalized,
        chunk_start_execution_frame=19,
        source_revision=runtime.state.trajectory_revision,
        inference_start_execution_frame=19,
        latency_ms=40.0,
    )
    runtime.state.rtc_plan_ready = True
    with runtime._lock:
        assert runtime._apply_rtc_ready_plan_locked()

    assert runtime.state.cursor == 16
    assert runtime.state.chunk_start_execution_frame == 19
    assert runtime.state.trajectory["motion_joint_pos"].shape[1] == 40
    assert not runtime.state.rtc_plan_ready


def test_rtc_starts_the_next_inference_on_the_next_control_tick() -> None:
    runtime = _rtc_runtime()
    runtime.state.cursor = 5
    runtime.state.execution_frame = 5
    first_started = threading.Event()
    first_release = threading.Event()

    def first_inference(observation, *, denoising_steps, seed=None, **kwargs):
        first_started.set()
        assert first_release.wait(1.0)
        return _trajectory(), 30.0, np.ones((1, 40, 132), dtype=np.float32)

    runtime._infer_observation = first_inference
    with runtime._lock:
        assert runtime._schedule_async_replan_locked()
    assert first_started.wait(1.0)
    first_release.set()
    runtime._planner_thread.join(timeout=1.0)
    assert not runtime.state.replan_pending

    second_started = threading.Event()
    second_release = threading.Event()

    def second_inference(observation, *, denoising_steps, seed=None, **kwargs):
        second_started.set()
        assert second_release.wait(1.0)
        return _trajectory(), 30.0, np.ones((1, 40, 132), dtype=np.float32)

    runtime._infer_observation = second_inference
    with runtime._lock:
        runtime._advance_deployment_tick_locked(render=False)
    assert second_started.wait(1.0)
    second_release.set()
    runtime._planner_thread.join(timeout=1.0)


def test_rtc_kinematic_root_is_anchored_at_the_mapped_cursor() -> None:
    runtime = _rtc_runtime()
    runtime.state.simulate = False
    old = _trajectory_with_root_position()
    old["motion_root_position"][0, :, 0] = np.arange(40, dtype=np.float32)
    runtime.state.trajectory = old
    runtime.state.kinematic_root_position = old["motion_root_position"].copy()
    next_chunk = _trajectory_with_root_position()
    next_chunk["motion_root_position"][0, :, 0] = 100.0 + np.arange(40, dtype=np.float32)
    runtime._rtc_ready_plan = RTCReadyPlan(
        trajectory=next_chunk,
        normalized_action=np.ones((1, 40, 132), dtype=np.float32),
        chunk_start_execution_frame=20,
        source_revision=runtime.state.trajectory_revision,
        inference_start_execution_frame=19,
        latency_ms=30.0,
    )
    runtime.state.rtc_plan_ready = True
    runtime.state.execution_frame = 35
    runtime.state.cursor = 35

    with runtime._lock:
        assert runtime._apply_rtc_ready_plan_locked()

    assert runtime.state.cursor == 15
    np.testing.assert_allclose(runtime.state.kinematic_root_position[0, 15], [35.0, 0.0, 0.0])


def test_controller_tick_is_held_at_chunk_end_while_planner_is_late() -> None:
    runtime = _rtc_runtime()
    runtime.state.inference_schedule = "fixed_frequency"
    runtime.state.cursor = 39
    runtime.state.execution_frame = 39
    calls = []
    runtime._execute_controller_frame = lambda frame, render=False: calls.append(frame)
    runtime._schedule_async_replan_locked = lambda force=False: None

    with runtime._lock:
        runtime._advance_deployment_tick_locked(render=False)

    assert calls == [39]
    assert runtime.state.execution_frame == 40


def test_rtc_settings_are_validated_against_the_checkpoint_horizon() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.action_horizon = 40
    with pytest.raises(ValueError, match="RTC requires"):
        runtime._validate_inference_schedule_locked("realtime_chunking", 4, 4, 6.0)
    with pytest.raises(ValueError, match="one of"):
        runtime._validate_inference_schedule_locked("unknown", 20, 4, 6.0)


class _FakeController:
    available = True
    error = None

    def infer(self, **inputs):
        reference_policy = inputs["reference_joint_pos_policy"][0]
        return {
            "absolute_joint_target_control": reference_policy[POLICY_TO_CONTROL],
            "residual_action_policy": np.full(31, 0.25, dtype=np.float32),
        }


def test_kinematic_execution_bypasses_controller() -> None:
    class _UnexpectedController:
        available = True

        def infer(self, **inputs):
            raise AssertionError(f"Controller must not run in kinematic mode: {inputs}")

    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = _UnexpectedController()
    runtime.state_horizon = 1
    runtime.state = RuntimeState(trajectory=_trajectory_with_root_position(), simulate=False)

    runtime._execute_controller_frame(0)


def test_controller_target_is_mapped_back_to_policy_order() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.controller = _FakeController()
    runtime.state = RuntimeState(trajectory=_trajectory())
    runtime._controller_joint_pos_control = np.zeros(31, dtype=np.float32)
    runtime._controller_joint_vel_control = np.zeros(31, dtype=np.float32)
    runtime._controller_root_quat_wxyz = np.asarray([1, 0, 0, 0], dtype=np.float32)
    runtime._controller_projected_gravity = np.asarray([0, 0, -1], dtype=np.float32)
    runtime._controller_base_ang_vel = np.zeros(3, dtype=np.float32)
    runtime._resize_controller_buffers(40)

    runtime._execute_controller_frame(0)

    assert np.allclose(
        runtime.state.controller_joint_pos[0, 0],
        runtime.state.trajectory["motion_joint_pos"][0, 0],
    )
    assert np.allclose(runtime.state.controller_residual[0, 0], 0.25)


def test_mujoco_state_is_used_for_gr00t_replan_contract() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.policy = _FakePolicy()
    runtime.observation = {
        "state": {"root_orientation_6d": _identity_root(1)},
        "language": {"task": [["prompt"]]},
    }
    runtime._controller_sim_joint_pos_policy = POLICY_DEFAULT_JOINT_POS + 0.125
    runtime._controller_joint_vel_control = np.full(31, 0.25, dtype=np.float32)
    runtime._controller_projected_gravity = np.asarray([0.1, 0.2, -0.97], dtype=np.float32)
    runtime._controller_base_ang_vel = np.asarray([0.3, 0.4, 0.5], dtype=np.float32)
    runtime._controller_sim_root_orientation_6d = _identity_root(1)[0, 0]

    runtime._set_state_from_mujoco()

    state = runtime.observation["state"]
    assert np.allclose(state["joint_pos"], 0.125)
    assert np.allclose(state["joint_vel"], 0.25)
    assert np.allclose(state["projected_gravity"], [0.1, 0.2, -0.97])
    assert np.allclose(state["base_ang_vel"], [0.3, 0.4, 0.5])
    assert np.allclose(state["last_action"], 0.0)


def test_difference_velocity_can_be_used_for_gr00t_replan_contract() -> None:
    runtime = object.__new__(T2MotionRuntime)
    runtime.policy = _FakePolicy()
    runtime.observation = {
        "state": {"root_orientation_6d": _identity_root(1)},
        "language": {"task": [["prompt"]]},
    }
    runtime.gr00t_velocity_source = "difference"
    runtime._controller_sim_joint_pos_policy = POLICY_DEFAULT_JOINT_POS
    runtime._controller_joint_vel_control = np.full(31, 9.0, dtype=np.float32)
    runtime._controller_diff_joint_vel_control = np.full(31, 0.25, dtype=np.float32)
    runtime._controller_projected_gravity = np.asarray([0, 0, -1], dtype=np.float32)
    runtime._controller_base_ang_vel = np.asarray([9.0, 9.0, 9.0], dtype=np.float32)
    runtime._controller_diff_base_ang_vel = np.asarray([0.3, 0.4, 0.5], dtype=np.float32)
    runtime._controller_sim_root_orientation_6d = _identity_root(1)[0, 0]

    runtime._set_state_from_mujoco()

    state = runtime.observation["state"]
    assert np.allclose(state["joint_vel"], 0.25)
    assert np.allclose(state["base_ang_vel"], [0.3, 0.4, 0.5])
