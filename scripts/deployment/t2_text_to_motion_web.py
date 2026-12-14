#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local web console for Booster T2 text-to-motion rollouts.

Each policy call predicts a 40-frame motion chunk. After a configurable number
of predicted frames is executed, the current rollout state conditions the next
GR00T call and the unexecuted suffix is replanned. Simulation uses a persistent
MuJoCo plant with an optional native viewer; the web API carries state only.
Neither mode connects to robot hardware.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import numpy as np
from scipy.interpolate import BSpline


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from t2_booster_contract import (  # noqa: E402
    CONTROL_JOINT_NAMES,
    DEFAULT_JOINT_POS,
    POLICY_JOINT_NAMES,
)
from t2_motion_command_adapter import align_root_orientation_chunk  # noqa: E402


DEFAULT_MODEL_PATH = REPO_ROOT / Path(
    "checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000"
)
WEB_ROOT = Path(__file__).resolve().parent / "t2_text_to_motion_web"
DEFAULT_MJCF_PATH = Path(
    "/home/ubuntu/projects/IM_retargeter/assets/booster_t2_v1p2/T2_v1p2_31dof.xml"
)
DEFAULT_CONTROLLER_ONNX = REPO_ROOT / Path(
    "checkpoints/"
    "2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_exp13-5_s11_"
    "model_82400.t2-eqds-contract-v2.onnx"
)
DEFAULT_CONTROLLER_PYTHON = Path(
    "/home/ubuntu/projects/unidentified-flying-objects/.venv/bin/python"
)
ACTUATOR_DELAY_MODES = ("none",)
GR00T_VELOCITY_SOURCES = ("direct", "difference")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
ACTION_HORIZON = 40
PLAYBACK_STEP_FRAMES = 10
PLAYBACK_RATE_HZ = 50
INFERENCE_SCHEDULES = ("fixed_frequency", "realtime_chunking")
DEFAULT_INFERENCE_SCHEDULE = "fixed_frequency"
DEFAULT_RTC_OVERLAP_FRAMES = 20
DEFAULT_RTC_FROZEN_FRAMES = 4
DEFAULT_RTC_RAMP_RATE = 6.0
DEFAULT_ACTION_SMOOTHING_SIGMA = 6.0
DEFAULT_ACTION_SMOOTHING_LAMBDA = DEFAULT_ACTION_SMOOTHING_SIGMA**4 / 16.0
ACTION_SMOOTHING_MODES = ("gaussian", "bspline")
DEFAULT_ACTION_SMOOTHING_MODE = "bspline"
DEFAULT_KINEMATIC_ROOT_POSITION = np.asarray([0.0, 0.0, 0.979], dtype=np.float32)
DEFAULT_ROBOT_CONTROL_URL = ""
ACTION_DIMS = {
    "motion_joint_pos": 31,
    "motion_joint_vel": 31,
    "motion_root_orientation_6d": 6,
}
KNOWN_ACTION_DIMS = {
    **ACTION_DIMS,
    "motion_root_position": 3,
}
POLICY_DEFAULT_JOINT_POS = np.asarray(
    [DEFAULT_JOINT_POS[CONTROL_JOINT_NAMES.index(name)] for name in POLICY_JOINT_NAMES],
    dtype=np.float32,
)
DEFAULT_JOINT_POS_CONTROL = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)
CONTROL_TO_POLICY = np.asarray(
    [CONTROL_JOINT_NAMES.index(name) for name in POLICY_JOINT_NAMES], dtype=np.int64
)
POLICY_TO_CONTROL = np.asarray(
    [POLICY_JOINT_NAMES.index(name) for name in CONTROL_JOINT_NAMES], dtype=np.int64
)
STATE_KEYS = (
    "projected_gravity",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "last_action",
    "root_orientation_6d",
)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class RobotBridgeClient:
    """Small HTTP client for the robot-side bridge control API."""

    def __init__(self, base_url: str, *, timeout_s: float = 2.0) -> None:
        value = str(base_url).strip().rstrip("/")
        parsed = urlparse(value)
        if value and parsed.scheme not in {"http", "https"}:
            raise ValueError("robot control URL must start with http:// or https://")
        if value and not parsed.netloc:
            raise ValueError("robot control URL must include a host")
        self.base_url = value
        self.timeout_s = float(timeout_s)

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.configured:
            raise RuntimeError("Robot bridge URL is not configured")
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(f"{self.base_url}/{str(path).lstrip('/')}", data=body, headers=headers)
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"robot bridge HTTP {error.code}: {detail[:500]}") from error
        except URLError as error:
            raise RuntimeError(f"robot bridge unavailable: {error.reason}") from error
        try:
            result = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("robot bridge returned invalid JSON") from error
        if not isinstance(result, dict):
            raise RuntimeError("robot bridge returned a non-object response")
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        return result

    def status(self) -> dict[str, Any]:
        return self.request("status")

    def prediction(self) -> dict[str, Any]:
        return self.request("prediction")

    def set_prompt(self, prompt: str) -> dict[str, Any]:
        return self.request("prompt", {"prompt": str(prompt)})

    def set_playing(self, playing: bool) -> dict[str, Any]:
        return self.request("play", {"playing": bool(playing)})

    def reset(self) -> dict[str, Any]:
        return self.request("reset", {})


def _summary(
    action: dict[str, np.ndarray], action_dims: dict[str, int] | None = None
) -> dict[str, Any]:
    action_dims = ACTION_DIMS if action_dims is None else action_dims
    groups = {}
    all_values = []
    horizon: int | None = None
    for key, expected_dim in action_dims.items():
        values = np.asarray(action[key], dtype=np.float32)
        if values.ndim != 3 or values.shape[0] != 1 or values.shape[2] != expected_dim:
            raise ValueError(f"Unexpected {key} shape {values.shape}")
        if horizon is None:
            horizon = values.shape[1]
        elif values.shape[1] != horizon:
            raise ValueError(f"Action groups have different horizons: {key}={values.shape[1]}")
        if not np.isfinite(values).all():
            raise ValueError(f"{key} contains non-finite values")
        trajectory = values[0]
        delta = np.diff(trajectory, axis=0)
        groups[key] = {
            "shape": list(values.shape),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "mean_step_l2": float(np.linalg.norm(delta, axis=-1).mean()),
        }
        all_values.append(trajectory)
    flat = np.concatenate(all_values, axis=-1)
    assert horizon is not None
    return {
        "groups": groups,
        "horizon": horizon,
        "action_dim": int(flat.shape[-1]),
        "frame_min": [float(x) for x in flat.min(axis=1)],
        "frame_max": [float(x) for x in flat.max(axis=1)],
    }


def _motion_joint_velocity(trajectory: dict[str, np.ndarray]) -> np.ndarray:
    """Return predicted joint velocity, deriving it for position-only actions."""
    velocity = trajectory.get("motion_joint_vel")
    if velocity is not None:
        return np.asarray(velocity, dtype=np.float32)
    position = np.asarray(trajectory["motion_joint_pos"], dtype=np.float32)
    if position.ndim != 3 or position.shape[-1] != 31:
        raise ValueError(f"Unexpected motion_joint_pos shape {position.shape}")
    derived = np.zeros_like(position)
    if position.shape[1] > 1:
        derived[:, 1:] = np.diff(position, axis=1) * PLAYBACK_RATE_HZ
    return derived


def _gaussian_smooth_time(values: np.ndarray, sigma: float) -> np.ndarray:
    """Apply a normalized Gaussian low-pass along the trajectory time axis."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"Expected [batch, time, dim] values, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Cannot smooth non-finite trajectory values")
    sigma = float(sigma)
    if sigma <= 0.0 or values.shape[1] < 2:
        return values.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    smoothed = np.zeros_like(values)
    for index, weight in enumerate(kernel):
        smoothed += weight * padded[:, index : index + values.shape[1], :]
    return smoothed


@lru_cache(maxsize=32)
def _bspline_projection(
    time_length: int, sigma_key: float, smoothing_lambda_key: float
) -> np.ndarray:
    sigma = float(sigma_key)
    smoothing_lambda = float(smoothing_lambda_key)
    x = np.arange(time_length, dtype=np.float64)
    spacing = max(1.0, sigma)
    interior = np.arange(spacing, x[-1], spacing, dtype=np.float64)
    knots = np.r_[np.repeat(x[0], 4), interior, np.repeat(x[-1], 4)]
    basis = BSpline.design_matrix(x, knots, 3).toarray()
    second_diff = np.diff(np.eye(basis.shape[1]), n=2, axis=0)
    regularizer = smoothing_lambda * (second_diff.T @ second_diff)
    return basis @ np.linalg.solve(
        basis.T @ basis + regularizer + np.eye(basis.shape[1]) * 1.0e-6,
        basis.T,
    )


def _bspline_smooth_time(
    values: np.ndarray,
    sigma: float,
    smoothing_lambda: float | None = None,
) -> np.ndarray:
    """Fit a regularized cubic B-spline along trajectory time."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"Expected [batch, time, dim] values, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Cannot smooth non-finite trajectory values")
    sigma = float(sigma)
    smoothing_lambda = (
        DEFAULT_ACTION_SMOOTHING_LAMBDA if smoothing_lambda is None else float(smoothing_lambda)
    )
    if not np.isfinite(smoothing_lambda) or smoothing_lambda < 0.0:
        raise ValueError("smoothing_lambda must be a finite non-negative number")
    if sigma <= 0.0:
        return values.copy()
    if values.shape[1] < 5:
        return _gaussian_smooth_time(values, sigma)
    projection = _bspline_projection(values.shape[1], round(sigma, 6), round(smoothing_lambda, 6))
    fitted = np.einsum("ts,bsd->btd", projection, values, optimize=True)
    return np.clip(fitted, values.min(axis=1, keepdims=True), values.max(axis=1, keepdims=True))


def _smooth_t2_action_chunk(
    actions: dict[str, np.ndarray],
    sigma: float,
    history: dict[str, np.ndarray] | None = None,
    mode: str = "gaussian",
    smoothing_lambda: float | None = None,
) -> dict[str, np.ndarray]:
    """Smooth references with optional past context while preserving frame zero."""
    if float(sigma) <= 0.0:
        return {key: np.asarray(value, dtype=np.float32).copy() for key, value in actions.items()}
    if mode not in ACTION_SMOOTHING_MODES:
        raise ValueError(f"action smoothing mode must be one of {ACTION_SMOOTHING_MODES}")
    if mode == "gaussian":
        smoother = _gaussian_smooth_time
    else:

        def smoother(values: np.ndarray, value_sigma: float) -> np.ndarray:
            return _bspline_smooth_time(values, value_sigma, smoothing_lambda)

    result = {}
    for key, value in actions.items():
        current = np.asarray(value, dtype=np.float32)
        if history is not None:
            previous = np.asarray(history[key], dtype=np.float32)
            if previous.ndim != 3 or previous.shape[0] != current.shape[0]:
                raise ValueError(f"Unexpected smoothing history shape for {key}: {previous.shape}")
            context = np.concatenate((previous, current), axis=1)
            smoothed = smoother(context, sigma)[:, -current.shape[1] :]
        else:
            smoothed = smoother(current, sigma)
        result[key] = smoothed
    # The first reference is already the current state used to start the rollout.
    for key in result:
        result[key][:, 0] = np.asarray(actions[key], dtype=np.float32)[:, 0]
    if "motion_joint_pos" in result and "motion_joint_vel" in result:
        position = result["motion_joint_pos"]
        velocity = np.zeros_like(position)
        if position.shape[1] > 1:
            velocity[:, 1:] = np.diff(position, axis=1) * PLAYBACK_RATE_HZ
        result["motion_joint_vel"] = velocity
    return result


def _action_dims_from_policy(policy: Any) -> dict[str, int]:
    """Read the T2 action groups from the checkpoint's modality contract."""
    action_config = policy.modality_configs["action"]
    keys = list(action_config.modality_keys)
    unknown = [key for key in keys if key not in KNOWN_ACTION_DIMS]
    if unknown:
        raise ValueError(f"Unsupported T2 action groups in checkpoint: {unknown}")
    action_dims = {key: KNOWN_ACTION_DIMS[key] for key in keys}
    if set(action_dims) != set(keys):
        raise ValueError("Checkpoint action modality contains no recognized T2 action groups")
    return action_dims


def _world_root_positions(
    local_positions: np.ndarray,
    anchor_position: np.ndarray,
    anchor_orientation_6d: np.ndarray,
) -> np.ndarray:
    """Anchor one current-root-frame position chunk in the render world."""
    local = np.asarray(local_positions, dtype=np.float32)
    if local.ndim != 3 or local.shape[0] != 1 or local.shape[-1] != 3:
        raise ValueError(f"Expected local root positions with shape [1, T, 3], got {local.shape}")
    anchor = np.asarray(anchor_position, dtype=np.float32).reshape(3)
    rotation = _rotation_matrix_from_6d(anchor_orientation_6d).reshape(3, 3)
    local_delta = local - local[:, :1]
    world_delta = np.matmul(local_delta, rotation.T)
    return (anchor.reshape(1, 1, 3) + world_delta).astype(np.float32)


def _rotation_matrix_from_6d(rotation_6d: np.ndarray) -> np.ndarray:
    """Project first-two-column rotation features onto SO(3)."""
    values = np.asarray(rotation_6d, dtype=np.float32)
    if values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite [..., 6] root orientation, got {values.shape}")
    columns = values.reshape(*values.shape[:-1], 3, 2)
    first = columns[..., :, 0]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= 1.0e-6):
        raise ValueError("Root orientation has a degenerate first axis")
    first = first / first_norm
    second = columns[..., :, 1]
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= 1.0e-6):
        raise ValueError("Root orientation has collinear first and second axes")
    second = second / second_norm
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1).astype(np.float32)


def _rotation_6d_from_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix[..., :, :2].reshape(*matrix.shape[:-2], 6).astype(np.float32)


def _quaternion_wxyz_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert one proper rotation matrix to a normalized WXYZ quaternion."""
    value = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(value))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            [
                0.25 * scale,
                (value[2, 1] - value[1, 2]) / scale,
                (value[0, 2] - value[2, 0]) / scale,
                (value[1, 0] - value[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(value)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = np.sqrt(1.0 + value[0, 0] - value[1, 1] - value[2, 2]) * 2.0
            quaternion = np.asarray(
                [
                    (value[2, 1] - value[1, 2]) / scale,
                    0.25 * scale,
                    (value[0, 1] + value[1, 0]) / scale,
                    (value[0, 2] + value[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = np.sqrt(1.0 + value[1, 1] - value[0, 0] - value[2, 2]) * 2.0
            quaternion = np.asarray(
                [
                    (value[0, 2] - value[2, 0]) / scale,
                    (value[0, 1] + value[1, 0]) / scale,
                    0.25 * scale,
                    (value[1, 2] + value[2, 1]) / scale,
                ]
            )
        else:
            scale = np.sqrt(1.0 + value[2, 2] - value[0, 0] - value[1, 1]) * 2.0
            quaternion = np.asarray(
                [
                    (value[1, 0] - value[0, 1]) / scale,
                    (value[0, 2] + value[2, 0]) / scale,
                    (value[1, 2] + value[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError("Rotation matrix produced an invalid quaternion")
    return (quaternion / norm).astype(np.float32)


def _rotation_matrix_from_quaternion_wxyz(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float32).reshape(4)
    value = value / max(float(np.linalg.norm(value)), 1.0e-12)
    w, x, y, z = value
    return np.asarray(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z + y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dtype=np.float32,
    ).reshape(3, 3)


def _rotation_6d_from_quaternion_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Convert one or more WXYZ quaternions to the T2 matrix-first 6D form."""
    values = np.asarray(quaternion, dtype=np.float32)
    if values.shape[-1] != 4 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite [..., 4] WXYZ quaternion, got {values.shape}")
    flat = values.reshape(-1, 4)
    matrices = np.stack([_rotation_matrix_from_quaternion_wxyz(value) for value in flat])
    result = _rotation_6d_from_matrix(matrices)
    return result.reshape(*values.shape[:-1], 6)


def _projected_gravity(root_matrix: np.ndarray) -> np.ndarray:
    gravity_world = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    return np.matmul(np.asarray(root_matrix, dtype=np.float32).swapaxes(-1, -2), gravity_world)


def _rotation_vector(rotation_matrix: np.ndarray) -> np.ndarray:
    """Return the logarithm map of a rotation matrix in its local frame."""
    matrix = np.asarray(rotation_matrix, dtype=np.float32)
    cosine = np.clip((np.trace(matrix, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    angle = np.arccos(cosine)
    vector = np.stack(
        (
            matrix[..., 2, 1] - matrix[..., 1, 2],
            matrix[..., 0, 2] - matrix[..., 2, 0],
            matrix[..., 1, 0] - matrix[..., 0, 1],
        ),
        axis=-1,
    )
    sin_angle = np.sin(angle)
    scale = np.where(
        angle < 1.0e-4,
        0.5 + angle * angle / 12.0,
        angle / (2.0 * np.maximum(sin_angle, 1.0e-6)),
    )
    return vector * scale[..., None]


def _base_ang_vel_from_orientations(
    previous_root_matrix: np.ndarray, current_root_matrix: np.ndarray, dt: float = 1.0 / 50.0
) -> np.ndarray:
    previous = np.asarray(previous_root_matrix, dtype=np.float32)
    current = np.asarray(current_root_matrix, dtype=np.float32)
    relative = np.matmul(previous.swapaxes(-1, -2), current)
    return (_rotation_vector(relative) / float(dt)).astype(np.float32)


def _prepare_t2_observation(policy: Any, prompt: str) -> dict[str, dict[str, Any]]:
    """Build a physically valid standing T2 observation without a fake video stream."""
    modality_configs = policy.get_modality_config()
    embodiment = policy.embodiment_tag.value
    statistics = getattr(policy.processor, "statistics", {})
    if not statistics:
        processor = getattr(policy.processor, "state_action_processor", None)
        statistics = getattr(processor, "statistics", {})
    try:
        state_statistics = statistics[embodiment]["state"]
    except KeyError as exc:
        raise ValueError(
            f"Checkpoint statistics do not contain state dimensions for {embodiment!r}"
        ) from exc

    standing_state = {
        "projected_gravity": np.asarray([0.0, 0.0, -1.0], dtype=np.float32),
        "base_ang_vel": np.zeros(3, dtype=np.float32),
        # Training stores position relative to DEFAULT_JOINT_POS in policy order.
        "joint_pos": np.zeros(31, dtype=np.float32),
        "joint_vel": np.zeros(31, dtype=np.float32),
        # The training parquet stores this compatibility field as constant zero.
        # It carries no rollout or controller-feedback semantics for this checkpoint.
        "last_action": np.zeros(31, dtype=np.float32),
        # First two columns of the identity rotation in row-major layout.
        "root_orientation_6d": np.asarray([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    observation: dict[str, dict[str, Any]] = {"state": {}, "language": {}}
    state_horizon = len(modality_configs["state"].delta_indices)
    for key in modality_configs["state"].modality_keys:
        try:
            stats = state_statistics[key]
        except KeyError as exc:
            raise ValueError(f"Checkpoint statistics are missing state key {key!r}") from exc
        if key not in standing_state:
            raise ValueError(f"No standing-state initializer for required key {key!r}")
        flat = standing_state[key]
        expected_dim = len(stats.get("mean", []))
        if flat.size != expected_dim:
            raise ValueError(
                f"Standing-state key {key!r} has {flat.size} values; checkpoint expects {expected_dim}"
            )
        observation["state"][key] = np.broadcast_to(flat, (1, state_horizon, flat.size)).copy()
    language_horizon = len(modality_configs["language"].delta_indices)
    for key in modality_configs["language"].modality_keys:
        observation["language"][key] = [[prompt] * language_horizon]
    policy.check_observation(observation)
    return observation


class T2ControllerProcess:
    """Run the persisted EQD ONNX controller in its own compatible venv."""

    def __init__(
        self,
        controller_path: Path,
        python_path: Path,
        mjcf_path: Path,
        actuator_delay_mode: str = "none",
        native_window: bool = True,
    ) -> None:
        if actuator_delay_mode not in ACTUATOR_DELAY_MODES:
            raise ValueError(
                f"actuator_delay_mode must be one of {ACTUATOR_DELAY_MODES}, "
                f"got {actuator_delay_mode!r}"
            )
        self.controller_path = controller_path.expanduser().resolve()
        self.python_path = python_path.expanduser()
        self.mjcf_path = mjcf_path.expanduser().resolve()
        self.actuator_delay_mode = actuator_delay_mode
        self.native_window = bool(native_window)
        self.image_mime = "image/jpeg"
        self.process: subprocess.Popen[str] | None = None
        self.error: str | None = None
        if not self.controller_path.is_file():
            self.error = f"Controller ONNX does not exist: {self.controller_path}"
            return
        if not self.python_path.is_file():
            self.error = f"Controller Python does not exist: {self.python_path}"
            return
        if not self.mjcf_path.is_file():
            self.error = f"Controller MJCF does not exist: {self.mjcf_path}"
            return
        try:
            self.process = subprocess.Popen(
                [
                    str(self.python_path),
                    str(WEB_ROOT / "controller_worker.py"),
                    "--controller-onnx",
                    str(self.controller_path),
                    "--mjcf-path",
                    str(self.mjcf_path),
                    "--actuator-delay-mode",
                    self.actuator_delay_mode,
                    *(["--native-window"] if self.native_window else []),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            assert self.process.stdout is not None
            ready_line = self.process.stdout.readline()
            if not ready_line:
                stderr = self.process.stderr.read() if self.process.stderr is not None else ""
                raise RuntimeError(
                    f"Controller worker exited before ready (code={self.process.poll()}): "
                    f"{stderr[-2000:]}"
                )
            ready = json.loads(ready_line)
            if ready.get("status") != "ready":
                raise RuntimeError(ready.get("error", "Controller worker did not become ready"))
            self.providers = ready.get("providers", [])
            self.simulator = ready.get("simulator", "unknown")
            self.simulator_substeps = ready.get("simulator_substeps")
            self.actuator_delay_mode = ready.get("actuator_delay_mode", self.actuator_delay_mode)
            self.actuator_delay_lags = ready.get("actuator_delay_lags", [])
            self.actuator_delay_ticks = ready.get("actuator_delay_ticks", [])
            self.control_contract = ready.get("control_contract")
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.close()

    @property
    def available(self) -> bool:
        return self.process is not None and self.process.poll() is None and self.error is None

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError(self.error or "Controller worker is unavailable")
        assert self.process is not None
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Controller worker exited (code={self.process.poll()})")
        result = json.loads(line)
        if result.get("status") != "ok":
            raise RuntimeError(result.get("error", "Controller worker request failed"))
        return result

    def reset(self, root_quat_wxyz: np.ndarray) -> None:
        self._request(
            {
                "command": "reset",
                "root_quat_wxyz": np.asarray(root_quat_wxyz, dtype=np.float32).reshape(4).tolist(),
            }
        )

    def infer(
        self,
        *,
        reference_joint_pos_policy: np.ndarray,
        reference_joint_vel_policy: np.ndarray,
        reference_root_orientation_6d: np.ndarray,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        joint_pos_control: np.ndarray,
        joint_vel_control: np.ndarray,
        root_quat_wxyz: np.ndarray,
    ) -> dict[str, Any]:
        result = self._request(
            {
                "command": "infer",
                "reference_joint_pos_policy": np.asarray(
                    reference_joint_pos_policy, dtype=np.float32
                )
                .reshape(10, 31)
                .tolist(),
                "reference_joint_vel_policy": np.asarray(
                    reference_joint_vel_policy, dtype=np.float32
                )
                .reshape(10, 31)
                .tolist(),
                "reference_root_orientation_6d": np.asarray(
                    reference_root_orientation_6d, dtype=np.float32
                )
                .reshape(10, 6)
                .tolist(),
                "projected_gravity": np.asarray(projected_gravity, dtype=np.float32)
                .reshape(3)
                .tolist(),
                "base_ang_vel": np.asarray(base_ang_vel, dtype=np.float32).reshape(3).tolist(),
                "joint_pos_control": np.asarray(joint_pos_control, dtype=np.float32)
                .reshape(31)
                .tolist(),
                "joint_vel_control": np.asarray(joint_vel_control, dtype=np.float32)
                .reshape(31)
                .tolist(),
                "root_quat_wxyz": np.asarray(root_quat_wxyz, dtype=np.float32).reshape(4).tolist(),
            }
        )
        converted = {
            key: np.asarray(result[key], dtype=np.float32)
            for key in (
                "absolute_joint_target_control",
                "residual_action_policy",
                "simulation_joint_pos_control",
                "simulation_joint_vel_control",
                "simulation_root_quat_wxyz",
                "simulation_projected_gravity",
                "simulation_base_ang_vel",
                "simulation_root_position",
                "simulation_qpos",
                "simulation_qvel",
            )
        }
        converted["simulation_fallen"] = bool(result.get("simulation_fallen", False))
        converted["simulation_time"] = float(result["simulation_time"])
        converted["simulation_contact_count"] = int(result["simulation_contact_count"])
        return converted

    def close(self) -> None:
        process, self.process = self.process, None
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except Exception:
                pass
            try:
                process.terminate()
                process.wait(timeout=2)
            except Exception:
                process.kill()


@dataclass
class RuntimeState:
    status: str = "starting"
    error: str | None = None
    prompt: str = "Stand naturally and wave with both hands."
    seed: int = 42
    denoising_steps: int = 4
    trajectory: dict[str, np.ndarray] | None = None
    cursor: int = 0
    generation_count: int = 0
    inference_count: int = 0
    replan_interval_frames: int = PLAYBACK_STEP_FRAMES
    inference_schedule: str = DEFAULT_INFERENCE_SCHEDULE
    execution_frame: int = 0
    chunk_start_execution_frame: int = 0
    rtc_overlap_frames: int = DEFAULT_RTC_OVERLAP_FRAMES
    rtc_frozen_frames: int = DEFAULT_RTC_FROZEN_FRAMES
    rtc_ramp_rate: float = DEFAULT_RTC_RAMP_RATE
    rtc_plan_ready: bool = False
    last_replan_cursor: int = 0
    simulate: bool = True
    kinematic_root_position: np.ndarray | None = None
    controller_joint_pos: np.ndarray | None = None
    controller_residual: np.ndarray | None = None
    simulation_joint_pos: np.ndarray | None = None
    simulation_root_orientation_6d: np.ndarray | None = None
    simulation_root_position: np.ndarray | None = None
    simulation_qpos: np.ndarray | None = None
    simulation_qvel: np.ndarray | None = None
    simulation_time: float = 0.0
    simulation_contact_count: int = 0
    simulation_fallen: bool = False
    last_latency_ms: float | None = None
    playing: bool = False
    replan_pending: bool = False
    replan_start_cursor: int | None = None
    replan_start_execution_frame: int | None = None
    replan_latency_frames: int = 0
    replan_error: str | None = None
    trajectory_revision: int = 0
    control_tick_count: int = 0
    control_deadline_misses: int = 0
    control_rate_hz: float = 0.0
    control_error: str | None = None


@dataclass
class RTCReadyPlan:
    """An RTC prediction buffered until its absolute overlap switch time."""

    trajectory: dict[str, np.ndarray]
    normalized_action: np.ndarray
    chunk_start_execution_frame: int
    source_revision: int
    inference_start_execution_frame: int
    latency_ms: float


class T2MotionRuntime:
    """Thread-safe model runtime with receding-horizon MuJoCo execution."""

    def __init__(
        self,
        model_path: Path,
        device: str,
        *,
        mjcf_path: Path = DEFAULT_MJCF_PATH,
        controller_onnx: Path | None = DEFAULT_CONTROLLER_ONNX,
        controller_python: Path = DEFAULT_CONTROLLER_PYTHON,
        gr00t_state_source: str = "mujoco",
        gr00t_velocity_source: str = "direct",
        clip_action_output: bool = True,
        action_smoothing_sigma: float = DEFAULT_ACTION_SMOOTHING_SIGMA,
        action_smoothing_mode: str = DEFAULT_ACTION_SMOOTHING_MODE,
        action_smoothing_lambda: float = DEFAULT_ACTION_SMOOTHING_LAMBDA,
        actuator_delay_mode: str = "none",
        robot_control_url: str = DEFAULT_ROBOT_CONTROL_URL,
        native_mujoco_window: bool = True,
        eager: bool = True,
    ) -> None:
        self.model_path = model_path.expanduser().resolve()
        self.device = device
        self.policy: Any = None
        self.observation: dict[str, dict[str, Any]] | None = None
        # The 400k model uses the original 105D/68D contract.  Later Bones
        # checkpoints declare an explicit six-frame 71D state and a 71D action
        # (the extra root-position group is not sent to the EQD controller).
        self.action_dims = dict(ACTION_DIMS)
        self.action_horizon = ACTION_HORIZON
        self.state_horizon = 1
        self.state_delta_indices: tuple[int, ...] = (0,)
        self.state_history_rows: dict[str, np.ndarray] | None = None
        self.state_history_sample_indices: np.ndarray | None = None
        self.state_contract_dim = 105
        self.mjcf_path = mjcf_path.expanduser().resolve()
        self.controller = (
            T2ControllerProcess(
                controller_onnx,
                controller_python,
                mjcf_path,
                actuator_delay_mode,
                native_mujoco_window,
            )
            if controller_onnx is not None
            else None
        )
        self.controller_onnx = (
            controller_onnx.expanduser().resolve() if controller_onnx is not None else None
        )
        self.controller_python = controller_python.expanduser()
        self.actuator_delay_mode = actuator_delay_mode
        if gr00t_state_source not in {"mujoco", "reference"}:
            raise ValueError("gr00t_state_source must be 'mujoco' or 'reference'")
        if gr00t_velocity_source not in GR00T_VELOCITY_SOURCES:
            raise ValueError(f"gr00t_velocity_source must be one of {GR00T_VELOCITY_SOURCES}")
        # The controller-disabled preview has no plant state to feed back.
        self.gr00t_state_source = "reference" if controller_onnx is None else gr00t_state_source
        self.gr00t_velocity_source = gr00t_velocity_source
        self.clip_action_output = bool(clip_action_output)
        self.action_smoothing_sigma = float(action_smoothing_sigma)
        if self.action_smoothing_sigma < 0.0:
            raise ValueError("action_smoothing_sigma must be non-negative")
        if action_smoothing_mode not in ACTION_SMOOTHING_MODES:
            raise ValueError(f"action_smoothing_mode must be one of {ACTION_SMOOTHING_MODES}")
        self.action_smoothing_mode = action_smoothing_mode
        self.action_smoothing_lambda = float(action_smoothing_lambda)
        if not np.isfinite(self.action_smoothing_lambda) or self.action_smoothing_lambda < 0.0:
            raise ValueError("action_smoothing_lambda must be finite and non-negative")
        self._controller_joint_pos_control = DEFAULT_JOINT_POS_CONTROL.copy()
        self._controller_joint_vel_control = np.zeros(31, dtype=np.float32)
        self._controller_diff_joint_vel_control = np.zeros(31, dtype=np.float32)
        self._controller_root_quat_wxyz = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._controller_projected_gravity = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        self._controller_base_ang_vel = np.zeros(3, dtype=np.float32)
        self._controller_diff_base_ang_vel = np.zeros(3, dtype=np.float32)
        self._controller_sim_joint_pos_policy: np.ndarray | None = None
        self._controller_sim_root_orientation_6d: np.ndarray | None = None
        self._controller_sim_root_position: np.ndarray | None = None
        self._controller_sim_fallen = False
        self._executed_action_history: list[dict[str, np.ndarray]] = []
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._ready = threading.Event()
        self._play_event = threading.Event()
        self._stop_event = threading.Event()
        self._planner_thread: threading.Thread | None = None
        self._planner_request_id = 0
        self._rollout_id = 0
        self._queued_replan = False
        self._queued_replan_seed: int | None = None
        self._normalized_trajectory: np.ndarray | None = None
        self._rtc_ready_plan: RTCReadyPlan | None = None
        self.robot_control_url = ""
        self.robot_bridge: RobotBridgeClient | None = None
        self._robot_bridge_status: dict[str, Any] | None = None
        self._robot_bridge_status_time = 0.0
        self._control_rate_started = time.perf_counter()
        self.state = RuntimeState()
        self.set_robot_control_url(robot_control_url)
        self._control_thread = threading.Thread(
            target=self._control_loop,
            name="t2-control-loop",
            daemon=True,
        )
        self._control_thread.start()
        if eager:
            threading.Thread(target=self._load, name="t2-policy-loader", daemon=True).start()
        else:
            self.state.status = "idle"

    def _load(self) -> None:
        with self._load_lock:
            if self.policy is not None or self.state.status == "loading":
                return
            self.state.status = "loading"
            self.state.error = None
            try:
                if not self.model_path.is_dir():
                    raise FileNotFoundError(
                        f"Checkpoint directory does not exist: {self.model_path}"
                    )
                import os

                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
                import gr00t

                gr00t._patch_hf_local_first()
                gr00t._patch_mistral()
                from gr00t.policy.gr00t_policy import Gr00tPolicy

                self.policy = Gr00tPolicy(
                    embodiment_tag="booster_t2_motion_command",
                    model_path=str(self.model_path),
                    device=self.device,
                    strict=True,
                )
                self._configure_checkpoint_contract()
                self.policy.processor.state_action_processor.clip_action_decode = (
                    self.clip_action_output
                )
                self.observation = _prepare_t2_observation(self.policy, self.state.prompt)
                self._reset_state_history(self.observation)
                if self.controller is not None and not self.controller.available:
                    raise RuntimeError(
                        self.controller.error or "T2 controller worker failed to start"
                    )
                self._reset_controller()
                self.state.denoising_steps = int(
                    getattr(self.policy.model.action_head, "num_inference_timesteps", 4)
                )
                self.state.status = "ready"
            except Exception as exc:  # expose the exact failure in the UI/status endpoint
                self.state.status = "error"
                self.state.error = f"{type(exc).__name__}: {exc}"
            finally:
                self._ready.set()

    def _configure_checkpoint_contract(self) -> None:
        """Align runtime dimensions and history sampling with this checkpoint."""
        assert self.policy is not None
        action_config = self.policy.modality_configs["action"]
        self.action_dims = _action_dims_from_policy(self.policy)
        self.action_horizon = len(action_config.delta_indices)
        if self.action_horizon < 1:
            raise ValueError("T2 checkpoint declares an empty action horizon")

        state_config = self.policy.modality_configs["state"]
        self.state_horizon = len(state_config.delta_indices)
        self.state_delta_indices = tuple(int(value) for value in state_config.delta_indices)
        if self.state_horizon != len(self.state_delta_indices):
            raise ValueError("T2 state history metadata is inconsistent")
        statistics = getattr(self.policy.processor, "statistics", {})
        if not statistics:
            processor = getattr(self.policy.processor, "state_action_processor", None)
            statistics = getattr(processor, "statistics", {})
        state_statistics = statistics[self.policy.embodiment_tag.value]["state"]
        self.state_contract_dim = sum(
            len(state_statistics[key]["mean"]) for key in state_config.modality_keys
        )
        if self.state_horizon > 1:
            minimum = min(self.state_delta_indices)
            maximum = max(self.state_delta_indices)
            if minimum >= maximum:
                raise ValueError(
                    "Multi-frame T2 state history must contain distinct ordered offsets"
                )
            self.state_history_sample_indices = np.asarray(
                [offset - minimum for offset in self.state_delta_indices], dtype=np.int64
            )
        else:
            self.state_history_sample_indices = None

    def _reset_state_history(self, observation: dict[str, dict[str, Any]] | None = None) -> None:
        """Reset the optional 51-frame history used by Bones checkpoints."""
        if self.state_horizon <= 1:
            self.state_history_rows = None
            return
        if observation is None or self.state_history_sample_indices is None:
            raise ValueError("Cannot initialize T2 state history without an observation")
        history_length = int(self.state_history_sample_indices.max()) + 1
        self.state_history_rows = {
            key: np.broadcast_to(
                np.asarray(observation["state"][key][0, -1], dtype=np.float32),
                (history_length, observation["state"][key].shape[-1]),
            ).copy()
            for key in self.policy.modality_configs["state"].modality_keys
        }

    def wait_ready(self, timeout: float = 900.0) -> None:
        if self.policy is None and self.state.status in {"idle", "starting"}:
            self._load()
        if not self._ready.wait(timeout):
            raise TimeoutError("Timed out waiting for the T2 checkpoint to load")
        if self.state.status != "ready" or self.policy is None:
            raise RuntimeError(self.state.error or "T2 policy failed to load")

    def close(self) -> None:
        with self._lock:
            self._invalidate_async_work_locked()
            self._stop_event.set()
            self._play_event.set()
        if self._control_thread.is_alive():
            self._control_thread.join(timeout=2.0)

    def set_robot_control_url(self, base_url: str | None) -> dict[str, Any]:
        """Configure the optional server-side connection to the robot bridge."""
        client = RobotBridgeClient("" if base_url is None else str(base_url))
        with self._lock:
            self.robot_bridge = client if client.configured else None
            self.robot_control_url = client.base_url
            self._robot_bridge_status = None
            self._robot_bridge_status_time = 0.0
        return self.robot_bridge_status(refresh=True)

    def robot_bridge_status(self, *, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            client = self.robot_bridge
            cached = self._robot_bridge_status
            cache_age = time.monotonic() - self._robot_bridge_status_time
        if client is None:
            return {
                "configured": False,
                "connected": False,
                "url": "",
                "status": None,
            }
        if not refresh and cached is not None and cache_age < 1.0:
            return {"configured": True, "connected": True, "url": client.base_url, "status": cached}
        try:
            status = client.status()
        except Exception as exc:
            return {
                "configured": True,
                "connected": False,
                "url": client.base_url,
                "status": None,
                "error": str(exc),
            }
        with self._lock:
            self._robot_bridge_status = status
            self._robot_bridge_status_time = time.monotonic()
        return {"configured": True, "connected": True, "url": client.base_url, "status": status}

    def robot_bridge_prediction(self) -> dict[str, Any]:
        """Read the latest robot-side GR00T state/reference without sending commands."""

        with self._lock:
            client = self.robot_bridge
        if client is None:
            return {
                "configured": False,
                "connected": False,
                "url": "",
                "prediction": None,
            }
        try:
            prediction = client.prediction()
        except Exception as exc:
            return {
                "configured": True,
                "connected": False,
                "url": client.base_url,
                "prediction": None,
                "error": str(exc),
            }
        with self._lock:
            return {
                "configured": True,
                "connected": True,
                "url": client.base_url,
                "prediction": prediction,
            }

    def robot_command(self, command: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            client = self.robot_bridge
        if client is None:
            raise RuntimeError("Configure a robot bridge URL first")
        result = client.request(command, payload)
        with self._lock:
            self._robot_bridge_status = result
            self._robot_bridge_status_time = time.monotonic()
        return {
            "configured": True,
            "connected": True,
            "url": client.base_url,
            "status": result,
        }

    def _invalidate_async_work_locked(self) -> None:
        """Stop execution and make every in-flight planner result stale."""
        self.state.playing = False
        self._play_event.clear()
        self._rollout_id += 1
        self._planner_request_id += 1
        self._queued_replan = False
        self._queued_replan_seed = None
        self.state.replan_pending = False
        self.state.replan_start_cursor = None
        self.state.replan_start_execution_frame = None
        self._clear_rtc_ready_plan_locked()

    def _clear_rtc_ready_plan_locked(self) -> None:
        self._rtc_ready_plan = None
        self.state.rtc_plan_ready = False

    def _validate_inference_schedule_locked(
        self,
        inference_schedule: str,
        overlap_frames: int,
        frozen_frames: int,
        ramp_rate: float,
    ) -> tuple[str, int, int, float]:
        schedule = str(inference_schedule)
        if schedule not in INFERENCE_SCHEDULES:
            raise ValueError(
                f"inference_schedule must be one of {INFERENCE_SCHEDULES}, got {schedule!r}"
            )
        horizon = int(getattr(self, "action_horizon", ACTION_HORIZON))
        overlap = int(overlap_frames)
        frozen = int(frozen_frames)
        ramp = float(ramp_rate)
        if schedule == "realtime_chunking":
            if not 0 <= frozen < overlap < horizon:
                raise ValueError(
                    "RTC requires 0 <= rtc_frozen_frames < rtc_overlap_frames "
                    f"< action horizon ({horizon})"
                )
            if not np.isfinite(ramp) or ramp <= 0.0:
                raise ValueError("rtc_ramp_rate must be a finite positive number")
        return schedule, overlap, frozen, ramp

    def _reset_controller(self, *, reset_worker: bool = True) -> None:
        self._controller_joint_pos_control = DEFAULT_JOINT_POS_CONTROL.copy()
        self._controller_joint_vel_control = np.zeros(31, dtype=np.float32)
        self._controller_diff_joint_vel_control = np.zeros(31, dtype=np.float32)
        self._controller_root_quat_wxyz = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._controller_projected_gravity = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        self._controller_base_ang_vel = np.zeros(3, dtype=np.float32)
        self._controller_diff_base_ang_vel = np.zeros(3, dtype=np.float32)
        self._controller_sim_joint_pos_policy = None
        self._controller_sim_root_orientation_6d = None
        self._controller_sim_root_position = None
        self._controller_sim_fallen = False
        self._executed_action_history.clear()
        if self.controller is not None and reset_worker:
            if not self.controller.available:
                raise RuntimeError(self.controller.error or "T2 controller worker is unavailable")
            self.controller.reset(self._controller_root_quat_wxyz)
        self.state.controller_joint_pos = None
        self.state.controller_residual = None
        self.state.kinematic_root_position = None
        self.state.simulation_joint_pos = None
        self.state.simulation_root_orientation_6d = None
        self.state.simulation_root_position = None
        self.state.simulation_qpos = None
        self.state.simulation_qvel = None
        self.state.simulation_time = 0.0
        self.state.simulation_contact_count = 0
        self.state.simulation_fallen = False

    def _resize_controller_buffers(self, horizon: int, prefix_horizon: int = 0) -> None:
        if self.controller is None or not getattr(self.state, "simulate", True):
            self.state.controller_joint_pos = None
            self.state.controller_residual = None
            self.state.simulation_joint_pos = None
            self.state.simulation_root_orientation_6d = None
            self.state.simulation_root_position = None
            self.state.simulation_qpos = None
            self.state.simulation_qvel = None
            return
        old_joint_pos = self.state.controller_joint_pos
        old_residual = self.state.controller_residual
        old_simulation_joint_pos = self.state.simulation_joint_pos
        joint_pos = np.full((1, horizon, 31), np.nan, dtype=np.float32)
        residual = np.full((1, horizon, 31), np.nan, dtype=np.float32)
        simulation_joint_pos = np.full((1, horizon, 31), np.nan, dtype=np.float32)
        if old_joint_pos is not None and old_residual is not None:
            copy_horizon = min(prefix_horizon, old_joint_pos.shape[1], horizon)
            joint_pos[:, :copy_horizon] = old_joint_pos[:, :copy_horizon]
            residual[:, :copy_horizon] = old_residual[:, :copy_horizon]
            if old_simulation_joint_pos is not None:
                simulation_joint_pos[:, :copy_horizon] = old_simulation_joint_pos[:, :copy_horizon]
        self.state.controller_joint_pos = joint_pos
        self.state.controller_residual = residual
        self.state.simulation_joint_pos = simulation_joint_pos

    def _start_kinematic_root_trajectory(self, trajectory: dict[str, np.ndarray]) -> None:
        if "motion_root_position" not in trajectory:
            raise ValueError(
                "Kinematic rollout requires a checkpoint with motion_root_position output"
            )
        initial_orientation = self.observation["state"]["root_orientation_6d"][0, -1]
        self.state.kinematic_root_position = _world_root_positions(
            trajectory["motion_root_position"],
            DEFAULT_KINEMATIC_ROOT_POSITION,
            initial_orientation,
        )

    def _append_kinematic_root_chunk(
        self,
        old_trajectory: dict[str, np.ndarray],
        next_chunk: dict[str, np.ndarray],
        current_frame: int,
    ) -> None:
        if self.state.kinematic_root_position is None:
            raise RuntimeError("Kinematic root trajectory is unavailable")
        if "motion_root_position" not in next_chunk:
            raise ValueError(
                "Kinematic rollout requires a checkpoint with motion_root_position output"
            )
        anchor_position = self.state.kinematic_root_position[0, current_frame]
        anchor_orientation = old_trajectory["motion_root_orientation_6d"][0, current_frame]
        next_world = _world_root_positions(
            next_chunk["motion_root_position"], anchor_position, anchor_orientation
        )
        self.state.kinematic_root_position = np.concatenate(
            (
                self.state.kinematic_root_position[:, : current_frame + 1],
                next_world[:, 1:],
            ),
            axis=1,
        )

    def _record_executed_action_frame(self, trajectory: dict[str, np.ndarray], frame: int) -> None:
        """Keep a bounded history of states that have actually been executed."""
        action_dims = getattr(self, "action_dims", ACTION_DIMS)
        values: dict[str, np.ndarray] = {}
        if getattr(self.state, "simulate", True):
            joint_pos = getattr(self, "_controller_sim_joint_pos_policy", None)
            if joint_pos is None:
                control_pos = getattr(self, "_controller_joint_pos_control", None)
                joint_pos = (
                    trajectory["motion_joint_pos"][0, frame]
                    if control_pos is None
                    else control_pos[CONTROL_TO_POLICY]
                )
            control_vel = getattr(self, "_controller_joint_vel_control", None)
            joint_vel = (
                _motion_joint_velocity(trajectory)[0, frame]
                if control_vel is None
                else control_vel[CONTROL_TO_POLICY]
            )
            root_orientation = getattr(self, "_controller_sim_root_orientation_6d", None)
            if root_orientation is None:
                root_orientation = trajectory["motion_root_orientation_6d"][0, frame]
            values.update(
                {
                    "motion_joint_pos": np.asarray(joint_pos, dtype=np.float32).copy(),
                    "motion_joint_vel": np.asarray(joint_vel, dtype=np.float32).copy(),
                    "motion_root_orientation_6d": np.asarray(
                        root_orientation, dtype=np.float32
                    ).copy(),
                }
            )
        else:
            for key in action_dims:
                values[key] = np.asarray(trajectory[key][0, frame], dtype=np.float32).copy()
        if "motion_root_position" in action_dims:
            # The EQD controller does not consume root position; retain the
            # trajectory representation so its coordinate frame stays stable.
            values["motion_root_position"] = np.asarray(
                trajectory["motion_root_position"][0, frame], dtype=np.float32
            ).copy()
        history = getattr(self, "_executed_action_history", None)
        if history is None:
            history = []
            self._executed_action_history = history
        history.append(values)
        max_history = max(32, int(np.ceil(3.0 * DEFAULT_ACTION_SMOOTHING_SIGMA)) * 4)
        del history[:-max_history]

    def _execute_controller_frame(self, frame: int, *, render: bool = False) -> None:
        """Run EQD and advance the persistent MuJoCo plant by one 50 Hz frame."""
        del render
        if not getattr(self.state, "simulate", True):
            if self.state.trajectory is None:
                raise ValueError("Generate a motion chunk before kinematic playback")
            if getattr(self, "state_horizon", 1) > 1:
                self._record_state_history(
                    self._state_values_from_trajectory_frame(self.state.trajectory, frame)
                )
            self._record_executed_action_frame(self.state.trajectory, frame)
            return
        if self.controller is None:
            if self.state.trajectory is not None and getattr(self, "state_horizon", 1) > 1:
                self._record_state_history(
                    self._state_values_from_trajectory_frame(self.state.trajectory, frame)
                )
            if self.state.trajectory is not None:
                self._record_executed_action_frame(self.state.trajectory, frame)
            return
        if self.state.trajectory is None:
            raise ValueError("Generate a motion chunk before running the controller")
        if not self.controller.available:
            raise RuntimeError(self.controller.error or "T2 controller worker is unavailable")
        trajectory = self.state.trajectory
        horizon = trajectory["motion_joint_pos"].shape[1]
        if not 0 <= frame < horizon:
            raise ValueError(f"Controller frame {frame} is outside trajectory horizon {horizon}")
        if (
            self.state.controller_joint_pos is None
            or self.state.controller_joint_pos.shape[1] != horizon
        ):
            self._resize_controller_buffers(horizon, prefix_horizon=frame)
        root_matrices = _rotation_matrix_from_6d(trajectory["motion_root_orientation_6d"][0])
        window = np.minimum(frame + np.arange(10), horizon - 1)
        previous_sim_joint_pos = self._controller_joint_pos_control.copy()
        previous_sim_root_matrix = _rotation_matrix_from_quaternion_wxyz(
            self._controller_root_quat_wxyz
        )
        output = self.controller.infer(
            reference_joint_pos_policy=trajectory["motion_joint_pos"][0, window],
            reference_joint_vel_policy=_motion_joint_velocity(trajectory)[0, window],
            reference_root_orientation_6d=trajectory["motion_root_orientation_6d"][0, window],
            projected_gravity=self._controller_projected_gravity,
            base_ang_vel=self._controller_base_ang_vel,
            joint_pos_control=self._controller_joint_pos_control,
            joint_vel_control=self._controller_joint_vel_control,
            root_quat_wxyz=self._controller_root_quat_wxyz,
        )
        target_control = np.asarray(output["absolute_joint_target_control"], dtype=np.float32)
        residual_policy = np.asarray(output["residual_action_policy"], dtype=np.float32)
        if target_control.shape != (31,) or residual_policy.shape != (31,):
            raise ValueError(
                f"Controller returned target={target_control.shape}, residual={residual_policy.shape}"
            )
        target_policy = target_control[CONTROL_TO_POLICY]
        assert self.state.controller_joint_pos is not None
        assert self.state.controller_residual is not None
        self.state.controller_joint_pos[0, frame] = target_policy
        self.state.controller_residual[0, frame] = residual_policy

        simulation_joint_pos = output.get("simulation_joint_pos_control")
        if simulation_joint_pos is not None:
            self._controller_joint_pos_control = np.asarray(
                simulation_joint_pos, dtype=np.float32
            ).reshape(31)
            self._controller_joint_vel_control = np.asarray(
                output["simulation_joint_vel_control"], dtype=np.float32
            ).reshape(31)
            self._controller_root_quat_wxyz = np.asarray(
                output["simulation_root_quat_wxyz"], dtype=np.float32
            ).reshape(4)
            self._controller_projected_gravity = np.asarray(
                output["simulation_projected_gravity"], dtype=np.float32
            ).reshape(3)
            self._controller_base_ang_vel = np.asarray(
                output["simulation_base_ang_vel"], dtype=np.float32
            ).reshape(3)
            self._controller_diff_joint_vel_control = (
                (self._controller_joint_pos_control - previous_sim_joint_pos) * PLAYBACK_RATE_HZ
            ).astype(np.float32)
            current_sim_root_matrix = _rotation_matrix_from_quaternion_wxyz(
                self._controller_root_quat_wxyz
            )
            self._controller_diff_base_ang_vel = _base_ang_vel_from_orientations(
                previous_sim_root_matrix, current_sim_root_matrix
            )
            self._controller_sim_joint_pos_policy = self._controller_joint_pos_control[
                CONTROL_TO_POLICY
            ].copy()
            self._controller_sim_root_orientation_6d = _rotation_6d_from_matrix(
                _rotation_matrix_from_quaternion_wxyz(self._controller_root_quat_wxyz)
            )
            self._controller_sim_root_position = np.asarray(
                output["simulation_root_position"], dtype=np.float32
            ).reshape(3)
            self._controller_sim_fallen = bool(output.get("simulation_fallen", False))
            self.state.simulation_qpos = np.asarray(
                output["simulation_qpos"], dtype=np.float32
            ).reshape(38)
            self.state.simulation_qvel = np.asarray(
                output["simulation_qvel"], dtype=np.float32
            ).reshape(37)
            self.state.simulation_time = float(output["simulation_time"])
            self.state.simulation_contact_count = int(output["simulation_contact_count"])
            if self.state.simulation_joint_pos is None:
                self.state.simulation_joint_pos = np.full(
                    (1, horizon, 31), np.nan, dtype=np.float32
                )
            self.state.simulation_joint_pos[0, frame] = self._controller_sim_joint_pos_policy
        else:
            # Backward-compatible kinematic fallback for injected test controllers.
            previous_target = self._controller_joint_pos_control
            self._controller_joint_pos_control = target_control
            self._controller_joint_vel_control = (
                (target_control - previous_target) * PLAYBACK_RATE_HZ
            ).astype(np.float32)
            current_root = root_matrices[frame]
            self._controller_root_quat_wxyz = _quaternion_wxyz_from_matrix(current_root)
            self._controller_projected_gravity = _projected_gravity(current_root).astype(np.float32)
            if frame > 0:
                self._controller_base_ang_vel = _base_ang_vel_from_orientations(
                    root_matrices[frame - 1], current_root
                )
            else:
                self._controller_base_ang_vel = np.zeros(3, dtype=np.float32)
        simulation_root_orientation = getattr(self, "_controller_sim_root_orientation_6d", None)
        simulation_root_position = getattr(self, "_controller_sim_root_position", None)
        self.state.simulation_root_orientation_6d = (
            None if simulation_root_orientation is None else simulation_root_orientation.copy()
        )
        self.state.simulation_root_position = (
            None if simulation_root_position is None else simulation_root_position.copy()
        )
        self.state.simulation_fallen = getattr(self, "_controller_sim_fallen", False)
        self._record_executed_action_frame(trajectory, frame)
        if getattr(self, "state_horizon", 1) > 1:
            if getattr(self, "gr00t_state_source", "reference") == "mujoco":
                state_values = self._state_values_from_mujoco()
            else:
                state_values = self._state_values_from_trajectory_frame(trajectory, frame)
            self._record_state_history(state_values)

    def _canonicalize_action(self, actions: dict[str, Any]) -> dict[str, np.ndarray]:
        """Keep predicted root orientation usable as the next kinematic state."""
        action_dims = getattr(self, "action_dims", ACTION_DIMS)
        result = {key: np.asarray(actions[key], dtype=np.float32).copy() for key in action_dims}
        root = _rotation_matrix_from_6d(result["motion_root_orientation_6d"])
        result["motion_root_orientation_6d"] = _rotation_6d_from_matrix(root)
        return result

    def _smoothing_history_for_frame(
        self, trajectory: dict[str, np.ndarray] | None, frame: int | None
    ) -> dict[str, np.ndarray] | None:
        """Return actual executed state history for a chunk boundary, if available."""
        sigma = float(getattr(self, "action_smoothing_sigma", 0.0))
        history = getattr(self, "_executed_action_history", None)
        if sigma <= 0.0 or not history:
            return None
        radius = max(1, int(np.ceil(3.0 * sigma)))
        rows = history[-radius:]
        keys = getattr(self, "action_dims", ACTION_DIMS)
        return {
            key: np.stack([row[key] for row in rows], axis=0)[None].astype(np.float32)
            for key in keys
        }

    def _infer_chunk(self, *, seed: int | None = None) -> dict[str, np.ndarray]:
        assert self.policy is not None and self.observation is not None
        smoothing_history = self._smoothing_history_for_frame(
            getattr(self.state, "trajectory", None), getattr(self.state, "cursor", None)
        )
        result, latency_ms, normalized_action = self._infer_observation(
            self.observation,
            denoising_steps=self.state.denoising_steps,
            seed=seed,
            return_normalized_action=(
                getattr(self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE)
                == "realtime_chunking"
            ),
            smoothing_history=smoothing_history,
        )
        self.state.last_latency_ms = latency_ms
        self.state.inference_count += 1
        self._normalized_trajectory = normalized_action
        return result

    def _infer_observation(
        self,
        observation: dict[str, dict[str, Any]],
        *,
        denoising_steps: int,
        seed: int | None = None,
        rtc_previous_normalized_action: np.ndarray | None = None,
        rtc_overlap_frames: int | None = None,
        rtc_frozen_frames: int | None = None,
        rtc_ramp_rate: float | None = None,
        return_normalized_action: bool = False,
        smoothing_history: dict[str, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], float, np.ndarray | None]:
        assert self.policy is not None
        started = time.perf_counter()
        with self._inference_lock:
            self.policy.model.action_head.num_inference_timesteps = int(denoising_steps)
            if seed is not None:
                _seed_everything(seed)
            options: dict[str, Any] | None = None
            if return_normalized_action:
                options = {"return_normalized_action": True}
            if rtc_previous_normalized_action is not None:
                if rtc_overlap_frames is None or rtc_frozen_frames is None or rtc_ramp_rate is None:
                    raise ValueError("RTC inference requires overlap, frozen, and ramp settings")
                options = {
                    **(options or {}),
                    "rtc_previous_normalized_action": rtc_previous_normalized_action,
                    "return_normalized_action": True,
                    "action_horizon": int(self.action_horizon),
                    "rtc_overlap_steps": int(rtc_overlap_frames),
                    "rtc_frozen_steps": int(rtc_frozen_frames),
                    "rtc_ramp_rate": float(rtc_ramp_rate),
                }
            actions, info = self.policy.get_action(observation, options=options)
            self.policy.check_action(actions)
            result = self._canonicalize_action(actions)
            # Re-project after smoothing so downstream kinematics receives a
            # valid 6D rotation representation.
            result = self._canonicalize_action(
                _smooth_t2_action_chunk(
                    result,
                    getattr(self, "action_smoothing_sigma", DEFAULT_ACTION_SMOOTHING_SIGMA),
                    history=smoothing_history,
                    mode=getattr(self, "action_smoothing_mode", DEFAULT_ACTION_SMOOTHING_MODE),
                    smoothing_lambda=getattr(
                        self, "action_smoothing_lambda", DEFAULT_ACTION_SMOOTHING_LAMBDA
                    ),
                )
            )
            normalized_action = None
            if options is not None:
                normalized_action = np.asarray(info.get("normalized_action"), dtype=np.float32)
                expected_shape = (
                    1,
                    int(self.action_horizon),
                    int(self.policy.model.config.max_action_dim),
                )
                if normalized_action.shape != expected_shape:
                    raise ValueError(
                        "RTC policy did not return the expected normalized action shape "
                        f"{expected_shape}, got {normalized_action.shape}"
                    )
        return result, (time.perf_counter() - started) * 1000.0, normalized_action

    def _set_prompt(self, prompt: str) -> None:
        assert self.policy is not None and self.observation is not None
        for key in self.policy.modality_configs["language"].modality_keys:
            self.observation["language"][key] = [[prompt]]

    def _state_values_from_trajectory_frame(
        self, trajectory: dict[str, np.ndarray], frame: int
    ) -> dict[str, np.ndarray]:
        root_values = trajectory["motion_root_orientation_6d"][0]
        root_matrices = _rotation_matrix_from_6d(root_values)
        current_root = root_matrices[frame]
        if frame > 0:
            previous_root = root_matrices[frame - 1]
        else:
            assert self.observation is not None
            previous_root = _rotation_matrix_from_6d(
                self.observation["state"]["root_orientation_6d"][0, -1]
            )
        return {
            "projected_gravity": _projected_gravity(current_root),
            "base_ang_vel": _base_ang_vel_from_orientations(previous_root, current_root),
            "joint_pos": trajectory["motion_joint_pos"][0, frame] - POLICY_DEFAULT_JOINT_POS,
            "joint_vel": _motion_joint_velocity(trajectory)[0, frame],
            "last_action": np.zeros(31, dtype=np.float32),
            "root_orientation_6d": _rotation_6d_from_matrix(current_root),
        }

    def _state_values_from_mujoco(self) -> dict[str, np.ndarray]:
        if (
            self._controller_sim_joint_pos_policy is None
            or self._controller_sim_root_orientation_6d is None
        ):
            raise RuntimeError("MuJoCo state is unavailable before the first controller frame")
        velocity_source = getattr(self, "gr00t_velocity_source", "direct")
        joint_vel_control = (
            self._controller_joint_vel_control
            if velocity_source == "direct"
            else self._controller_diff_joint_vel_control
        )
        base_ang_vel = (
            self._controller_base_ang_vel
            if velocity_source == "direct"
            else self._controller_diff_base_ang_vel
        )
        return {
            "projected_gravity": self._controller_projected_gravity,
            "base_ang_vel": base_ang_vel,
            "joint_pos": self._controller_sim_joint_pos_policy - POLICY_DEFAULT_JOINT_POS,
            "joint_vel": joint_vel_control[CONTROL_TO_POLICY],
            "last_action": np.zeros(31, dtype=np.float32),
            "root_orientation_6d": self._controller_sim_root_orientation_6d,
        }

    def _record_state_history(self, state_values: dict[str, np.ndarray]) -> None:
        """Advance the multi-frame state ring buffer by one 50 Hz execution frame."""
        if getattr(self, "state_horizon", 1) <= 1:
            return
        if self.state_history_sample_indices is None:
            raise ValueError("T2 state history sampling is not configured")
        values = {
            key: np.asarray(state_values[key], dtype=np.float32).reshape(-1)
            for key in self.policy.modality_configs["state"].modality_keys
        }
        history_length = int(self.state_history_sample_indices.max()) + 1
        if self.state_history_rows is None:
            self.state_history_rows = {
                key: np.broadcast_to(value, (history_length, value.size)).copy()
                for key, value in values.items()
            }
            return
        for key, value in values.items():
            rows = self.state_history_rows[key]
            rows[:-1] = rows[1:]
            rows[-1] = value

    def _write_gr00t_state(self, state_values: dict[str, np.ndarray]) -> None:
        """Write the current state observation from the existing history buffer."""
        assert self.policy is not None and self.observation is not None
        state_horizon = len(self.policy.modality_configs["state"].delta_indices)
        values: dict[str, np.ndarray] = {}
        for key in self.policy.modality_configs["state"].modality_keys:
            if key not in state_values:
                raise ValueError(f"No T2 state value provided for required key {key!r}")
            value = np.asarray(state_values[key], dtype=np.float32).reshape(-1)
            values[key] = value

        if state_horizon > 1:
            if self.state_history_sample_indices is None:
                raise ValueError("T2 state history sampling is not configured")
            if self.state_history_rows is None:
                self._record_state_history(values)
            for key in values:
                sampled = self.state_history_rows[key][self.state_history_sample_indices]
                self.observation["state"][key] = sampled[None].copy()
        else:
            for key, value in values.items():
                self.observation["state"][key] = np.broadcast_to(
                    value, (1, state_horizon, value.size)
                ).copy()
        self.policy.check_observation(self.observation)

    def _set_state_from_trajectory_frame(
        self, trajectory: dict[str, np.ndarray], frame: int
    ) -> None:
        """Turn a predicted frame into the state expected by the next call."""
        self._write_gr00t_state(self._state_values_from_trajectory_frame(trajectory, frame))

    def _set_state_from_mujoco(self) -> None:
        """Write the latest simulated plant state into GR00T's state contract."""
        self._write_gr00t_state(self._state_values_from_mujoco())

    def _replan(self, prompt: str | None = None) -> None:
        """Replan from the currently executed predicted frame and retain its prefix."""
        assert self.state.trajectory is not None
        current_frame = self.state.cursor
        old_trajectory = self.state.trajectory
        if (
            getattr(self.state, "simulate", True)
            and getattr(self, "gr00t_state_source", "reference") == "mujoco"
        ):
            self._set_state_from_mujoco()
        else:
            self._set_state_from_trajectory_frame(old_trajectory, current_frame)
        if prompt is not None:
            self._set_prompt(prompt)
        self.state.status = "running"
        try:
            next_chunk = self._infer_chunk()
        except Exception:
            self.state.status = "ready"
            raise
        assert self.observation is not None
        anchor_orientation = self.observation["state"]["root_orientation_6d"][0, -1]
        next_chunk["motion_root_orientation_6d"] = align_root_orientation_chunk(
            next_chunk["motion_root_orientation_6d"], anchor_orientation
        )
        if not getattr(self.state, "simulate", True):
            self._append_kinematic_root_chunk(old_trajectory, next_chunk, current_frame)
        # The next chunk's frame 0 is the state used to condition that call and
        # would duplicate the current frame. Keep only its future predictions.
        self.state.trajectory = {
            key: np.concatenate(
                (old_trajectory[key][:, : current_frame + 1], next_chunk[key][:, 1:]), axis=1
            )
            for key in getattr(self, "action_dims", ACTION_DIMS)
        }
        self.state.trajectory_revision += 1
        self._resize_controller_buffers(
            self.state.trajectory["motion_joint_pos"].shape[1],
            prefix_horizon=current_frame + 1,
        )
        self.state.last_replan_cursor = current_frame
        self.state.status = "ready"

    def _prepare_replan_observation_locked(self, prompt: str) -> dict[str, dict[str, Any]]:
        assert self.state.trajectory is not None
        if (
            getattr(self.state, "simulate", True)
            and getattr(self, "gr00t_state_source", "reference") == "mujoco"
        ):
            self._set_state_from_mujoco()
        else:
            self._set_state_from_trajectory_frame(self.state.trajectory, self.state.cursor)
        self._set_prompt(prompt)
        assert self.observation is not None
        return copy.deepcopy(self.observation)

    def _rtc_previous_action_locked(self, cursor: int) -> np.ndarray:
        """Build a rolling normalized context whose tail starts at ``cursor``.

        The action head only consumes the previous action's trailing overlap.
        Rolling that tail to the latest observed cursor lets continuous RTC
        inference start from the newest state instead of waiting for a fixed
        chunk boundary.
        """
        if self._normalized_trajectory is None:
            raise RuntimeError("RTC requires the previous normalized action chunk")
        previous = self._normalized_trajectory
        horizon = int(self.action_horizon)
        overlap = int(self.state.rtc_overlap_frames)
        if previous.shape[1] != horizon:
            raise ValueError(
                f"RTC normalized action horizon must be {horizon}, got {previous.shape[1]}"
            )
        source_cursor = min(max(int(cursor), 0), horizon - 1)
        source = previous[:, source_cursor : source_cursor + overlap]
        if source.shape[1] < overlap:
            source = np.concatenate(
                (source, np.repeat(source[:, -1:], overlap - source.shape[1], axis=1)),
                axis=1,
            )
        rolling = np.zeros_like(previous)
        rolling[:, horizon - overlap :] = source[:, :overlap]
        return rolling

    def _schedule_async_replan_locked(
        self,
        *,
        force: bool = False,
        inference_seed: int | None = None,
    ) -> bool:
        if self.state.trajectory is None or self.policy is None:
            return False
        schedule = getattr(self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE)
        if schedule == "realtime_chunking" and self._rtc_ready_plan is not None:
            return False
        if self.state.replan_pending:
            self._queued_replan = self._queued_replan or force
            if inference_seed is not None:
                self._queued_replan_seed = inference_seed
            return False
        if not force:
            if schedule == "fixed_frequency":
                if (
                    self.state.cursor
                    < self.state.last_replan_cursor + self.state.replan_interval_frames
                ):
                    return False
            # Continuous RTC has no chunk-boundary trigger. Every control tick
            # is eligible to launch the next inference once the previous call
            # has completed.

        start_cursor = self.state.cursor
        start_execution_frame = self.state.execution_frame
        prompt = self.state.prompt
        smoothing_history = self._smoothing_history_for_frame(self.state.trajectory, start_cursor)
        observation = self._prepare_replan_observation_locked(prompt)
        previous_normalized_action = None
        if schedule == "realtime_chunking":
            previous_normalized_action = self._rtc_previous_action_locked(start_cursor)
        self._planner_request_id += 1
        request_id = self._planner_request_id
        rollout_id = self._rollout_id
        self.state.replan_pending = True
        self.state.replan_start_cursor = start_cursor
        self.state.replan_start_execution_frame = start_execution_frame
        self.state.replan_error = None
        self.state.last_replan_cursor = start_cursor
        self._planner_thread = threading.Thread(
            target=self._async_replan_worker,
            args=(
                observation,
                prompt,
                start_cursor,
                request_id,
                rollout_id,
                self.state.denoising_steps,
                inference_seed,
                schedule,
                previous_normalized_action,
                self.state.rtc_overlap_frames,
                self.state.rtc_frozen_frames,
                self.state.rtc_ramp_rate,
                smoothing_history,
                start_execution_frame,
                self.state.chunk_start_execution_frame,
                self.state.trajectory_revision,
            ),
            name=f"t2-planner-{request_id}",
            daemon=True,
        )
        self._planner_thread.start()
        return True

    def _apply_async_replan_locked(
        self,
        next_chunk: dict[str, np.ndarray],
        *,
        start_cursor: int,
    ) -> bool:
        if self.state.trajectory is None:
            return False
        current_cursor = self.state.cursor
        latency_frames = max(0, current_cursor - start_cursor)
        chunk_horizon = next_chunk["motion_joint_pos"].shape[1]
        suffix_start = latency_frames + 1
        self.state.replan_latency_frames = latency_frames
        if suffix_start >= chunk_horizon:
            return False

        old_trajectory = self.state.trajectory
        if not getattr(self.state, "simulate", True):
            if self.state.kinematic_root_position is None:
                raise RuntimeError("Kinematic root trajectory is unavailable")
            anchor_position = self.state.kinematic_root_position[0, start_cursor]
            anchor_orientation = old_trajectory["motion_root_orientation_6d"][0, start_cursor]
            next_world = _world_root_positions(
                next_chunk["motion_root_position"], anchor_position, anchor_orientation
            )
            self.state.kinematic_root_position = np.concatenate(
                (
                    self.state.kinematic_root_position[:, : current_cursor + 1],
                    next_world[:, suffix_start:],
                ),
                axis=1,
            )

        self.state.trajectory = {
            key: np.concatenate(
                (
                    old_trajectory[key][:, : current_cursor + 1],
                    next_chunk[key][:, suffix_start:],
                ),
                axis=1,
            )
            for key in getattr(self, "action_dims", ACTION_DIMS)
        }
        self._resize_controller_buffers(
            self.state.trajectory["motion_joint_pos"].shape[1],
            prefix_horizon=current_cursor + 1,
        )
        self.state.trajectory_revision += 1
        return True

    def _rtc_mapped_cursor_locked(self, plan: RTCReadyPlan) -> int:
        return self.state.execution_frame - plan.chunk_start_execution_frame

    def _anchor_rtc_root_positions_locked(
        self,
        trajectory: dict[str, np.ndarray],
        mapped_cursor: int,
    ) -> np.ndarray:
        if "motion_root_position" not in trajectory:
            raise ValueError(
                "Kinematic realtime_chunking requires motion_root_position in the checkpoint"
            )
        if self.state.kinematic_root_position is None:
            raise RuntimeError("Kinematic root trajectory is unavailable")
        old_cursor = min(self.state.cursor, self.state.kinematic_root_position.shape[1] - 1)
        anchor_position = self.state.kinematic_root_position[0, old_cursor]
        old_trajectory = self.state.trajectory
        assert old_trajectory is not None
        anchor_orientation = old_trajectory["motion_root_orientation_6d"][0, old_cursor]
        local = np.asarray(trajectory["motion_root_position"], dtype=np.float32)
        local_anchor = local[:, mapped_cursor : mapped_cursor + 1]
        rotation = _rotation_matrix_from_6d(anchor_orientation).reshape(3, 3)
        return (
            anchor_position.reshape(1, 1, 3) + np.matmul(local - local_anchor, rotation.T)
        ).astype(np.float32)

    def _apply_rtc_ready_plan_locked(self) -> bool:
        plan = self._rtc_ready_plan
        if plan is None or self.state.trajectory is None:
            return False
        if plan.source_revision != self.state.trajectory_revision:
            self._clear_rtc_ready_plan_locked()
            self._queued_replan = True
            return False
        mapped_cursor = self._rtc_mapped_cursor_locked(plan)
        if mapped_cursor < 0:
            return False
        if mapped_cursor >= self.action_horizon - 1:
            self._clear_rtc_ready_plan_locked()
            self._queued_replan = True
            return False
        if not self.state.simulate:
            self.state.kinematic_root_position = self._anchor_rtc_root_positions_locked(
                plan.trajectory, mapped_cursor
            )
        self.state.trajectory = {key: value.copy() for key, value in plan.trajectory.items()}
        self._normalized_trajectory = plan.normalized_action.copy()
        self.state.chunk_start_execution_frame = plan.chunk_start_execution_frame
        self.state.cursor = mapped_cursor
        self.state.replan_latency_frames = max(
            0,
            self.state.execution_frame - plan.inference_start_execution_frame,
        )
        self.state.trajectory_revision += 1
        self._clear_rtc_ready_plan_locked()
        self._resize_controller_buffers(self.action_horizon, prefix_horizon=0)
        return True

    def _async_replan_worker(
        self,
        observation: dict[str, dict[str, Any]],
        prompt: str,
        start_cursor: int,
        request_id: int,
        rollout_id: int,
        denoising_steps: int,
        inference_seed: int | None,
        inference_schedule: str,
        previous_normalized_action: np.ndarray | None,
        rtc_overlap_frames: int,
        rtc_frozen_frames: int,
        rtc_ramp_rate: float,
        smoothing_history: dict[str, np.ndarray] | None,
        start_execution_frame: int,
        chunk_start_execution_frame: int,
        source_revision: int,
    ) -> None:
        try:
            inference_kwargs: dict[str, Any] = {}
            if inference_schedule == "realtime_chunking":
                inference_kwargs = {
                    "rtc_previous_normalized_action": previous_normalized_action,
                    "rtc_overlap_frames": rtc_overlap_frames,
                    "rtc_frozen_frames": rtc_frozen_frames,
                    "rtc_ramp_rate": rtc_ramp_rate,
                }
            inference_result = self._infer_observation(
                observation,
                denoising_steps=denoising_steps,
                seed=inference_seed,
                **(
                    {"smoothing_history": smoothing_history}
                    if smoothing_history is not None
                    else {}
                ),
                **inference_kwargs,
            )
            if len(inference_result) == 2:
                next_chunk, latency_ms = inference_result
                normalized_action = None
            else:
                next_chunk, latency_ms, normalized_action = inference_result
            error: Exception | None = None
        except Exception as exc:  # surfaced through /api/status without stopping control
            next_chunk = {}
            latency_ms = 0.0
            error = exc

        with self._lock:
            if rollout_id != self._rollout_id or request_id != self._planner_request_id:
                return
            self.state.replan_pending = False
            self.state.replan_start_cursor = None
            self.state.replan_start_execution_frame = None
            if error is not None:
                self.state.replan_error = f"Async replan failed: {type(error).__name__}: {error}"
            else:
                self.state.last_latency_ms = latency_ms
                self.state.inference_count += 1
                if prompt == self.state.prompt and inference_schedule == "realtime_chunking":
                    if normalized_action is None:
                        raise RuntimeError("RTC inference returned no normalized action")
                    self._rtc_ready_plan = RTCReadyPlan(
                        trajectory=next_chunk,
                        normalized_action=normalized_action,
                        chunk_start_execution_frame=start_execution_frame,
                        source_revision=source_revision,
                        inference_start_execution_frame=start_execution_frame,
                        latency_ms=latency_ms,
                    )
                    self.state.rtc_plan_ready = True
                    self._apply_rtc_ready_plan_locked()
                elif prompt == self.state.prompt:
                    applied = self._apply_async_replan_locked(next_chunk, start_cursor=start_cursor)
                    if not applied:
                        self._queued_replan = True
                else:
                    self._queued_replan = True
            if self._queued_replan and self.state.trajectory is not None:
                queued_seed = self._queued_replan_seed
                self._queued_replan = False
                self._queued_replan_seed = None
                self._schedule_async_replan_locked(
                    force=True,
                    inference_seed=queued_seed,
                )

    def _advance_deployment_tick_locked(self, *, render: bool = False) -> None:
        if self.state.trajectory is None:
            self.state.playing = False
            self._play_event.clear()
            return
        if (
            getattr(self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE)
            == "realtime_chunking"
        ):
            self._apply_rtc_ready_plan_locked()
        horizon = self.state.trajectory["motion_joint_pos"].shape[1]
        if self.state.cursor >= horizon - 1:
            # Keep the controller and plant ticking while an asynchronous RTC
            # result is late. The last reference is held for this control tick.
            self._execute_controller_frame(horizon - 1, render=render)
            self.state.execution_frame += 1
            self._schedule_async_replan_locked(force=True)
            return
        next_cursor = self.state.cursor + 1
        self._execute_controller_frame(next_cursor, render=render)
        self.state.cursor = next_cursor
        self.state.execution_frame += 1
        self._schedule_async_replan_locked()

    def _control_loop(self) -> None:
        period = 1.0 / PLAYBACK_RATE_HZ
        next_deadline = time.perf_counter()
        while not self._stop_event.is_set():
            if not self._play_event.wait(timeout=0.1):
                next_deadline = time.perf_counter()
                continue
            if self._stop_event.is_set():
                return
            with self._lock:
                playing = self.state.playing
            if not playing:
                self._play_event.clear()
                next_deadline = time.perf_counter()
                continue

            now = time.perf_counter()
            next_deadline = max(next_deadline, now)
            if now < next_deadline:
                time.sleep(next_deadline - now)
            tick_started = time.perf_counter()
            try:
                with self._lock:
                    if not self.state.playing:
                        continue
                    self._advance_deployment_tick_locked(render=False)
                    self.state.control_tick_count += 1
                    elapsed = max(tick_started - self._control_rate_started, 1.0e-6)
                    self.state.control_rate_hz = self.state.control_tick_count / elapsed
            except Exception as exc:
                with self._lock:
                    self.state.control_error = f"Control loop failed: {type(exc).__name__}: {exc}"
                    self.state.playing = False
                    self._play_event.clear()
                continue

            next_deadline += period
            finished = time.perf_counter()
            if finished > next_deadline:
                missed = max(1, int((finished - next_deadline) / period) + 1)
                with self._lock:
                    self.state.control_deadline_misses += missed
                next_deadline += missed * period

    def set_playing(self, playing: bool) -> dict[str, Any]:
        self.wait_ready()
        with self._lock:
            if playing and self.state.trajectory is None:
                raise ValueError("Generate a motion chunk first")
            self.state.playing = bool(playing)
            if playing:
                self._control_rate_started = time.perf_counter()
                self.state.control_tick_count = 0
                self.state.control_deadline_misses = 0
                self.state.control_rate_hz = 0.0
                self.state.control_error = None
                self._play_event.set()
            else:
                self._play_event.clear()
            return self.snapshot(compact=True)

    def request_async_replan(self, *, inference_seed: int | None = None) -> None:
        with self._lock:
            if self.state.trajectory is None:
                raise ValueError("Generate a motion chunk first")
            if (
                getattr(self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE)
                == "realtime_chunking"
            ):
                self._clear_rtc_ready_plan_locked()
            self._queued_replan = True
            if inference_seed is not None:
                self._queued_replan_seed = inference_seed
            if not self.state.replan_pending:
                self._queued_replan = False
                queued_seed = self._queued_replan_seed
                self._queued_replan_seed = None
                self._schedule_async_replan_locked(
                    force=True,
                    inference_seed=queued_seed,
                )

    def status(self) -> dict[str, Any]:
        with self._lock:
            trajectory = self.state.trajectory
            state_keys = (
                list(self.policy.modality_configs["state"].modality_keys)
                if self.policy is not None
                else list(STATE_KEYS)
            )
            has_last_action = "last_action" in state_keys
            simulate = getattr(self.state, "simulate", True)
            active_state_source = self.gr00t_state_source if simulate else "reference"
            return {
                "status": self.state.status,
                "error": self.state.error,
                "model_path": str(self.model_path),
                "device": self.device,
                "mjcf_path": str(self.mjcf_path),
                "mujoco_window": (
                    "native"
                    if self.controller is not None and self.controller.native_window
                    else "disabled"
                ),
                "controller_onnx": (
                    None if self.controller_onnx is None else str(self.controller_onnx)
                ),
                "controller_python": str(self.controller_python),
                "motion_controller": (
                    "disabled"
                    if self.controller is None
                    else "ready"
                    if self.controller.available
                    else self.controller.error
                ),
                "controller_providers": (
                    [] if self.controller is None else getattr(self.controller, "providers", [])
                ),
                "controller_simulator": (
                    None if self.controller is None else getattr(self.controller, "simulator", None)
                ),
                "controller_simulator_substeps": (
                    None
                    if self.controller is None
                    else getattr(self.controller, "simulator_substeps", None)
                ),
                "controller_actuator_delay_mode": self.actuator_delay_mode,
                "controller_actuator_delay_lags": (
                    []
                    if self.controller is None
                    else getattr(self.controller, "actuator_delay_lags", [])
                ),
                "controller_actuator_delay_ticks": (
                    []
                    if self.controller is None
                    else getattr(self.controller, "actuator_delay_ticks", [])
                ),
                "robot_control_url": self.robot_control_url,
                "robot_control_configured": self.robot_bridge is not None,
                "controller_control_contract": (
                    None
                    if self.controller is None
                    else getattr(self.controller, "control_contract", None)
                ),
                "simulate": simulate,
                "execution_mode": "simulation" if simulate else "kinematic",
                "rollout_modes": {
                    "simulation": self.controller is not None,
                    "kinematic": "motion_root_position"
                    in getattr(self, "action_dims", ACTION_DIMS),
                },
                "embodiment": "booster_t2_motion_command",
                "checkpoint_contract": {
                    "input": (
                        f"text + {self.state_horizon} x {self.state_contract_dim}D T2 "
                        "proprioceptive state"
                    ),
                    "output": (
                        f"{self.action_horizon} x "
                        f"{sum(getattr(self, 'action_dims', ACTION_DIMS).values())}D motion "
                        "chunk with receding-horizon autoregression"
                    ),
                    "action_groups": getattr(self, "action_dims", ACTION_DIMS),
                    "root_position": (
                        "present; canonical trajectory output only"
                        if "motion_root_position" in getattr(self, "action_dims", ACTION_DIMS)
                        else "absent"
                    ),
                    "root_orientation": "6D orientation is present",
                    "vision": "absent",
                    "last_action": (
                        "constant-zero compatibility field" if has_last_action else "absent"
                    ),
                    "execution": (
                        "EQD residual controller targets with MuJoCo qpos/qvel rollout"
                        if simulate
                        else "predicted joints/orientation with anchored root-position playback"
                    ),
                    "controller_feedback_to_gr00t": (
                        f"{active_state_source} state at each replan"
                        + (
                            "; training-compatible last_action stays zero"
                            if has_last_action
                            else "; checkpoint has no last_action input"
                        )
                    ),
                    "physics": (
                        "MuJoCo plant in controller worker; no hardware"
                        if simulate
                        else "disabled for current rollout; kinematic reference playback"
                    ),
                    "sensors": (
                        "synthetic qpos/qvel/root state only"
                        if simulate
                        else "none; predicted reference state is autoregressive feedback"
                    ),
                    "simulation_fidelity": (
                        "MuJoCo mj_step plant using ONNX-declared t2_eqds PD, constant "
                        "effort clamp, un-clipped final q targets, 2 ms physics step, "
                        "and no actuator delay"
                        if simulate
                        else "pure kinematic playback of policy references; no contacts or dynamics"
                    ),
                    "prompt_updates": "replan from the current predicted frame",
                },
                "gr00t_state_source": self.gr00t_state_source,
                "active_gr00t_state_source": active_state_source,
                "gr00t_velocity_source": self.gr00t_velocity_source,
                "clip_action_output": self.clip_action_output,
                "action_smoothing_sigma": getattr(
                    self, "action_smoothing_sigma", DEFAULT_ACTION_SMOOTHING_SIGMA
                ),
                "action_smoothing_mode": getattr(
                    self, "action_smoothing_mode", DEFAULT_ACTION_SMOOTHING_MODE
                ),
                "action_smoothing_lambda": getattr(
                    self, "action_smoothing_lambda", DEFAULT_ACTION_SMOOTHING_LAMBDA
                ),
                "prompt": self.state.prompt,
                "seed": self.state.seed,
                "denoising_steps": self.state.denoising_steps,
                "generation_count": self.state.generation_count,
                "inference_count": self.state.inference_count,
                "last_latency_ms": self.state.last_latency_ms,
                "playing": self.state.playing,
                "inference_schedule": getattr(
                    self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE
                ),
                "execution_frame": getattr(self.state, "execution_frame", self.state.cursor),
                "chunk_start_execution_frame": getattr(
                    self.state, "chunk_start_execution_frame", 0
                ),
                "chunk_cursor": self.state.cursor,
                "rtc_overlap_frames": getattr(
                    self.state, "rtc_overlap_frames", DEFAULT_RTC_OVERLAP_FRAMES
                ),
                "rtc_frozen_frames": getattr(
                    self.state, "rtc_frozen_frames", DEFAULT_RTC_FROZEN_FRAMES
                ),
                "rtc_ramp_rate": getattr(self.state, "rtc_ramp_rate", DEFAULT_RTC_RAMP_RATE),
                "rtc_plan_ready": getattr(self.state, "rtc_plan_ready", False),
                "replan_pending": self.state.replan_pending,
                "replan_start_cursor": self.state.replan_start_cursor,
                "replan_start_execution_frame": self.state.replan_start_execution_frame,
                "replan_latency_frames": self.state.replan_latency_frames,
                "replan_error": self.state.replan_error,
                "trajectory_revision": self.state.trajectory_revision,
                "control_tick_count": self.state.control_tick_count,
                "control_deadline_misses": self.state.control_deadline_misses,
                "control_rate_hz": self.state.control_rate_hz,
                "control_error": self.state.control_error,
                "cursor": self.state.cursor,
                "chunk_horizon": getattr(self, "action_horizon", ACTION_HORIZON),
                "horizon": int(trajectory["motion_joint_pos"].shape[1])
                if trajectory is not None
                else 0,
                "replan_interval_frames": self.state.replan_interval_frames,
                "autoregressive": True,
                "playback_step_frames": PLAYBACK_STEP_FRAMES,
                "playback_rate_hz": PLAYBACK_RATE_HZ,
                "asynchronous_deployment": True,
                "progress": (
                    self.state.cursor / max(trajectory["motion_joint_pos"].shape[1] - 1, 1)
                    if trajectory is not None
                    else 0.0
                ),
                "has_trajectory": trajectory is not None,
            }

    def generate(
        self,
        prompt: str,
        seed: int,
        denoising_steps: int,
        replan_interval_frames: int = PLAYBACK_STEP_FRAMES,
        continue_from_current: bool = False,
        simulate: bool = True,
        inference_schedule: str = DEFAULT_INFERENCE_SCHEDULE,
        rtc_overlap_frames: int = DEFAULT_RTC_OVERLAP_FRAMES,
        rtc_frozen_frames: int = DEFAULT_RTC_FROZEN_FRAMES,
        rtc_ramp_rate: float = DEFAULT_RTC_RAMP_RATE,
        action_smoothing_sigma: float | None = None,
        action_smoothing_mode: str | None = None,
        action_smoothing_lambda: float | None = None,
    ) -> dict[str, Any]:
        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")
        if len(prompt) > 240:
            raise ValueError("Prompt must be 240 characters or fewer")
        if not 1 <= int(denoising_steps) <= 32:
            raise ValueError("Denoising steps must be between 1 and 32")
        action_horizon = getattr(self, "action_horizon", ACTION_HORIZON)
        if not 1 <= int(replan_interval_frames) <= action_horizon:
            raise ValueError(f"Replan interval must be between 1 and {action_horizon} frames")
        smoothing_sigma = (
            self.action_smoothing_sigma
            if action_smoothing_sigma is None
            else float(action_smoothing_sigma)
        )
        if not np.isfinite(smoothing_sigma) or smoothing_sigma < 0.0:
            raise ValueError("action_smoothing_sigma must be a finite non-negative number")
        smoothing_mode = (
            getattr(self, "action_smoothing_mode", DEFAULT_ACTION_SMOOTHING_MODE)
            if action_smoothing_mode is None
            else str(action_smoothing_mode)
        )
        if smoothing_mode not in ACTION_SMOOTHING_MODES:
            raise ValueError(f"action_smoothing_mode must be one of {ACTION_SMOOTHING_MODES}")
        smoothing_lambda = (
            getattr(self, "action_smoothing_lambda", DEFAULT_ACTION_SMOOTHING_LAMBDA)
            if action_smoothing_lambda is None
            else float(action_smoothing_lambda)
        )
        if not np.isfinite(smoothing_lambda) or smoothing_lambda < 0.0:
            raise ValueError("action_smoothing_lambda must be a finite non-negative number")
        self.wait_ready()
        with self._lock:
            assert self.policy is not None and self.observation is not None
            schedule, overlap, frozen, ramp = self._validate_inference_schedule_locked(
                inference_schedule,
                rtc_overlap_frames,
                rtc_frozen_frames,
                rtc_ramp_rate,
            )
            continuing = bool(continue_from_current and self.state.trajectory is not None)
            if continuing and bool(simulate) != getattr(self.state, "simulate", True):
                raise ValueError("Reset the rollout before changing simulation mode")
            if continuing and schedule != getattr(
                self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE
            ):
                raise ValueError("Reset the rollout before changing inference schedule")
            if continuing and schedule == "realtime_chunking":
                if (
                    overlap != self.state.rtc_overlap_frames
                    or frozen != self.state.rtc_frozen_frames
                    or not np.isclose(ramp, self.state.rtc_ramp_rate)
                ):
                    raise ValueError("Reset the rollout before changing RTC settings")
            if schedule == "realtime_chunking" and not simulate:
                # Root positions are emitted in the current-root frame. The
                # RTC world anchor is implemented below, so no silent jump is
                # allowed when the checkpoint lacks that output.
                if "motion_root_position" not in self.action_dims:
                    raise ValueError(
                        "Kinematic realtime_chunking requires motion_root_position in the checkpoint"
                    )
            if not continuing:
                if simulate and (self.controller is None or not self.controller.available):
                    detail = None if self.controller is None else self.controller.error
                    raise ValueError(
                        "Simulation rollout requires a ready EQD/MuJoCo controller"
                        + (f": {detail}" if detail else "")
                    )
                if not simulate and "motion_root_position" not in self.action_dims:
                    raise ValueError(
                        "Kinematic rollout requires motion_root_position in the checkpoint"
                    )
                self.state.simulate = bool(simulate)
                self.state.inference_schedule = schedule
                self.state.rtc_overlap_frames = overlap
                self.state.rtc_frozen_frames = frozen
                self.state.rtc_ramp_rate = ramp
            self.action_smoothing_sigma = smoothing_sigma
            self.action_smoothing_mode = smoothing_mode
            self.action_smoothing_lambda = smoothing_lambda
            self.state.prompt = prompt
            self.state.seed = int(seed)
            self.state.denoising_steps = int(denoising_steps)
            self.state.replan_interval_frames = int(replan_interval_frames)
            self.state.replan_error = None
            if continuing:
                self.request_async_replan(inference_seed=int(seed))
                self.state.generation_count += 1
                return self.snapshot(compact=True)

            self._invalidate_async_work_locked()
            self.state.status = "running"
            try:
                self.state.last_replan_cursor = 0
                self.state.execution_frame = 0
                self.state.chunk_start_execution_frame = 0
                self.state.rtc_plan_ready = False
                self.observation = _prepare_t2_observation(self.policy, prompt)
                self._reset_state_history(self.observation)
                self._set_prompt(prompt)
                actions = self._infer_chunk(seed=int(seed))
                self.state.trajectory = actions
                self.state.trajectory_revision += 1
                self.state.cursor = 0
                self.state.replan_latency_frames = 0
                self._reset_controller(reset_worker=self.state.simulate)
                if not self.state.simulate:
                    self._start_kinematic_root_trajectory(actions)
                self._resize_controller_buffers(actions["motion_joint_pos"].shape[1])
                self._execute_controller_frame(0)
            except Exception:
                self.state.status = "ready"
                raise
            self.state.generation_count += 1
            self.state.status = "ready"
            return self.snapshot()

    def step(self, frames: int = PLAYBACK_STEP_FRAMES, *, compact: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.state.trajectory is None:
                raise ValueError("Generate a motion chunk first")
            if self.state.playing:
                raise ValueError("Pause asynchronous playback before using manual step")
            if self.state.replan_pending:
                raise ValueError("Wait for the asynchronous replan before using manual step")
            frames = max(1, min(int(frames), PLAYBACK_STEP_FRAMES))
            if (
                getattr(self.state, "inference_schedule", DEFAULT_INFERENCE_SCHEDULE)
                == "realtime_chunking"
            ):
                for index in range(frames):
                    self._advance_deployment_tick_locked()
                return self.snapshot(compact=compact)
            target_cursor = self.state.cursor + frames
            while self.state.cursor < target_cursor:
                horizon = self.state.trajectory["motion_joint_pos"].shape[1]
                next_replan = self.state.last_replan_cursor + self.state.replan_interval_frames
                next_cursor = min(self.state.cursor + 1, target_cursor, horizon - 1)
                if next_cursor == self.state.cursor:
                    self._replan()
                    continue
                self._execute_controller_frame(next_cursor)
                self.state.cursor = next_cursor
                self.state.execution_frame += 1
                if self.state.cursor >= next_replan or self.state.cursor >= horizon - 1:
                    self._replan()
            return self.snapshot(compact=compact)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._invalidate_async_work_locked()
            self.state.trajectory = None
            self.state.trajectory_revision += 1
            self.state.cursor = 0
            self.state.execution_frame = 0
            self.state.chunk_start_execution_frame = 0
            self.state.rtc_plan_ready = False
            self.state.last_replan_cursor = 0
            self.state.replan_latency_frames = 0
            self.state.replan_error = None
            self.state.control_error = None
            self._normalized_trajectory = None
            self._reset_controller(reset_worker=getattr(self.state, "simulate", True))
            self.state.status = "ready" if self.policy is not None else self.state.status
            if self.observation is not None and self.policy is not None:
                self.observation = _prepare_t2_observation(self.policy, self.state.prompt)
                self._reset_state_history(self.observation)
            return self.snapshot()

    def snapshot(self, *, compact: bool = False) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(compact=compact)

    def _snapshot_locked(self, *, compact: bool = False) -> dict[str, Any]:
        trajectory = self.state.trajectory
        output = self.status()
        if trajectory is None:
            output.update({"summary": None, "frame": None, "trajectory": None})
            return output
        frame = self.state.cursor
        simulate = getattr(self.state, "simulate", True)
        action_dims = getattr(self, "action_dims", ACTION_DIMS)
        flat = np.concatenate([trajectory[key][0] for key in action_dims], axis=-1)
        reference_joint_pos = trajectory["motion_joint_pos"][0, frame]
        controller_joint_pos = None
        controller_residual = None
        simulation_joint_pos = None
        if self.state.controller_joint_pos is not None:
            value = self.state.controller_joint_pos[0, frame]
            if np.isfinite(value).all():
                controller_joint_pos = value
        if self.state.controller_residual is not None:
            value = self.state.controller_residual[0, frame]
            if np.isfinite(value).all():
                controller_residual = value
        if self.state.simulation_joint_pos is not None:
            value = self.state.simulation_joint_pos[0, frame]
            if np.isfinite(value).all():
                simulation_joint_pos = value
        kinematic_root_position = None
        if self.state.kinematic_root_position is not None:
            kinematic_root_position = self.state.kinematic_root_position[0, frame]
        display_root_position = (
            self.state.simulation_root_position if simulate else kinematic_root_position
        )
        display_joint_pos = (
            simulation_joint_pos
            if simulate and simulation_joint_pos is not None
            else reference_joint_pos
        )
        display_root_orientation = (
            self.state.simulation_root_orientation_6d
            if simulate and self.state.simulation_root_orientation_6d is not None
            else trajectory["motion_root_orientation_6d"][0, frame]
        )
        output.update(
            {
                "compact": compact,
                "frame": {
                    "index": frame,
                    "chunk_cursor": frame,
                    "execution_frame": self.state.execution_frame,
                    "execution_mode": "simulation" if simulate else "kinematic",
                    "joint_pos": display_joint_pos,
                    "reference_joint_pos": reference_joint_pos,
                    "controller_joint_pos": controller_joint_pos,
                    "controller_residual": controller_residual,
                    "simulation_joint_pos": simulation_joint_pos,
                    "simulation_root_orientation_6d": display_root_orientation,
                    "simulation_root_position": self.state.simulation_root_position,
                    "kinematic_root_position": kinematic_root_position,
                    "render_root_position": display_root_position,
                    "simulation_qpos": self.state.simulation_qpos,
                    "simulation_qvel": self.state.simulation_qvel,
                    "simulation_time": self.state.simulation_time,
                    "simulation_contact_count": self.state.simulation_contact_count,
                    "simulation_fallen": self.state.simulation_fallen,
                    "playback_time": self.state.execution_frame / PLAYBACK_RATE_HZ,
                    "joint_vel": _motion_joint_velocity(trajectory)[0, frame],
                    "root_orientation_6d": trajectory["motion_root_orientation_6d"][0, frame],
                    "root_position": (
                        trajectory["motion_root_position"][0, frame]
                        if "motion_root_position" in trajectory
                        else None
                    ),
                    "magnitude": float(np.linalg.norm(flat[frame])),
                },
            }
        )
        if not compact:
            output["summary"] = _summary(trajectory, action_dims)
            output["trajectory"] = {key: trajectory[key][0].tolist() for key in action_dims}
        return output


class WebHandler(BaseHTTPRequestHandler):
    runtime: T2MotionRuntime

    def log_message(self, format: str, *args: Any) -> None:
        if urlparse(self.path).path == "/api/frame":
            return
        print(f"[t2-web] {self.address_string()} {format % args}", flush=True)

    def _send(self, status: int, payload: Any, content_type: str = "application/json") -> None:
        body = (
            payload
            if isinstance(payload, bytes)
            else (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if content_type == "application/json"
                else str(payload).encode("utf-8")
            )
        )
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            raise ValueError("Request body is too large")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        return body

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            self._send(HTTPStatus.OK, self.runtime.status())
            return
        if path == "/api/robot/status":
            self._send(HTTPStatus.OK, self.runtime.robot_bridge_status(refresh=True))
            return
        if path == "/api/robot/prediction":
            self._send(HTTPStatus.OK, self.runtime.robot_bridge_prediction())
            return
        if path == "/api/frame":
            query = parse_qs(urlparse(self.path).query)
            full = query.get("full", ["0"])[0] == "1"
            self._send(
                HTTPStatus.OK,
                _jsonable(self.runtime.snapshot(compact=not full)),
            )
            return
        if path == "/api/schema":
            action_dims = getattr(self.runtime, "action_dims", ACTION_DIMS)
            action_horizon = getattr(self.runtime, "action_horizon", ACTION_HORIZON)
            self._send(
                HTTPStatus.OK,
                {
                    "action_groups": action_dims,
                    "horizon": action_horizon,
                    "autoregressive": True,
                    "interactive_prompt_replan": True,
                    "rollout_modes": {
                        "simulate_true": "EQD controller plus MuJoCo plant",
                        "simulate_false": (
                            "predicted joints/orientation plus anchored motion_root_position"
                        ),
                        "switching": "reset before changing mode",
                    },
                    "motion_controller": (
                        "10 x 68 reference window -> 680D command -> 31D residual; "
                        "root position is trajectory-only"
                    ),
                    "default_replan_interval_frames": PLAYBACK_STEP_FRAMES,
                    "playback_step_frames": PLAYBACK_STEP_FRAMES,
                    "playback_rate_hz": PLAYBACK_RATE_HZ,
                    "inference_schedules": list(INFERENCE_SCHEDULES),
                    "default_inference_schedule": DEFAULT_INFERENCE_SCHEDULE,
                    "default_rtc_overlap_frames": DEFAULT_RTC_OVERLAP_FRAMES,
                    "default_rtc_frozen_frames": DEFAULT_RTC_FROZEN_FRAMES,
                    "default_rtc_ramp_rate": DEFAULT_RTC_RAMP_RATE,
                    "default_action_smoothing_sigma": DEFAULT_ACTION_SMOOTHING_SIGMA,
                    "action_smoothing_modes": list(ACTION_SMOOTHING_MODES),
                    "default_action_smoothing_mode": DEFAULT_ACTION_SMOOTHING_MODE,
                    "action_smoothing_sigma": getattr(
                        self.runtime, "action_smoothing_sigma", DEFAULT_ACTION_SMOOTHING_SIGMA
                    ),
                    "action_smoothing_mode": getattr(
                        self.runtime, "action_smoothing_mode", DEFAULT_ACTION_SMOOTHING_MODE
                    ),
                    "default_action_smoothing_lambda": DEFAULT_ACTION_SMOOTHING_LAMBDA,
                    "action_smoothing_lambda": getattr(
                        self.runtime, "action_smoothing_lambda", DEFAULT_ACTION_SMOOTHING_LAMBDA
                    ),
                    "asynchronous_deployment": True,
                    "native_mujoco_window": True,
                    "robot_bridge_control": {
                        "endpoints": ["status", "prediction", "prompt", "play", "reset"],
                        "configured_url": self.runtime.robot_control_url,
                    },
                    "state_keys": (
                        list(self.runtime.policy.modality_configs["state"].modality_keys)
                        if self.runtime.policy is not None
                        else list(STATE_KEYS)
                    ),
                    "gr00t_state_source": self.runtime.gr00t_state_source,
                    "gr00t_velocity_source": self.runtime.gr00t_velocity_source,
                    "clip_action_output": self.runtime.clip_action_output,
                },
            )
            return
        if path in {"/", "/index.html"}:
            self._serve_static("index.html", "text/html")
            return
        if path == "/app.js":
            self._serve_static("app.js", "text/javascript")
            return
        if path == "/app.css":
            self._serve_static("app.css", "text/css")
            return
        self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def _serve_static(self, filename: str, content_type: str) -> None:
        try:
            body = (WEB_ROOT / filename).read_bytes()
        except FileNotFoundError:
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Static asset missing"})
            return
        self._send(HTTPStatus.OK, body, content_type)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            data = self._json_body()
            if path == "/api/generate":
                continue_from_current = data.get("continue_from_current", False)
                if not isinstance(continue_from_current, bool):
                    raise ValueError("continue_from_current must be a boolean")
                default_simulate = self.runtime.state.simulate if continue_from_current else True
                simulate = data.get("simulate", default_simulate)
                if not isinstance(simulate, bool):
                    raise ValueError("simulate must be a boolean")
                result = self.runtime.generate(
                    data.get("prompt", ""),
                    int(data.get("seed", 42)),
                    int(data.get("denoising_steps", 4)),
                    int(data.get("replan_interval_frames", PLAYBACK_STEP_FRAMES)),
                    continue_from_current,
                    simulate,
                    str(data.get("inference_schedule", DEFAULT_INFERENCE_SCHEDULE)),
                    int(data.get("rtc_overlap_frames", DEFAULT_RTC_OVERLAP_FRAMES)),
                    int(data.get("rtc_frozen_frames", DEFAULT_RTC_FROZEN_FRAMES)),
                    float(data.get("rtc_ramp_rate", DEFAULT_RTC_RAMP_RATE)),
                    float(
                        data.get(
                            "action_smoothing_sigma",
                            getattr(
                                self.runtime,
                                "action_smoothing_sigma",
                                DEFAULT_ACTION_SMOOTHING_SIGMA,
                            ),
                        )
                    ),
                    str(
                        data.get(
                            "action_smoothing_mode",
                            getattr(
                                self.runtime,
                                "action_smoothing_mode",
                                DEFAULT_ACTION_SMOOTHING_MODE,
                            ),
                        )
                    ),
                    float(
                        data.get(
                            "action_smoothing_lambda",
                            getattr(
                                self.runtime,
                                "action_smoothing_lambda",
                                DEFAULT_ACTION_SMOOTHING_LAMBDA,
                            ),
                        )
                    ),
                )
            elif path == "/api/robot/config":
                result = self.runtime.set_robot_control_url(data.get("url", ""))
            elif path == "/api/robot/prompt":
                prompt = data.get("prompt", "")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt must not be empty")
                result = self.runtime.robot_command("prompt", {"prompt": prompt.strip()})
            elif path == "/api/robot/play":
                playing = data.get("playing")
                if not isinstance(playing, bool):
                    raise ValueError("playing must be a boolean")
                result = self.runtime.robot_command("play", {"playing": playing})
            elif path == "/api/robot/reset":
                result = self.runtime.robot_command("reset", {})
            elif path == "/api/step":
                compact = data.get("compact", False)
                if not isinstance(compact, bool):
                    raise ValueError("compact must be a boolean")
                result = self.runtime.step(
                    int(data.get("frames", PLAYBACK_STEP_FRAMES)), compact=compact
                )
            elif path == "/api/play":
                playing = data.get("playing")
                if not isinstance(playing, bool):
                    raise ValueError("playing must be a boolean")
                result = self.runtime.set_playing(playing)
            elif path == "/api/reset":
                result = self.runtime.reset()
            else:
                self._send(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            self._send(HTTPStatus.OK, _jsonable(result))
        except TimeoutError as exc:
            self._send(HTTPStatus.GATEWAY_TIMEOUT, {"error": str(exc)})
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc), "status": self.runtime.status()})
        except Exception as exc:  # keep the browser responsive while preserving traceback in logs
            import traceback

            traceback.print_exc()
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--mjcf-path", type=Path, default=DEFAULT_MJCF_PATH)
    parser.add_argument("--controller-onnx", type=Path, default=DEFAULT_CONTROLLER_ONNX)
    parser.add_argument("--controller-python", type=Path, default=DEFAULT_CONTROLLER_PYTHON)
    parser.add_argument(
        "--gr00t-state-source",
        choices=("mujoco", "reference"),
        default="mujoco",
        help="State used for the next GR00T replan (default: closed-loop MuJoCo state)",
    )
    parser.add_argument(
        "--gr00t-velocity-source",
        choices=GR00T_VELOCITY_SOURCES,
        default="direct",
        help="MuJoCo velocity fed to GR00T: qvel/angvel or 20 ms state difference",
    )
    parser.add_argument(
        "--no-action-output-clip",
        action="store_true",
        help="Extrapolate normalized GR00T actions outside checkpoint q01/q99 bounds",
    )
    parser.add_argument(
        "--action-smoothing-sigma",
        type=float,
        default=DEFAULT_ACTION_SMOOTHING_SIGMA,
        help="Gaussian trajectory smoothing sigma in frames; 0 disables smoothing",
    )
    parser.add_argument(
        "--action-smoothing-mode",
        choices=ACTION_SMOOTHING_MODES,
        default=DEFAULT_ACTION_SMOOTHING_MODE,
        help="Trajectory smoothing method (default: bspline)",
    )
    parser.add_argument(
        "--action-smoothing-lambda",
        type=float,
        default=DEFAULT_ACTION_SMOOTHING_LAMBDA,
        help="B-spline curvature penalty; larger values smooth more",
    )
    parser.add_argument(
        "--actuator-delay-mode",
        choices=ACTUATOR_DELAY_MODES,
        default="none",
        help="Controller actuator delay; t2_eqds supports only none",
    )
    parser.add_argument(
        "--robot-control-url",
        default=DEFAULT_ROBOT_CONTROL_URL,
        help="Optional robot bridge URL, e.g. http://ROBOT_IP:8090",
    )
    parser.add_argument("--no-controller", action="store_true")
    parser.add_argument(
        "--no-native-mujoco-window",
        action="store_true",
        help="Run the controller without opening a native MuJoCo window",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--lazy", action="store_true", help="Load the checkpoint on first generate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = T2MotionRuntime(
        args.model_path,
        args.device,
        mjcf_path=args.mjcf_path,
        controller_onnx=None if args.no_controller else args.controller_onnx,
        controller_python=args.controller_python,
        gr00t_state_source=args.gr00t_state_source,
        gr00t_velocity_source=args.gr00t_velocity_source,
        clip_action_output=not args.no_action_output_clip,
        action_smoothing_sigma=args.action_smoothing_sigma,
        action_smoothing_mode=args.action_smoothing_mode,
        action_smoothing_lambda=args.action_smoothing_lambda,
        actuator_delay_mode=args.actuator_delay_mode,
        robot_control_url=args.robot_control_url,
        native_mujoco_window=not args.no_native_mujoco_window,
        eager=not args.lazy,
    )
    handler_type = type("T2WebHandler", (WebHandler,), {"runtime": runtime})
    server = ThreadingHTTPServer((args.host, args.port), handler_type)
    print(f"[t2-web] open http://{args.host}:{args.port}/", flush=True)
    print(f"[t2-web] checkpoint={runtime.model_path}", flush=True)
    print("[t2-web] simulate=true: GR00T -> T2 EQD ONNX -> MuJoCo native window", flush=True)
    print(
        "[t2-web] simulate=false: GR00T joints + root pose -> kinematic MJCF; no hardware",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[t2-web] shutting down", flush=True)
    finally:
        runtime.close()
        if runtime.controller is not None:
            runtime.controller.close()
        server.server_close()


if __name__ == "__main__":
    main()
