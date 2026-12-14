"""Standalone T2 recording-state and GR00T motion-token wire contracts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np


T2_STATE_DIM = 71
T2_STATE_SLICES = {
    "joint_pos": slice(0, 31),
    "joint_vel": slice(31, 62),
    "root_orientation_6d": slice(62, 68),
    "base_ang_vel": slice(68, 71),
}
T2_END_EFFECTOR_DIMS = {"hand": 6, "gripper": 1}
T2_HAND_STATE_DIMS = {
    f"{prefix}_{side}_{field}": dim
    for prefix, dim in T2_END_EFFECTOR_DIMS.items()
    for side in ("left", "right")
    for field in ("position", "velocity", "effort")
}
T2_VIDEO_KEYS = ("ego_view", "wrist_left", "wrist_right")
CONTROL_TO_POLICY = np.asarray(
    [
        0,
        2,
        9,
        16,
        1,
        3,
        10,
        17,
        4,
        11,
        18,
        5,
        12,
        19,
        25,
        6,
        13,
        20,
        26,
        7,
        14,
        21,
        27,
        8,
        15,
        22,
        28,
        23,
        29,
        24,
        30,
    ],
    dtype=np.int64,
)
DEFAULT_JOINT_POS_CONTROL = np.asarray(
    [
        0.0,
        0.0,
        0.2,
        -1.3,
        0.0,
        -0.5,
        0.0,
        0.0,
        0.0,
        0.2,
        1.3,
        0.0,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float32,
)
HAND_JOINT_NAMES = {
    side: tuple(
        f"hand_{side}_{joint}_joint"
        for joint in ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")
    )
    for side in ("left", "right")
}
REVO2_HAND_JOINT_NAMES = {
    side: tuple(
        f"{side}_{joint}_joint"
        for joint in (
            "thumb_proximal",
            "thumb_metacarpal",
            "index_proximal",
            "middle_proximal",
            "ring_proximal",
            "pinky_proximal",
        )
    )
    for side in ("left", "right")
}


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return array


def yaw_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _finite_array(quaternion, (4,), "quaternion")
    quaternion = quaternion / max(float(np.linalg.norm(quaternion)), 1.0e-12)
    scalar, axis_x, axis_y, axis_z = quaternion
    yaw = np.arctan2(
        2.0 * (scalar * axis_z + axis_x * axis_y),
        1.0 - 2.0 * (axis_y * axis_y + axis_z * axis_z),
    )
    return np.asarray((np.cos(yaw * 0.5), 0.0, 0.0, np.sin(yaw * 0.5)), dtype=np.float32)


def rotation_6d_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _finite_array(quaternion, (4,), "quaternion")
    quaternion = quaternion / max(float(np.linalg.norm(quaternion)), 1.0e-12)
    scalar, axis_x, axis_y, axis_z = quaternion
    return np.asarray(
        [
            1.0 - 2.0 * (axis_y * axis_y + axis_z * axis_z),
            2.0 * (axis_x * axis_y - scalar * axis_z),
            2.0 * (axis_x * axis_y + scalar * axis_z),
            1.0 - 2.0 * (axis_x * axis_x + axis_z * axis_z),
            2.0 * (axis_x * axis_z - scalar * axis_y),
            2.0 * (axis_y * axis_z + scalar * axis_x),
        ],
        dtype=np.float32,
    )


def _modality(configs: dict[str, Any], name: str) -> Any:
    config = configs.get(name)
    if config is None:
        return None
    offsets = config.get("delta_indices") if isinstance(config, dict) else config.delta_indices
    keys = config.get("modality_keys") if isinstance(config, dict) else config.modality_keys
    if not isinstance(offsets, (list, tuple)) or not isinstance(keys, (list, tuple)):
        raise ValueError(f"Policy {name!r} must declare delta_indices and modality_keys")
    deltas = tuple(int(offset) for offset in offsets)
    keys = tuple(str(key) for key in keys)
    if not deltas or not keys:
        raise ValueError(f"Policy {name!r} modality config cannot be empty")
    if any(offset > 0 for offset in deltas):
        raise ValueError(f"Policy {name!r} requests future observations: {deltas}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"Policy {name!r} contains duplicate modality keys")
    return deltas, keys


@dataclass(frozen=True)
class T2Gr00tObservationContract:
    """Checkpoint-declared T2 observation horizons and keys."""

    state_delta_indices: tuple[int, ...]
    state_keys: tuple[str, ...]
    video_delta_indices: tuple[int, ...]
    video_keys: tuple[str, ...]
    language_delta_indices: tuple[int, ...]
    language_keys: tuple[str, ...]
    state_validity_keys: tuple[str, ...] = ()

    @property
    def needs_video(self) -> bool:
        return bool(self.video_keys)

    @property
    def hand_state_keys(self) -> tuple[str, ...]:
        return tuple(key for key in self.state_keys if key in T2_HAND_STATE_DIMS)

    @property
    def needs_hand_state(self) -> bool:
        return bool(self.hand_state_keys)


def resolve_t2_gr00t_observation_contract(
    modality_configs: dict[str, Any],
    *,
    allow_eg2: bool = True,
) -> T2Gr00tObservationContract:
    """Accept legacy single-view and multiview checkpoints without changing their inputs."""
    state = _modality(modality_configs, "state")
    language = _modality(modality_configs, "language")
    video = _modality(modality_configs, "video")
    if state is None or language is None:
        raise ValueError("T2 GR00T policy must declare state and language modalities")
    state_deltas, state_keys = state
    hand_keys = {key for key, dim in T2_HAND_STATE_DIMS.items() if allow_eg2 or dim == 6}
    unsupported_state = set(state_keys) - set(T2_STATE_SLICES) - hand_keys
    if unsupported_state:
        raise ValueError(f"Unsupported T2 state keys: {sorted(unsupported_state)}")
    language_deltas, language_keys = language
    if len(language_deltas) != 1:
        raise ValueError("T2 live adapter requires one language timestep")
    video_deltas, video_keys = video if video is not None else ((), ())
    unsupported_video = set(video_keys) - set(T2_VIDEO_KEYS)
    if unsupported_video:
        raise ValueError(f"Unsupported T2 video keys: {sorted(unsupported_video)}")
    state_config = modality_configs["state"]
    validity_keys = (
        state_config.get("validity_keys")
        if isinstance(state_config, dict)
        else getattr(state_config, "validity_keys", None)
    ) or {}
    return T2Gr00tObservationContract(
        state_deltas,
        state_keys,
        video_deltas,
        video_keys,
        language_deltas,
        language_keys,
        tuple(key for key in state_keys if key in validity_keys),
    )


def make_t2_gr00t_observation(
    contract: T2Gr00tObservationContract,
    state_rows: np.ndarray,
    prompt: str,
    *,
    video_rows: dict[str, np.ndarray] | np.ndarray | None = None,
    hand_state_rows: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    """Pack independent RGB streams and state samples into the checkpoint's exact contract."""
    rows = _finite_array(state_rows, (len(contract.state_delta_indices), T2_STATE_DIM), "state")
    state = {}
    for key in contract.state_keys:
        if key in T2_STATE_SLICES:
            state[key] = rows[None, :, T2_STATE_SLICES[key]].copy()
        else:
            if hand_state_rows is None or key not in hand_state_rows:
                raise ValueError(
                    f"Checkpoint requires hand state {key!r}, but no rows were supplied"
                )
            state[key] = _finite_array(
                hand_state_rows[key],
                (len(contract.state_delta_indices), T2_HAND_STATE_DIMS[key]),
                key,
            )[None].copy()
    observation = {
        "state": state,
        "language": {
            key: [[str(prompt)] * len(contract.language_delta_indices)]
            for key in contract.language_keys
        },
    }
    if contract.needs_video:
        if not isinstance(video_rows, dict):
            if video_rows is None or len(contract.video_keys) != 1:
                raise ValueError("Checkpoint requires separate frames for every requested camera")
            video_rows = {contract.video_keys[0]: video_rows}
        videos = {}
        for key in contract.video_keys:
            if key not in video_rows:
                raise ValueError(f"Checkpoint requires camera {key!r}")
            images = np.asarray(video_rows[key])
            if (
                images.ndim != 4
                or images.shape[0] != len(contract.video_delta_indices)
                or images.shape[-1] != 3
                or not all(images.shape)
            ):
                raise ValueError(f"Expected {key} RGB rows (T, H, W, 3), got {images.shape}")
            videos[key] = images[None].astype(np.uint8, copy=False)
        observation["video"] = videos
    return observation


def encode_token(
    *,
    revision: int,
    base_state_seq: int,
    created_ns: int,
    prompt: str,
    motion_token: np.ndarray,
    hand_left: np.ndarray | None = None,
    hand_right: np.ndarray | None = None,
    gripper_left: np.ndarray | None = None,
    gripper_right: np.ndarray | None = None,
    reference_joint_pos_control: np.ndarray | None = None,
    observation_session_id: str = "",
    base_state_monotonic_ns: int = 0,
) -> bytes:
    """Serialize the existing booster.t2.token.v1 protocol consumed by the robot Portal."""
    if min(int(revision), int(base_state_seq), int(created_ns)) < 0:
        raise ValueError("Token revision, base_state_seq and created_ns must be non-negative")
    if gripper_left is None and gripper_right is None:
        prefix, left, right = "hand", hand_left, hand_right
    elif hand_left is None and hand_right is None:
        prefix, left, right = "gripper", gripper_left, gripper_right
    else:
        raise ValueError("VLA token must contain one pair of hand or gripper actions")
    shape = (40, T2_END_EFFECTOR_DIMS[prefix])
    value = {
        "protocol": "booster.t2.token.v1",
        "kind": "token",
        "schema": "t2.gr00t.motion_token.v1",
        "revision": int(revision),
        "base_state_seq": int(base_state_seq),
        "created_ns": int(created_ns),
        "observation_session_id": str(observation_session_id),
        "base_state_monotonic_ns": int(base_state_monotonic_ns),
        "prompt": str(prompt),
        "motion_token": _finite_array(motion_token, (40, 64), "motion_token").tolist(),
        f"{prefix}_left": _finite_array(left, shape, f"{prefix}_left").tolist(),
        f"{prefix}_right": _finite_array(right, shape, f"{prefix}_right").tolist(),
        "action_semantics": (
            "normalized_residual_about_reference"
            if reference_joint_pos_control is not None
            else "normalized_residual_about_default"
        ),
    }
    if reference_joint_pos_control is not None:
        value["reference_joint_pos_control"] = _finite_array(
            reference_joint_pos_control, (40, 31), "reference_joint_pos_control"
        ).tolist()
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
