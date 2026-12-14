#!/usr/bin/env python3
"""Run a recorded T2 episode through GR00T and roll it out in MuJoCo.

By default this is a closed-loop visual rollout: frames are read from the
dataset video, state is read from the live MuJoCo plant, and GR00T replans a
motion-token chunk periodically (``--replan-every``). The token is decoded by
the T2 kinematic decoder and EQD residual controller before being applied to
the MuJoCo plant. No ROS, ZMQ, or robot command path is involved.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
if str(BOOSTER_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOSTER_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from booster_deploy.inference import NativeTensorRTSession  # noqa: E402
from t2_motion_command_adapter import (  # noqa: E402
    CONTROL_TO_POLICY,
    POLICY_TO_CONTROL,
    TermMajorHistory,
    align_root_orientation_chunk,
    finite_difference_joint_velocity,
    make_proprio_row,
    pack_motion_command,
    quat_inverse_wxyz,
    quat_multiply_wxyz,
    rotation_6d_from_quat_wxyz,
    yaw_quat_wxyz,
)
from tasks.ufo_t2.robot_config import (  # noqa: E402
    T2_V1P2_DAMPING,
    T2_V1P2_DEFAULT_JOINT_POS,
    T2_V1P2_EFFORT_LIMIT,
    T2_V1P2_JOINT_NAMES,
    T2_V1P2_STIFFNESS,
)


DEFAULT_DATASET = BOOSTER_ROOT / "data/t2_onboard_20260828_172308"
DEFAULT_MODEL = REPO_ROOT / "checkpoints/t2_eqds_motion_token_from_gr00t_4x4090/checkpoint-20000"
DEFAULT_KIN_DECODER = (
    BOOSTER_ROOT
    / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_160000_kin_decoder.onnx"
)
DEFAULT_CONTROLLER = (
    BOOSTER_ROOT
    / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_125800_motion_token.onnx"
)
DEFAULT_MJCF = (
    BOOSTER_ROOT
    / "booster_deploy/retargeting/assets/robot_configs/t2/T2_v1p2_31dof/T2_v1p2_31dof_mjlab.xml"
)
STATE_OFFSETS = (-50, -40, -30, -20, -10, 0)
TOKEN_HORIZON = 40
TOKEN_DIM = 64
STATE_DIM = 99
# 680D command is frame-major for the joint portion: 10 x
# [31 joint positions, 31 joint velocities], followed by 10 x 6 relative
# root-orientation features.
MOTION_ROOT_OFFSET = 10 * 31 + 10 * 31


def _episode_paths(dataset_root: Path, episode_index: int) -> tuple[Path, Path, int]:
    """Resolve the episode parquet and matching video from metadata."""

    import pyarrow.parquet as pq

    metadata_files = sorted((dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    for metadata_file in metadata_files:
        table = pq.read_table(
            metadata_file,
            columns=[
                "episode_index",
                "data/chunk_index",
                "data/file_index",
                "videos/observation.images.ego_view/chunk_index",
                "videos/observation.images.ego_view/file_index",
            ],
        )
        for row in table.to_pylist():
            if int(row["episode_index"]) != episode_index:
                continue
            data_path = (
                dataset_root
                / "data"
                / f"chunk-{int(row['data/chunk_index']):03d}"
                / f"file-{int(row['data/file_index']):03d}.parquet"
            )
            video_path = (
                dataset_root
                / "videos/observation.images.ego_view"
                / f"chunk-{int(row['videos/observation.images.ego_view/chunk_index']):03d}"
                / f"file-{int(row['videos/observation.images.ego_view/file_index']):03d}.mp4"
            )
            if not data_path.is_file() or not video_path.is_file():
                raise FileNotFoundError(f"episode paths missing: {data_path}, {video_path}")
            return data_path, video_path, int(row["episode_index"])
    raise ValueError(
        f"episode_index={episode_index} was not found in {dataset_root / 'meta/episodes'}"
    )


def _load_episode(data_path: Path, *, dataset_root: Path) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    columns = [
        "observation.state",
        "action.motion_token",
        "telemetry.policy_motion_cmd",
        "telemetry.policy_robot_state",
        "frame_index",
        "task_index",
    ]
    table = pq.read_table(data_path, columns=columns)
    values = {
        "state": np.asarray(table["observation.state"].to_pylist(), dtype=np.float32),
        "recorded_token": np.asarray(table["action.motion_token"].to_pylist(), dtype=np.float32),
        "motion_cmd": np.asarray(
            table["telemetry.policy_motion_cmd"].to_pylist(), dtype=np.float32
        ),
        "policy_robot_state": np.asarray(
            table["telemetry.policy_robot_state"].to_pylist(), dtype=np.float32
        ),
        "frame_index": np.asarray(table["frame_index"].to_numpy(), dtype=np.int64),
        "task_index": np.asarray(table["task_index"].to_numpy(), dtype=np.int64),
    }
    if values["state"].ndim != 2 or values["state"].shape[1] != 71:
        raise ValueError(f"expected observation.state [T,71], got {values['state'].shape}")
    if values["recorded_token"].shape != (len(values["state"]), TOKEN_DIM):
        raise ValueError(
            f"expected action.motion_token [T,64], got {values['recorded_token'].shape}"
        )
    if values["motion_cmd"].shape != (len(values["state"]), 680):
        raise ValueError(
            f"expected telemetry.policy_motion_cmd [T,680], got {values['motion_cmd'].shape}"
        )
    if values["policy_robot_state"].shape != (len(values["state"]), 990):
        raise ValueError(
            "expected telemetry.policy_robot_state [T,990], "
            f"got {values['policy_robot_state'].shape}"
        )
    info = json.loads((dataset_root / "meta/info.json").read_text(encoding="utf-8"))
    state_names = info["features"]["observation.state"]["names"]
    policy_joint_names = [name.removeprefix("joint_pos.") for name in state_names[:31]]
    if len(set(policy_joint_names)) != 31:
        raise ValueError("meta/info.json does not contain 31 unique joint_pos names")
    control_indices = []
    for name in T2_V1P2_JOINT_NAMES:
        try:
            control_indices.append(policy_joint_names.index(name))
        except ValueError as exc:
            raise ValueError(f"dataset state is missing T2 joint {name!r}") from exc
    state_abs_policy = values["state"].copy()
    state_abs_policy[:, :31] += np.asarray(T2_V1P2_DEFAULT_JOINT_POS, dtype=np.float32)[
        CONTROL_TO_POLICY
    ]
    values["state_control"] = state_abs_policy[:, np.asarray(control_indices, dtype=np.int32)]
    values["state_control"] = np.concatenate(
        (
            values["state_control"],
            state_abs_policy[:, 31:62][:, np.asarray(control_indices, dtype=np.int32)],
            values["state"][:, 62:71],
        ),
        axis=1,
    )
    # The persisted motion command stores the first reference frame as the
    # first 31 policy-order values. Keep a control-order copy for residual
    # decoder target reconstruction.
    values["reference_control"] = values["motion_cmd"][:, :31][:, POLICY_TO_CONTROL]
    return values


def _read_video_frame(video_path: Path, frame_index: int) -> np.ndarray:
    import av

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if index == frame_index:
                image = frame.to_ndarray(format="rgb24")
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise ValueError(f"unexpected RGB frame: {image.shape} {image.dtype}")
                return image
    raise IndexError(f"video frame {frame_index} is outside {video_path}")


class _VideoReader:
    """Sequential video reader used to provide dataset RGB during rollout."""

    def __init__(self, path: Path) -> None:
        import av

        self.path = path
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.index = -1
        self.frame: np.ndarray | None = None

    def get(self, index: int) -> np.ndarray:
        if index < self.index:
            self.container.close()
            import av

            self.container = av.open(str(self.path))
            self.stream = self.container.streams.video[0]
            self.index = -1
        for frame in self.container.decode(self.stream):
            self.index += 1
            if self.index >= index:
                self.frame = frame.to_ndarray(format="rgb24")
                return self.frame
        if self.frame is None:
            raise IndexError(f"video frame {index} is unavailable")
        return self.frame

    def close(self) -> None:
        self.container.close()


def _observation(
    state: np.ndarray, image: np.ndarray, frame_index: int, prompt: str
) -> dict[str, dict[str, Any]]:
    rows = state[[max(0, frame_index + offset) for offset in STATE_OFFSETS]]
    return {
        "video": {"ego_view": image[None, None, ...]},
        "state": {
            "joint_pos": rows[None, :, 0:31],
            "joint_vel": rows[None, :, 31:62],
            "root_orientation_6d": rows[None, :, 62:68],
            "base_ang_vel": rows[None, :, 68:71],
        },
        "language": {"annotation.human.task_description": [[prompt]]},
    }


def _motion_command_observation(
    state: np.ndarray, frame_index: int, prompt: str
) -> dict[str, dict[str, Any]]:
    """Build the state-only observation declared by the motion-command checkpoint."""

    rows = state[[max(0, frame_index + offset) for offset in STATE_OFFSETS]]
    return {
        "state": {
            "joint_pos": rows[None, :, 0:31],
            "joint_vel": rows[None, :, 31:62],
            "root_orientation_6d": rows[None, :, 62:68],
            "base_ang_vel": rows[None, :, 68:71],
        },
        "language": {"annotation.human.task_description": [[prompt]]},
    }


def _gravity_from_quat(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz / max(float(np.linalg.norm(quat_wxyz)), 1e-8)
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    return rotation.T @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)


def _gravity_from_rot6d(rot6d: np.ndarray) -> np.ndarray:
    # T2 stores the first two columns of the rotation matrix flattened.
    columns = np.asarray(rot6d, dtype=np.float32).reshape(3, 2)
    first = columns[:, 0] / max(float(np.linalg.norm(columns[:, 0])), 1e-8)
    second = columns[:, 1] - first * float(np.dot(first, columns[:, 1]))
    second /= max(float(np.linalg.norm(second)), 1e-8)
    rotation = np.column_stack((first, second, np.cross(first, second)))
    return rotation.T @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)


def _rot6d_to_quat(rot6d: np.ndarray) -> np.ndarray:
    # The dataset convention is the first two matrix columns flattened.
    columns = np.asarray(rot6d, dtype=np.float32).reshape(3, 2)
    first = columns[:, 0] / max(float(np.linalg.norm(columns[:, 0])), 1e-8)
    second = columns[:, 1] - first * float(np.dot(first, columns[:, 1]))
    second /= max(float(np.linalg.norm(second)), 1e-8)
    third = np.cross(first, second)
    matrix = np.column_stack((first, second, third))
    # scipy's conversion handles all trace branches correctly; the previous
    # hand-written negative-trace branch could return a non-unit, wrong-axis
    # quaternion and render the robot upside down.
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(matrix).as_quat()
    return np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


class T2MuJoCoRollout:
    def __init__(
        self,
        mjcf_path: Path,
        *,
        viewer: bool,
        output_video: Path | None,
        freeze_root: bool,
        ground: bool,
    ) -> None:
        import mujoco

        self.mujoco = mujoco
        if viewer:
            import mujoco.viewer

        self._ground_xml: Path | None = None
        if ground:
            # The standalone T2 MJCF is a robot-only asset and has no floor.
            # Compile a temporary sibling XML with an explicit collision plane
            # so mesh paths remain relative to the original asset directory.
            xml = mjcf_path.read_text(encoding="utf-8")
            marker = "<worldbody>"
            if marker not in xml:
                raise ValueError(f"MJCF has no worldbody: {mjcf_path}")
            plane = (
                '  <geom name="offline_ground" type="plane" pos="0 0 0" '
                'size="20 20 0.05" contype="1" conaffinity="1" '
                'friction="1 0.005 0.0001" rgba="0.18 0.18 0.18 1"/>\n'
            )
            patched = xml.replace(marker, marker + "\n" + plane, 1)
            handle = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".xml",
                prefix=".t2_offline_ground_",
                dir=mjcf_path.parent,
                encoding="utf-8",
                delete=False,
            )
            handle.write(patched)
            handle.close()
            self._ground_xml = Path(handle.name)
            self.model = mujoco.MjModel.from_xml_path(str(self._ground_xml))
        else:
            self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.freeze_root = bool(freeze_root)
        self.ground = bool(ground)
        self._root_qpos = np.asarray([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        # Use an explicit free camera for deterministic offline renders.  The
        # renderer's implicit camera otherwise inherits a model-dependent
        # orientation and often produces a floor-only or side-on video.
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 2.9
        self.camera.azimuth = 135.0
        self.camera.elevation = -13.0
        self.camera.lookat[:] = (0.0, 0.0, 0.75)
        self.qpos_addresses = np.asarray(
            [
                int(
                    self.model.jnt_qposadr[
                        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                    ]
                )
                for name in T2_V1P2_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.joint_ids = np.asarray(
            [
                int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
                for name in T2_V1P2_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.qvel_addresses = np.asarray(
            [
                int(
                    self.model.jnt_dofadr[
                        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                    ]
                )
                for name in T2_V1P2_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data) if viewer else None
        self.renderer = mujoco.Renderer(self.model, height=448, width=544) if output_video else None
        self.video = None
        self.video_stream = None
        if output_video:
            import av

            output_video.parent.mkdir(parents=True, exist_ok=True)
            self.video = av.open(str(output_video), mode="w")
            self.video_stream = self.video.add_stream("libx264", rate=50)
            self.video_stream.width = 544
            self.video_stream.height = 448
            self.video_stream.pix_fmt = "yuv420p"

    def seed(self, state_row: np.ndarray) -> None:
        self.data.qpos[self.qpos_addresses] = state_row[:31]
        self.data.qpos[3:7] = _rot6d_to_quat(state_row[62:68])
        # The standalone MJCF has no recorded floating-base height.  For a
        # grounded rollout, place the current articulated posture on the
        # plane by measuring its lowest geometry instead of using a fixed z
        # guess (which can leave both feet suspended and cause an immediate
        # free-fall before contact is established).
        self.data.qpos[2] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        if self.ground:
            self.data.qpos[2] = max(0.0, -float(np.min(self.data.geom_xpos[:, 2])) + 1.0e-3)
        self.data.qvel[self.qvel_addresses] = state_row[31:62]
        # The collection state stores MuJoCo-compatible base angular velocity
        # in the final three fields. Preserve it for the first tracking step;
        # zeroing it changes the initial controller state.
        self.data.qvel[:3] = 0.0
        self.data.qvel[3:6] = state_row[68:71]
        self.mujoco.mj_forward(self.model, self.data)
        self._root_qpos = self.data.qpos[:7].copy()

    def state_feature(self, last_action: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                _gravity_from_quat(np.asarray(self.data.qpos[3:7], dtype=np.float32)),
                np.asarray(self.data.qvel[3:6], dtype=np.float32),
                np.asarray(self.data.qpos[self.qpos_addresses], dtype=np.float32)
                - np.asarray(T2_V1P2_DEFAULT_JOINT_POS, dtype=np.float32),
                np.asarray(self.data.qvel[self.qvel_addresses], dtype=np.float32),
                last_action,
            )
        ).astype(np.float32)

    def step(self, target: np.ndarray) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32).reshape(31)
        target = np.clip(
            target,
            self.model.jnt_range[self.joint_ids, 0],
            self.model.jnt_range[self.joint_ids, 1],
        )
        q = self.data.qpos[self.qpos_addresses]
        dq = self.data.qvel[self.qvel_addresses]
        stiffness = np.asarray(T2_V1P2_STIFFNESS, dtype=np.float64)
        damping = np.asarray(T2_V1P2_DAMPING, dtype=np.float64)
        limits = np.asarray(T2_V1P2_EFFORT_LIMIT, dtype=np.float64)
        self.data.ctrl[:] = np.clip(stiffness * (target - q) - damping * dq, -limits, limits)
        substeps = max(1, int(round(0.02 / self.model.opt.timestep)))
        for _ in range(substeps):
            self.mujoco.mj_step(self.model, self.data)
        if self.freeze_root:
            # The token/EQD policy is a joint controller, not a whole-body
            # floating-base stabilizer. Keep the base upright for visual
            # open-loop debugging instead of mistaking an uncontrolled fall
            # for a camera/orientation bug.
            self.data.qpos[:7] = self._root_qpos
            self.data.qvel[:6] = 0.0
            self.mujoco.mj_forward(self.model, self.data)
        if self.renderer is not None and self.video_stream is not None and self.video is not None:
            self.camera.lookat[:] = (
                float(self.data.qpos[0]),
                float(self.data.qpos[1]),
                max(float(self.data.qpos[2]) * 0.62, 0.55),
            )
            self.renderer.update_scene(self.data, camera=self.camera)
            import av

            for packet in self.video_stream.encode(
                av.VideoFrame.from_ndarray(self.renderer.render(), format="rgb24")
            ):
                self.video.mux(packet)
        if self.viewer is not None:
            self.viewer.sync()
        return target

    def render_pose(
        self,
        joint_pos_control: np.ndarray,
        root_quat_wxyz: np.ndarray,
        *,
        root_pos: np.ndarray | None = None,
    ) -> None:
        """Render a commanded pose without integrating dynamics.

        This is intentionally separate from :meth:`step`: command comparison
        should show the geometric difference between two 680D references,
        without a falling floating base obscuring the decoder error.
        """
        self.data.qpos[self.qpos_addresses] = np.asarray(joint_pos_control, dtype=np.float64)
        if root_pos is not None:
            self.data.qpos[:3] = np.asarray(root_pos, dtype=np.float64).reshape(3)
        self.data.qpos[3:7] = np.asarray(root_quat_wxyz, dtype=np.float64).reshape(4)
        self.data.qvel[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        if self.renderer is not None and self.video_stream is not None and self.video is not None:
            self.camera.lookat[:] = (
                float(self.data.qpos[0]),
                float(self.data.qpos[1]),
                max(float(self.data.qpos[2]) * 0.62, 0.55),
            )
            self.renderer.update_scene(self.data, camera=self.camera)
            import av

            for packet in self.video_stream.encode(
                av.VideoFrame.from_ndarray(self.renderer.render(), format="rgb24")
            ):
                self.video.mux(packet)
        if self.viewer is not None:
            self.viewer.sync()

    def close(self) -> None:
        if self.video is not None and self.video_stream is not None:
            for packet in self.video_stream.encode():
                self.video.mux(packet)
            self.video.close()
        if self.viewer is not None:
            self.viewer.close()
        if self._ground_xml is not None:
            self._ground_xml.unlink(missing_ok=True)


def _sim_gr00t_row(
    sim: T2MuJoCoRollout, last_action_policy: np.ndarray, yaw_inverse: np.ndarray
) -> np.ndarray:
    quat = np.asarray(sim.data.qpos[3:7], dtype=np.float32)
    canonical = quat_multiply_wxyz(yaw_inverse, quat)
    joint_pos_control = np.asarray(sim.data.qpos[sim.qpos_addresses], dtype=np.float32)
    joint_vel_control = np.asarray(sim.data.qvel[sim.qvel_addresses], dtype=np.float32)
    return np.concatenate(
        (
            joint_pos_control[CONTROL_TO_POLICY]
            - np.asarray(T2_V1P2_DEFAULT_JOINT_POS, dtype=np.float32)[CONTROL_TO_POLICY],
            joint_vel_control[CONTROL_TO_POLICY],
            rotation_6d_from_quat_wxyz(canonical),
            np.asarray(sim.data.qvel[3:6], dtype=np.float32),
        )
    ).astype(np.float32)


def _motion_command_chunk(action: dict[str, Any]) -> dict[str, np.ndarray]:
    """Validate and normalize one direct motion-command policy response."""

    expected = {
        "motion_joint_pos": (1, TOKEN_HORIZON, 31),
        "motion_joint_vel": (1, TOKEN_HORIZON, 31),
        "motion_root_orientation_6d": (1, TOKEN_HORIZON, 6),
        "motion_root_position": (1, TOKEN_HORIZON, 3),
    }
    if set(action) != set(expected):
        raise ValueError(
            "Motion-command checkpoint returned unexpected action keys: "
            f"expected {sorted(expected)}, got {sorted(action)}"
        )
    result: dict[str, np.ndarray] = {}
    for key, shape in expected.items():
        value = np.asarray(action[key], dtype=np.float32)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"Expected finite action.{key} shape {shape}, got {value.shape}")
        result[key] = value
    # The runtime intentionally uses position-consistent velocity.  The
    # checkpoint velocity remains recorded below for comparison/debugging.
    result["motion_joint_vel_model"] = result["motion_joint_vel"].copy()
    result["motion_joint_vel"] = finite_difference_joint_velocity(
        result["motion_joint_pos"][0], fps=50.0
    )[None]
    return result


def _run_motion_command_open_loop(
    *, args: argparse.Namespace, episode: dict[str, np.ndarray], video_path: Path
) -> None:
    """Execute a direct motion-command checkpoint against recorded state inputs.

    The selected video identifies the episode and its 50 Hz timeline.  The
    ``booster_t2_motion_command`` checkpoint has no video modality, so GR00T is
    deliberately teacher-forced with the recorded six-frame state history;
    MuJoCo state is used only by the downstream EQD tracking controller.
    """

    import gr00t
    import torch

    gr00t._patch_hf_local_first()
    gr00t._patch_mistral()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(
        embodiment_tag="booster_t2_motion_command",
        model_path=str(args.model_path.expanduser().resolve()),
        device=args.device,
    )
    if args.denoising_steps is not None:
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    controller_session = NativeTensorRTSession(
        args.controller_onnx.expanduser().resolve(),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    if args.output_video is None:
        args.output_video = Path("/tmp/t2_motion_command_open_loop.mp4")
    output_video = args.output_video.expanduser().resolve()
    output_command = args.output_command.expanduser().resolve()
    sim = T2MuJoCoRollout(
        args.mjcf.expanduser().resolve(),
        viewer=args.viewer,
        output_video=output_video,
        freeze_root=args.freeze_root,
        ground=args.ground,
    )
    start = args.frame_index
    total_steps = min(args.rollout_steps, len(episode["state"]) - start)
    if total_steps <= 0:
        raise ValueError("motion-command open-loop has no frames after --frame-index")
    execution_horizon = min(max(int(args.replan_every), 1), TOKEN_HORIZON)

    reference_joint_pos: list[np.ndarray] = []
    reference_joint_vel: list[np.ndarray] = []
    reference_joint_vel_model: list[np.ndarray] = []
    reference_root_orientation: list[np.ndarray] = []
    reference_root_position: list[np.ndarray] = []
    motion_commands: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    actual_joint_pos: list[np.ndarray] = []
    root_qpos: list[np.ndarray] = []
    projected_gravity: list[np.ndarray] = []
    source_frames: list[int] = []
    policy_calls = 0
    predicted: dict[str, np.ndarray] | None = None
    chunk_cursor = 0
    fall_step: int | None = None
    started_at = time.monotonic()
    try:
        sim.seed(episode["state_control"][start])
        initial_root_quat = np.asarray(sim.data.qpos[3:7], dtype=np.float32)
        initial_yaw_inverse = quat_inverse_wxyz(yaw_quat_wxyz(initial_root_quat))
        controller_history = TermMajorHistory()
        controller_history.load(episode["policy_robot_state"][start])
        # Preserve the recorded low-level history at the first step.  Future
        # controller rows are then generated from the simulated plant.

        for step in range(total_steps):
            source_frame = start + step
            if predicted is None or chunk_cursor >= execution_horizon:
                observation = _motion_command_observation(
                    episode["state"], source_frame, args.prompt
                )
                policy.check_observation(observation)
                action, _ = policy.get_action(observation)
                predicted = _motion_command_chunk(action)
                anchor = rotation_6d_from_quat_wxyz(
                    quat_multiply_wxyz(
                        initial_yaw_inverse,
                        np.asarray(sim.data.qpos[3:7], dtype=np.float32),
                    )
                )
                predicted["motion_root_orientation_6d"] = align_root_orientation_chunk(
                    predicted["motion_root_orientation_6d"], anchor[None]
                )
                chunk_cursor = 0
                policy_calls += 1
                print(
                    f"[T2 motion-command open-loop] inference={policy_calls} "
                    f"step={step}/{total_steps} source_frame={source_frame}",
                    flush=True,
                )

            window = np.minimum(chunk_cursor + np.arange(10, dtype=np.int64), TOKEN_HORIZON - 1)
            root_quat = np.asarray(sim.data.qpos[3:7], dtype=np.float32)
            canonical_root = quat_multiply_wxyz(initial_yaw_inverse, root_quat)
            motion_command = pack_motion_command(
                predicted["motion_joint_pos"][0, window],
                predicted["motion_joint_vel"][0, window],
                predicted["motion_root_orientation_6d"][0, window],
                canonical_root,
            )
            state_input = controller_history.value()[None]
            (raw_residual,) = controller_session.run(
                ["output"],
                {"motion_cmd": motion_command[None], "robot_state": state_input},
            )
            residual = np.asarray(raw_residual, dtype=np.float32).reshape(31).clip(-10.0, 10.0)
            scale = (
                0.25
                * np.asarray(T2_V1P2_EFFORT_LIMIT, dtype=np.float32)
                / np.asarray(T2_V1P2_STIFFNESS, dtype=np.float32)
            )
            target = (
                predicted["motion_joint_pos"][0, chunk_cursor][POLICY_TO_CONTROL]
                + residual[POLICY_TO_CONTROL] * scale
            )
            applied_target = sim.step(target)
            actual = np.asarray(sim.data.qpos[sim.qpos_addresses], dtype=np.float32).copy()
            gravity = _gravity_from_quat(np.asarray(sim.data.qpos[3:7], dtype=np.float32))
            reference_joint_pos.append(predicted["motion_joint_pos"][0, chunk_cursor].copy())
            reference_joint_vel.append(predicted["motion_joint_vel"][0, chunk_cursor].copy())
            reference_joint_vel_model.append(
                predicted["motion_joint_vel_model"][0, chunk_cursor].copy()
            )
            reference_root_orientation.append(
                predicted["motion_root_orientation_6d"][0, chunk_cursor].copy()
            )
            reference_root_position.append(
                predicted["motion_root_position"][0, chunk_cursor].copy()
            )
            motion_commands.append(motion_command.copy())
            residuals.append(residual.copy())
            targets.append(np.asarray(applied_target, dtype=np.float32).copy())
            actual_joint_pos.append(actual)
            root_qpos.append(np.asarray(sim.data.qpos[:7], dtype=np.float32).copy())
            projected_gravity.append(gravity)
            source_frames.append(source_frame)
            upright = float(sim.data.qpos[2]) >= 0.55 and float(-gravity[2]) >= np.cos(
                np.deg2rad(60.0)
            )
            if not upright and fall_step is None:
                fall_step = step
            controller_history.push(
                make_proprio_row(
                    gravity,
                    np.asarray(sim.data.qvel[3:6], dtype=np.float32),
                    actual,
                    np.asarray(sim.data.qvel[sim.qvel_addresses], dtype=np.float32),
                    residual,
                )
            )
            chunk_cursor += 1
    finally:
        sim.close()
        controller_session.close()
        close_policy = getattr(policy, "close", None)
        if callable(close_policy):
            close_policy()

    output_command.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_command,
        source_frame=np.asarray(source_frames, dtype=np.int64),
        reference_joint_pos_policy=np.asarray(reference_joint_pos, dtype=np.float32),
        reference_joint_vel_policy=np.asarray(reference_joint_vel, dtype=np.float32),
        reference_joint_vel_model_policy=np.asarray(reference_joint_vel_model, dtype=np.float32),
        reference_root_orientation_6d=np.asarray(reference_root_orientation, dtype=np.float32),
        reference_root_position=np.asarray(reference_root_position, dtype=np.float32),
        motion_command=np.asarray(motion_commands, dtype=np.float32),
        residual_action_policy=np.asarray(residuals, dtype=np.float32),
        target_joint_pos_control=np.asarray(targets, dtype=np.float32),
        actual_joint_pos_control=np.asarray(actual_joint_pos, dtype=np.float32),
        root_qpos=np.asarray(root_qpos, dtype=np.float32),
        projected_gravity=np.asarray(projected_gravity, dtype=np.float32),
    )
    root_array = np.asarray(root_qpos, dtype=np.float32)
    gravity_array = np.asarray(projected_gravity, dtype=np.float32)
    summary = {
        "mode": "motion_command_video_teacher_forced_open_loop",
        "episode_index": args.episode_index,
        "start_frame": start,
        "steps": total_steps,
        "control_hz": 50.0,
        "execution_horizon": execution_horizon,
        "policy_calls": policy_calls,
        "model_path": str(args.model_path.expanduser().resolve()),
        "embodiment_tag": "booster_t2_motion_command",
        "input_video": str(video_path.expanduser().resolve()),
        "video_used_by_policy": False,
        "state_source": "recorded observation.state (teacher-forced open-loop)",
        "prompt": args.prompt,
        "joint_velocity_source": "finite_difference_position_at_50hz",
        "controller_onnx": str(args.controller_onnx.expanduser().resolve()),
        "output_video": str(output_video),
        "output_command": str(output_command),
        "root_frozen": bool(args.freeze_root),
        "ground": bool(args.ground),
        "fell": fall_step is not None,
        "fall_step": fall_step,
        "fall_time_s": None if fall_step is None else (fall_step + 1) / 50.0,
        "minimum_root_height_m": float(np.min(root_array[:, 2])),
        "final_root_height_m": float(root_array[-1, 2]),
        "final_upright_score": float(-gravity_array[-1, 2]),
        "max_abs_residual": float(np.max(np.abs(np.asarray(residuals)))),
        "mean_abs_target_tracking_error_rad": float(
            np.mean(
                np.abs(
                    np.asarray(actual_joint_pos, dtype=np.float32)
                    - np.asarray(targets, dtype=np.float32)
                )
            )
        ),
        "wall_time_s": time.monotonic() - started_at,
    }
    if args.metrics_output is not None:
        metrics_path = args.metrics_output.expanduser().resolve()
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        summary["metrics_output"] = str(metrics_path)
    print(json.dumps(summary, indent=2), flush=True)


def _run_closed_loop(
    *, args: argparse.Namespace, episode: dict[str, np.ndarray], video_path: Path
) -> None:
    """Render three matched low-level control paths for one episode.

    The original-command branch is deliberately independent of GR00T. The
    two predicted branches share each GR00T token chunk, so differences are
    attributable to the residual/base-command choice rather than stochastic
    replanning. GR00T observations are taken from the decoded-command branch's
    live MuJoCo state.
    """
    import gr00t
    import torch

    gr00t._patch_hf_local_first()
    gr00t._patch_mistral()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(
        embodiment_tag="new_embodiment",
        model_path=str(args.model_path.expanduser().resolve()),
        device=args.device,
    )
    if args.denoising_steps is not None:
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    kin_decoder = NativeTensorRTSession(
        args.kin_decoder_onnx.expanduser().resolve(),
        input_shapes={"tokens_flat": (1, TOKEN_DIM)},
        output_shapes={"output": (1, 680)},
    )
    controller = NativeTensorRTSession(
        args.controller_onnx.expanduser().resolve(),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    if args.output_video is None:
        raise ValueError("closed-loop comparison requires --output-video")
    output_video = args.output_video.expanduser().resolve()
    tempdir = tempfile.TemporaryDirectory(prefix="t2_compare_")
    branch_paths = {
        "original": Path(tempdir.name) / "original_motion_command.mp4",
        "pred_residual_original": Path(tempdir.name) / "pred_token_residual_plus_original.mp4",
        "pred_residual_decoded": Path(tempdir.name) / "pred_token_residual_plus_decoded.mp4",
    }
    sims = [
        T2MuJoCoRollout(
            args.mjcf.expanduser().resolve(),
            viewer=args.viewer,
            output_video=branch_paths["original"],
            freeze_root=args.freeze_root,
            ground=args.ground,
        ),
        T2MuJoCoRollout(
            args.mjcf.expanduser().resolve(),
            viewer=False,
            output_video=branch_paths["pred_residual_original"],
            freeze_root=args.freeze_root,
            ground=args.ground,
        ),
        T2MuJoCoRollout(
            args.mjcf.expanduser().resolve(),
            viewer=False,
            output_video=branch_paths["pred_residual_decoded"],
            freeze_root=args.freeze_root,
            ground=args.ground,
        ),
    ]
    reader = _VideoReader(video_path)
    last_actions = [np.zeros(31, dtype=np.float32) for _ in sims]
    token_chunk: np.ndarray | None = None
    token_index = 0
    try:
        initial_state = episode["state_control"][args.frame_index]
        for sim in sims:
            sim.seed(initial_state)
        sim_decoded = sims[2]
        initial_yaw = yaw_quat_wxyz(np.asarray(sim_decoded.data.qpos[3:7], dtype=np.float32))
        yaw_inverse = quat_inverse_wxyz(initial_yaw)
        row71 = _sim_gr00t_row(sim_decoded, last_actions[2], yaw_inverse)
        gr00t_history = [row71.copy() for _ in range(6)]
        low_histories = [None, TermMajorHistory(), TermMajorHistory()]
        row99 = make_proprio_row(
            _gravity_from_quat(np.asarray(sim_decoded.data.qpos[3:7], dtype=np.float32)),
            np.asarray(sim_decoded.data.qvel[3:6], dtype=np.float32),
            np.asarray(sim_decoded.data.qpos[sim_decoded.qpos_addresses], dtype=np.float32),
            np.asarray(sim_decoded.data.qvel[sim_decoded.qvel_addresses], dtype=np.float32),
            last_actions[2],
        )
        for history in low_histories[1:]:
            for _ in range(10):
                history.push(row99)
        scale = (
            0.25
            * np.asarray(T2_V1P2_EFFORT_LIMIT, dtype=np.float32)
            / np.asarray(T2_V1P2_STIFFNESS, dtype=np.float32)
        )
        for step in range(args.rollout_steps):
            if token_chunk is None or token_index >= min(args.replan_every, TOKEN_HORIZON):
                image = reader.get(args.frame_index + step)
                rows = np.stack(gr00t_history, axis=0)
                observation = {
                    "video": {"ego_view": image[None, None, ...]},
                    "state": {
                        "joint_pos": rows[None, :, 0:31],
                        "joint_vel": rows[None, :, 31:62],
                        "root_orientation_6d": rows[None, :, 62:68],
                        "base_ang_vel": rows[None, :, 68:71],
                    },
                    "language": {"annotation.human.task_description": [[args.prompt]]},
                }
                policy.check_observation(observation)
                actions, _ = policy.get_action(observation)
                token_chunk = np.asarray(actions["motion_token"], dtype=np.float32).reshape(
                    TOKEN_HORIZON, TOKEN_DIM
                )
                token_index = 0
                print(
                    f"[T2 closed-loop] replan step={step} video_frame={args.frame_index + step}",
                    flush=True,
                )
            (decoded_cmd,) = kin_decoder.run(
                ["output"], {"tokens_flat": token_chunk[token_index][None]}
            )
            decoded_cmd = np.asarray(decoded_cmd, dtype=np.float32).reshape(1, 680)
            original_cmd = episode["motion_cmd"][
                min(args.frame_index + step, len(episode["motion_cmd"]) - 1)
            ].astype(np.float32, copy=False)

            # 1) Recorded/original motion command directly to PD.
            sims[0].step(original_cmd[:31][POLICY_TO_CONTROL])

            # 2) Predicted token drives the residual controller, but the
            # residual is added to the recorded/original reference command.
            state_input = low_histories[1].value()[None]
            (residual_original,) = controller.run(
                ["output"], {"motion_cmd": decoded_cmd, "robot_state": state_input}
            )
            residual_original = np.asarray(residual_original, dtype=np.float32).reshape(31)
            target_original_plus_residual = (
                original_cmd[:31][POLICY_TO_CONTROL] + residual_original[POLICY_TO_CONTROL] * scale
            )
            sims[1].step(target_original_plus_residual)

            # 3) Predicted token drives both the residual and decoded
            # reference command (the normal robot-side chain).
            state_input = low_histories[2].value()[None]
            (residual_decoded,) = controller.run(
                ["output"], {"motion_cmd": decoded_cmd, "robot_state": state_input}
            )
            residual_decoded = np.asarray(residual_decoded, dtype=np.float32).reshape(31)
            target_decoded_plus_residual = (
                decoded_cmd[0, :31][POLICY_TO_CONTROL] + residual_decoded[POLICY_TO_CONTROL] * scale
            )
            sims[2].step(target_decoded_plus_residual)

            # Keep the two EQD histories branch-local. The first branch has no
            # residual input and therefore does not need an EQD history.
            for branch_index, residual in ((1, residual_original), (2, residual_decoded)):
                last_actions[branch_index] = residual
                branch_sim = sims[branch_index]
                low_histories[branch_index].push(
                    make_proprio_row(
                        _gravity_from_quat(np.asarray(branch_sim.data.qpos[3:7], dtype=np.float32)),
                        np.asarray(branch_sim.data.qvel[3:6], dtype=np.float32),
                        np.asarray(
                            branch_sim.data.qpos[branch_sim.qpos_addresses], dtype=np.float32
                        ),
                        np.asarray(
                            branch_sim.data.qvel[branch_sim.qvel_addresses], dtype=np.float32
                        ),
                        residual,
                    )
                )
            gr00t_history.append(_sim_gr00t_row(sim_decoded, residual_decoded, yaw_inverse))
            del gr00t_history[:-6]
            token_index += 1
    finally:
        reader.close()
        for sim in sims:
            sim.close()
        kin_decoder.close()
        controller.close()
        # Gr00tPolicy currently does not expose a close() method; release it
        # opportunistically when running against a wrapper that does.
        close_policy = getattr(policy, "close", None)
        if callable(close_policy):
            close_policy()

    # Keep all three camera streams synchronized and make a single artifact
    # that can be inspected without opening three players.
    output_video.parent.mkdir(parents=True, exist_ok=True)
    filter_complex = (
        "[0:v]drawtext=text='original motion_command':x=8:y=8:fontsize=18:"
        "fontcolor=white:box=1:boxcolor=black@0.6[a];"
        "[1:v]drawtext=text='pred token + residual + original':x=8:y=8:fontsize=18:"
        "fontcolor=white:box=1:boxcolor=black@0.6[b];"
        "[2:v]drawtext=text='pred token + residual + decoded':x=8:y=8:fontsize=18:"
        "fontcolor=white:box=1:boxcolor=black@0.6[c];"
        "[a][b][c]hstack=inputs=3:shortest=1[v]"
    )
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(branch_paths["original"]),
                "-i",
                str(branch_paths["pred_residual_original"]),
                "-i",
                str(branch_paths["pred_residual_decoded"]),
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(output_video),
            ],
            check=True,
        )
    finally:
        tempdir.cleanup()
    print(
        json.dumps(
            {
                "mode": "three_way_comparison",
                "rollout_steps": args.rollout_steps,
                "replan_every": args.replan_every,
                "video_output": str(output_video),
                "branches_left_to_right": [
                    "original_motion_command_to_pd",
                    "predicted_token_residual_plus_original_motion_command_to_pd",
                    "predicted_token_residual_plus_decoded_motion_command_to_pd",
                ],
            },
            indent=2,
        ),
        flush=True,
    )


def _run_motion_command_comparison(
    *, args: argparse.Namespace, episode: dict[str, np.ndarray]
) -> None:
    """Render original and token-reconstructed command poses for an episode."""
    if args.output_video is None:
        raise ValueError("command comparison requires --output-video")
    output_video = args.output_video.expanduser().resolve()
    kin_decoder = NativeTensorRTSession(
        args.kin_decoder_onnx.expanduser().resolve(),
        input_shapes={"tokens_flat": (1, TOKEN_DIM)},
        output_shapes={"output": (1, 680)},
    )
    tempdir = tempfile.TemporaryDirectory(prefix="t2_command_compare_")
    original_path = Path(tempdir.name) / "original_motion_command.mp4"
    reconstructed_path = Path(tempdir.name) / "token_reconstructed_motion_command.mp4"
    sims = [
        T2MuJoCoRollout(
            args.mjcf.expanduser().resolve(),
            viewer=args.viewer,
            output_video=original_path,
            freeze_root=False,
            ground=args.ground,
        ),
        T2MuJoCoRollout(
            args.mjcf.expanduser().resolve(),
            viewer=False,
            output_video=reconstructed_path,
            freeze_root=False,
            ground=args.ground,
        ),
    ]
    try:
        start = args.frame_index
        initial_state = episode["state_control"][start]
        for sim in sims:
            sim.seed(initial_state)
        # motion_cmd does not contain root translation. Keep the initial
        # measured/seeded translation, while applying each command's first
        # relative root orientation to the corresponding observed anchor.
        root_pos = np.asarray(sims[0].data.qpos[:3], dtype=np.float64).copy()
        for index in range(start, len(episode["state"])):
            original_cmd = np.asarray(episode["motion_cmd"][index], dtype=np.float32)
            (reconstructed_cmd,) = kin_decoder.run(
                ["output"],
                {
                    "tokens_flat": np.asarray(episode["recorded_token"][index], dtype=np.float32)[
                        None
                    ]
                },
            )
            reconstructed_cmd = np.asarray(reconstructed_cmd, dtype=np.float32).reshape(680)
            anchor_quat = _rot6d_to_quat(episode["state"][index, 62:68])
            original_root = quat_multiply_wxyz(
                anchor_quat,
                _rot6d_to_quat(original_cmd[MOTION_ROOT_OFFSET : MOTION_ROOT_OFFSET + 6]),
            )
            reconstructed_root = quat_multiply_wxyz(
                anchor_quat,
                _rot6d_to_quat(reconstructed_cmd[MOTION_ROOT_OFFSET : MOTION_ROOT_OFFSET + 6]),
            )
            sims[0].render_pose(
                original_cmd[:31][POLICY_TO_CONTROL], original_root, root_pos=root_pos
            )
            sims[1].render_pose(
                reconstructed_cmd[:31][POLICY_TO_CONTROL],
                reconstructed_root,
                root_pos=root_pos,
            )
            if (index - start) % 100 == 0:
                print(f"[T2 command-compare] frame={index}", flush=True)
    finally:
        for sim in sims:
            sim.close()
        kin_decoder.close()

    filter_complex = (
        "[0:v]drawtext=text='original motion_command first frame':x=8:y=8:fontsize=20:"
        "fontcolor=white:box=1:boxcolor=black@0.6[a];"
        "[1:v]drawtext=text='motion_token reconstructed command first frame':x=8:y=8:fontsize=20:"
        "fontcolor=white:box=1:boxcolor=black@0.6[b];"
        "[a][b]hstack=inputs=2:shortest=1[v]"
    )
    try:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(original_path),
                "-i",
                str(reconstructed_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(output_video),
            ],
            check=True,
        )
    finally:
        tempdir.cleanup()
    print(
        json.dumps(
            {
                "mode": "motion_command_first_frame_comparison",
                "frames": len(episode["state"]) - args.frame_index,
                "video_output": str(output_video),
                "left": "original_motion_command_first_frame_to_mujoco_pose",
                "right": "recorded_motion_token_to_kin_decoder_first_frame_to_mujoco_pose",
                "root": "not_frozen; command-relative orientation applied, translation held at initial seed",
            },
            indent=2,
        ),
        flush=True,
    )


def _run_recorded_command_tracking(
    *, args: argparse.Namespace, episode: dict[str, np.ndarray]
) -> None:
    """Track recorded 680D motion commands with the EQD controller in MuJoCo.

    This path intentionally bypasses GR00T and the kinematic decoder.  The
    parquet command is already the server-side motion-command output, so the
    only learned component exercised here is the low-level EQD tracking
    controller.
    """
    if args.output_video is None:
        args.output_video = Path("/tmp/t2_recorded_motion_command_tracking.mp4")
    output_video = args.output_video.expanduser().resolve()
    controller = NativeTensorRTSession(
        args.controller_onnx.expanduser().resolve(),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    sim = T2MuJoCoRollout(
        args.mjcf.expanduser().resolve(),
        viewer=args.viewer,
        output_video=output_video,
        freeze_root=args.freeze_root,
        ground=args.ground,
    )
    history = TermMajorHistory()
    scale = (
        0.25
        * np.asarray(T2_V1P2_EFFORT_LIMIT, dtype=np.float32)
        / np.asarray(T2_V1P2_STIFFNESS, dtype=np.float32)
    )
    commands = episode["motion_cmd"]
    end = min(len(commands) - args.frame_index, args.rollout_steps)
    if end <= 0:
        raise ValueError("recorded command tracking has no frames after --frame-index")
    tracking_errors: list[np.ndarray] = []
    command_errors: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    try:
        sim.seed(episode["state_control"][args.frame_index])
        # Reuse the recorded policy history for the first inference. It is a
        # term-major 10-frame buffer, not just a single current-state row.
        history.load(episode["policy_robot_state"][args.frame_index])

        for step in range(end):
            command = np.asarray(commands[args.frame_index + step], dtype=np.float32)
            if command.shape != (680,) or not np.isfinite(command).all():
                raise ValueError(
                    f"invalid motion command at frame {args.frame_index + step}: {command.shape}"
                )
            (raw_action,) = controller.run(
                ["output"],
                {"motion_cmd": command[None], "robot_state": history.value()[None]},
            )
            residual = np.asarray(raw_action, dtype=np.float32).reshape(31).clip(-10.0, 10.0)
            target = command[:31][POLICY_TO_CONTROL] + residual[POLICY_TO_CONTROL] * scale
            applied_target = sim.step(target)
            actual = np.asarray(sim.data.qpos[sim.qpos_addresses], dtype=np.float32)
            tracking_errors.append(actual - applied_target)
            command_errors.append(actual - command[:31][POLICY_TO_CONTROL])
            residuals.append(residual)
            history.push(
                make_proprio_row(
                    _gravity_from_quat(np.asarray(sim.data.qpos[3:7], dtype=np.float32)),
                    np.asarray(sim.data.qvel[3:6], dtype=np.float32),
                    actual,
                    np.asarray(sim.data.qvel[sim.qvel_addresses], dtype=np.float32),
                    residual,
                )
            )
            if step == 0 or step == end - 1 or (step + 1) % 50 == 0:
                print(
                    f"[T2 command tracking] step={step + 1}/{end} "
                    f"target_err_rms={np.sqrt(np.mean(tracking_errors[-1] ** 2)):.5f} "
                    f"residual_max={np.max(np.abs(residual)):.4f}",
                    flush=True,
                )
    finally:
        sim.close()
        controller.close()

    error = np.concatenate(tracking_errors) if tracking_errors else np.zeros(0, dtype=np.float32)
    summary = {
        "mode": "recorded_motion_command_tracking",
        "episode_index": args.episode_index,
        "start_frame": args.frame_index,
        "steps": end,
        "controller_onnx": str(args.controller_onnx.expanduser().resolve()),
        "video_output": str(output_video),
        "target_error_rms": float(np.sqrt(np.mean(error**2))) if error.size else None,
        "target_error_max_abs": float(np.max(np.abs(error))) if error.size else None,
        "command_error_rms": float(np.sqrt(np.mean(np.concatenate(command_errors) ** 2)))
        if command_errors
        else None,
        "command_error_max_abs": float(np.max(np.abs(np.concatenate(command_errors))))
        if command_errors
        else None,
        "residual_max_abs": float(np.max(np.abs(np.asarray(residuals)))) if residuals else None,
        "root_frozen": bool(args.freeze_root),
        "ground": bool(args.ground),
    }
    if args.metrics_output is not None:
        metrics_path = args.metrics_output.expanduser().resolve()
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        summary["metrics_output"] = str(metrics_path)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--prompt", default="put all the controllers into the blue bag")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--kin-decoder-onnx",
        "--decoder-onnx",
        dest="kin_decoder_onnx",
        type=Path,
        default=DEFAULT_KIN_DECODER,
    )
    parser.add_argument("--controller-onnx", type=Path, default=DEFAULT_CONTROLLER)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--denoising-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=200,
        help="Number of MuJoCo control steps for the closed-loop rollout.",
    )
    parser.add_argument(
        "--replan-every",
        type=int,
        default=20,
        help="Request a new GR00T motion-token chunk every N MuJoCo steps.",
    )
    parser.add_argument(
        "--closed-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use dataset video + live MuJoCo state closed-loop rollout (default: true).",
    )
    parser.add_argument(
        "--command-compare",
        action="store_true",
        help="Render original vs recorded-token-reconstructed motion-command first frames for the full episode.",
    )
    parser.add_argument(
        "--recorded-command-tracking",
        action="store_true",
        help="Feed recorded telemetry.policy_motion_cmd through the EQD tracking controller in MuJoCo.",
    )
    parser.add_argument(
        "--motion-command-open-loop",
        action="store_true",
        help=(
            "Run booster_t2_motion_command directly from recorded state/video timeline, "
            "then execute its motion commands through EQD in MuJoCo."
        ),
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        help="Optional JSON path for recorded-command tracking metrics.",
    )
    parser.add_argument(
        "--freeze-root",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep the floating base fixed/upright for debugging (default: false).",
    )
    parser.add_argument(
        "--ground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add a collision/rendering ground plane to the robot-only MJCF (default: true).",
    )
    parser.add_argument("--output-video", type=Path)
    parser.add_argument(
        "--output-token", type=Path, default=Path("/tmp/t2_offline_motion_token.npz")
    )
    parser.add_argument(
        "--output-command",
        type=Path,
        default=Path("/tmp/t2_motion_command_open_loop.npz"),
        help="NPZ path for generated command/reference/controller traces.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Headless video rendering should use EGL unless the caller explicitly
    # selected another MuJoCo backend.
    if args.output_video and not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.frame_index < 0 or args.denoising_steps == 0:
        raise ValueError("frame index must be non-negative and denoising steps must be positive")

    data_path, video_path, _ = _episode_paths(
        args.dataset_root.expanduser().resolve(), args.episode_index
    )
    dataset_root = args.dataset_root.expanduser().resolve()
    episode = _load_episode(data_path, dataset_root=dataset_root)
    if args.frame_index >= len(episode["state"]):
        raise ValueError(
            f"frame-index={args.frame_index} outside episode length {len(episode['state'])}"
        )
    if args.command_compare:
        _run_motion_command_comparison(args=args, episode=episode)
        return
    if args.recorded_command_tracking:
        _run_recorded_command_tracking(args=args, episode=episode)
        return
    if args.motion_command_open_loop:
        if args.rollout_steps <= 0:
            raise ValueError("--rollout-steps must be positive")
        if args.replan_every <= 0:
            raise ValueError("--replan-every must be positive")
        if args.model_path is None:
            raise ValueError("--model-path is required for --motion-command-open-loop")
        _run_motion_command_open_loop(args=args, episode=episode, video_path=video_path)
        return

    image = _read_video_frame(video_path, args.frame_index)

    if args.closed_loop:
        if args.replan_every <= 0:
            raise ValueError("--replan-every must be positive")
        if args.rollout_steps <= 0:
            raise ValueError("--rollout-steps must be positive")
        if args.output_video is None:
            args.output_video = Path("/tmp/t2_closed_loop_rollout.mp4")
        _run_closed_loop(args=args, episode=episode, video_path=video_path)
        return

    import gr00t

    gr00t._patch_hf_local_first()
    gr00t._patch_mistral()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    policy = Gr00tPolicy(
        embodiment_tag="new_embodiment",
        model_path=str(args.model_path.expanduser().resolve()),
        device=args.device,
    )
    if args.denoising_steps is not None:
        if args.denoising_steps <= 0:
            raise ValueError("--denoising-steps must be positive")
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
    observation = _observation(episode["state"], image, args.frame_index, args.prompt)
    policy.check_observation(observation)
    np.random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    actions, _ = policy.get_action(observation)
    token = np.asarray(actions["motion_token"], dtype=np.float32).reshape(
        1, TOKEN_HORIZON, TOKEN_DIM
    )[0]
    hands = {
        "hand_left": np.asarray(actions["hand_left"], dtype=np.float32).reshape(
            1, TOKEN_HORIZON, 6
        )[0],
        "hand_right": np.asarray(actions["hand_right"], dtype=np.float32).reshape(
            1, TOKEN_HORIZON, 6
        )[0],
    }
    if not np.isfinite(token).all():
        raise ValueError("GR00T motion token contains non-finite values")
    args.output_token.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_token, motion_token=token, **hands)

    kin_decoder = NativeTensorRTSession(
        args.kin_decoder_onnx.expanduser().resolve(),
        input_shapes={"tokens_flat": (1, TOKEN_DIM)},
        output_shapes={"output": (1, 680)},
    )
    controller = NativeTensorRTSession(
        args.controller_onnx.expanduser().resolve(),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    sim = T2MuJoCoRollout(
        args.mjcf.expanduser().resolve(),
        viewer=args.viewer,
        output_video=args.output_video,
        freeze_root=args.freeze_root,
        ground=args.ground,
    )
    last_action = np.zeros(31, dtype=np.float32)
    try:
        sim.seed(episode["state_control"][args.frame_index])
        history = TermMajorHistory()
        history.load(episode["policy_robot_state"][args.frame_index])
        scale = (
            0.25
            * np.asarray(T2_V1P2_EFFORT_LIMIT, dtype=np.float32)
            / np.asarray(T2_V1P2_STIFFNESS, dtype=np.float32)
        )
        for index, token_row in enumerate(token):
            state_input = history.value()[None]
            (motion_cmd,) = kin_decoder.run(["output"], {"tokens_flat": token_row[None]})
            motion_cmd = np.asarray(motion_cmd, dtype=np.float32).reshape(1, 680)
            recorded_cmd = episode["motion_cmd"][
                min(args.frame_index + index, len(episode["motion_cmd"]) - 1)
            ]
            if index == 0:
                print(
                    f"[T2 offline] kin-vs-recorded motion_cmd l2="
                    f"{np.linalg.norm(motion_cmd[0] - recorded_cmd):.6f} "
                    f"max={np.max(np.abs(motion_cmd[0] - recorded_cmd)):.6f}",
                    flush=True,
                )
            (normalized_action,) = controller.run(
                ["output"], {"motion_cmd": motion_cmd, "robot_state": state_input}
            )
            normalized_action = np.asarray(normalized_action, dtype=np.float32).reshape(31)
            # The kin decoder's first 31 policy-order values are the reference
            # pose embedded in the 680D motion command.  Use that decoded
            # reference so offline execution matches the robot-side chain.
            target = motion_cmd[0, :31][POLICY_TO_CONTROL].copy()
            target = target + normalized_action[POLICY_TO_CONTROL] * scale
            sim.step(target)
            last_action = normalized_action
            history.push(
                make_proprio_row(
                    _gravity_from_quat(np.asarray(sim.data.qpos[3:7], dtype=np.float32)),
                    np.asarray(sim.data.qvel[3:6], dtype=np.float32),
                    np.asarray(sim.data.qpos[sim.qpos_addresses], dtype=np.float32),
                    np.asarray(sim.data.qvel[sim.qvel_addresses], dtype=np.float32),
                    last_action,
                )
            )
            if index == 0 or index == len(token) - 1:
                print(
                    f"[T2 offline] step={index:02d} target_norm={np.linalg.norm(target):.4f} "
                    f"token_norm={np.linalg.norm(token_row):.4f} motion_cmd_norm={np.linalg.norm(motion_cmd):.4f}",
                    flush=True,
                )
    finally:
        sim.close()
        kin_decoder.close()
        controller.close()
        del policy
    print(
        json.dumps(
            {
                "episode_index": args.episode_index,
                "frame_index": args.frame_index,
                "prompt": args.prompt,
                "model": str(args.model_path.expanduser().resolve()),
                "kin_decoder_onnx": str(args.kin_decoder_onnx.expanduser().resolve()),
                "controller_onnx": str(args.controller_onnx.expanduser().resolve()),
                "token_output": str(args.output_token.expanduser().resolve()),
                "video_output": str(args.output_video.expanduser().resolve())
                if args.output_video
                else None,
                "recorded_token_l2": float(
                    np.linalg.norm(token[0] - episode["recorded_token"][args.frame_index])
                ),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
