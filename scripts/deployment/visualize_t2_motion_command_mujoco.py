#!/usr/bin/env python3
"""Render original and codec-reconstructed T2 motion commands side by side."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
sys.path.insert(0, str(BOOSTER_ROOT))
from booster_deploy.inference import NativeTensorRTSession  # noqa: E402
from t2_data_collection_contract import POLICY_JOINT_NAMES  # noqa: E402
from tasks.ufo_t2.robot_config import T2_V1P2_JOINT_NAMES  # noqa: E402


def _load_command(
    dataset_root: Path, episode_index: int, frame_index: int
) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    metadata_files = sorted((dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    for metadata_file in metadata_files:
        meta = pq.read_table(
            metadata_file, columns=["episode_index", "data/chunk_index", "data/file_index"]
        )
        for row in meta.to_pylist():
            if int(row["episode_index"]) != episode_index:
                continue
            path = (
                dataset_root
                / "data"
                / f"chunk-{int(row['data/chunk_index']):03d}"
                / f"file-{int(row['data/file_index']):03d}.parquet"
            )
            table = pq.read_table(
                path, columns=["telemetry.policy_motion_cmd", "telemetry.policy_robot_state"]
            )
            cmd = np.asarray(table["telemetry.policy_motion_cmd"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["telemetry.policy_robot_state"].to_pylist(), dtype=np.float32)
            if not 0 <= frame_index < len(cmd):
                raise IndexError(f"frame-index={frame_index} outside episode length {len(cmd)}")
            return cmd[frame_index], state[frame_index]
    raise ValueError(f"episode-index={episode_index} not found")


def _quat_from_rot6d(value: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    columns = np.asarray(value, dtype=np.float64).reshape(3, 2)
    first = columns[:, 0] / max(float(np.linalg.norm(columns[:, 0])), 1.0e-8)
    second = columns[:, 1] - first * float(np.dot(first, columns[:, 1]))
    second /= max(float(np.linalg.norm(second)), 1.0e-8)
    matrix = np.column_stack((first, second, np.cross(first, second)))
    xyzw = Rotation.from_matrix(matrix).as_quat()
    return np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, default=BOOSTER_ROOT / "data/t2_onboard_20260828_172308"
    )
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument(
        "--mjcf",
        type=Path,
        default=BOOSTER_ROOT
        / "booster_deploy/retargeting/assets/robot_configs/t2/T2_v1p2_31dof/T2_v1p2_31dof_mjlab.xml",
    )
    parser.add_argument(
        "--kin-decoder-onnx",
        type=Path,
        default=BOOSTER_ROOT
        / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_160000_kin_decoder.onnx",
    )
    parser.add_argument(
        "--controller-onnx",
        type=Path,
        default=BOOSTER_ROOT
        / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_125800_motion_token.onnx",
    )
    parser.add_argument(
        "--output-video", type=Path, default=Path("/tmp/t2_motion_command_mujoco_compare.mp4")
    )
    args = parser.parse_args()

    command, robot_state = _load_command(
        args.dataset_root.resolve(), args.episode_index, args.frame_index
    )
    controller = NativeTensorRTSession(
        str(args.controller_onnx.resolve()),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    kin = NativeTensorRTSession(
        str(args.kin_decoder_onnx.resolve()),
        input_shapes={"tokens_flat": (1, 64)},
        output_shapes={"output": (1, 680)},
    )
    try:
        _, token = controller.run(
            ["output", "motion_token"],
            {"motion_cmd": command[None], "robot_state": robot_state[None]},
        )
        (reconstructed,) = kin.run(["output"], {"tokens_flat": token})
    finally:
        controller.close()
        kin.close()
    reconstructed = np.asarray(reconstructed, dtype=np.float32).reshape(680)
    original = command.reshape(10, 68)
    decoded = reconstructed.reshape(10, 68)

    import av
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(args.mjcf.resolve()))
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 480
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=960)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.8
    camera.azimuth = 135.0
    camera.elevation = -12.0
    camera.lookat[:] = (0.75, 0.0, 0.65)
    addresses = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        for name in T2_V1P2_JOINT_NAMES
    ]
    policy_to_control = np.asarray(
        [POLICY_JOINT_NAMES.index(name) for name in T2_V1P2_JOINT_NAMES], dtype=np.int64
    )

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    output = av.open(str(args.output_video), mode="w")
    stream = output.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = 960, 480, "yuv420p"
    try:
        for index in range(10):
            data.qpos[:] = 0.0
            # Render joint-pose comparison in a common upright frame.  The
            # 6D root feature is relative to the robot observation anchor and
            # is compared numerically in the codec plot; applying it directly
            # as a world orientation would make the two mannequins appear
            # sideways when the anchor frame is not identity.
            data.qpos[0:7] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
            data.qpos[addresses] = original[index, :31][policy_to_control]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (0.75, 0.0, 0.65)
            renderer.update_scene(data, camera=camera)
            left = renderer.render()[..., :3].copy()

            data.qpos[:] = 0.0
            data.qpos[0:7] = [1.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
            data.qpos[addresses] = decoded[index, :31][policy_to_control]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            right = renderer.render()[..., :3].copy()
            frame = np.concatenate((left, right), axis=1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                output.mux(packet)
    finally:
        for packet in stream.encode():
            output.mux(packet)
        output.close()
        renderer.close()
    error = reconstructed - command
    print(
        {
            "output_video": str(args.output_video.resolve()),
            "motion_cmd_l2": float(np.linalg.norm(error)),
            "motion_cmd_max_abs": float(np.max(np.abs(error))),
            "frames": 10,
        }
    )


if __name__ == "__main__":
    main()
