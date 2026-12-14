#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run text-to-motion-command T2 closed-loop evaluations in MJLab/MuJoCo.

GR00T predicts a sparse 40-frame motion-reference chunk. At every 50 Hz control step,
the next ten joint/orientation references are packed into the supplied EQD
controller's exact 680D command; velocity references come from position
differences. The auxiliary 40 x 3 root-position trajectory
is kept in an ``.npz`` record for optional rendering and is never sent to EQD.
The controller receives its unchanged 990D proprioceptive history and emits 31
residuals around the current reference pose.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any, Iterator

import msgpack
import numpy as np
import zmq


os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/t2-motion-command-eval-matplotlib")
os.environ.setdefault("WARP_CACHE_PATH", "/tmp/t2-motion-command-eval-warp-cache")

from t2_booster_contract import (  # noqa: E402
    CONTROL_JOINT_NAMES,
    DECIMATION,
    DEFAULT_BOOSTER_TRAIN_ROOT,
    DEFAULT_JOINT_POS,
    SIM_DT,
)
from t2_mjlab_sim import T2QposRenderer, build_t2_mjlab_simulator  # noqa: E402
from t2_motion_command_adapter import (  # noqa: E402
    FUTURE_COMMAND_FRAMES,
    GR00T_STATE_DIM,
    GR00T_STATE_HISTORY,
    T2EqdOnnxController,
    align_root_orientation_chunk,
    finite_difference_joint_velocity,
    rotation_6d_from_quat_wxyz,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GR00T_PYTHON = Path("/home/liuxinpeng/isaac-groot-venv/bin/python")
DEFAULT_CONTROLLER_ONNX = REPO_ROOT / Path(
    "checkpoints/2026-07-29_19-41-43_t2_scale_bones_f10d2a2_12kX8_2_model_15000.onnx"
)
CONTROL_HZ = 1.0 / (SIM_DT * DECIMATION)
ACTION_HORIZON = 40
ACTION_DIM = len(CONTROL_JOINT_NAMES)
DEFAULT_INSTRUCTIONS = (
    "A person is standing idle.",
    "A person standing raises their arms to the side in a t-pose.",
    "A person standing in a t-pose lowers their arms to their sides.",
    "A person standing still slowly leans forward.",
    "A person jumps lightly above and lands smoothly on the ground.",
    "A person hops on their left foot and lands in place.",
    "A person hops on their right foot and lands in place.",
    "A person is standing in a wide posture.",
    "A person stands upright while gently swaying their arms.",
    "A person stands with their head facing diagonally left.",
)

STATE_SLICES = {
    "joint_pos": slice(0, 31),
    "joint_vel": slice(31, 62),
    "root_orientation_6d": slice(62, 68),
    "base_ang_vel": slice(68, 71),
}


def _msgpack_encode(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "O":
            raise TypeError("Object-dtype arrays are not allowed on the policy wire")
        return {
            b"nd": True,
            b"type": obj.dtype.str,
            b"kind": b"",
            b"shape": obj.shape,
            b"data": obj.tobytes(),
        }
    if isinstance(obj, (np.bool_, np.number)):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    raise TypeError(f"Cannot serialize {type(obj).__name__}")


def _msgpack_decode(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj
    is_array = obj.get(b"nd", obj.get("nd"))
    if is_array is None:
        return obj
    dtype = obj.get(b"type", obj.get("type"))
    data = obj.get(b"data", obj.get("data"))
    if dtype is None or data is None:
        raise ValueError("Malformed NumPy payload from policy server")
    if obj.get(b"kind", obj.get("kind", b"")) in (b"O", "O"):
        raise ValueError("Refusing object-dtype array from policy server")
    array = np.frombuffer(data, dtype=np.dtype(dtype))
    if is_array is True:
        shape = obj.get(b"shape", obj.get("shape"))
        if shape is None:
            raise ValueError("Array payload has no shape")
        return array.reshape(tuple(shape))
    return array[0]


class PolicyClient:
    def __init__(self, host: str, port: int, timeout_s: float):
        self.host = host
        self.port = port
        self.timeout_ms = max(1, round(timeout_s * 1000))
        self.context = zmq.Context()
        self.socket = None
        self._new_socket()

    def _new_socket(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(msgpack.packb(request, default=_msgpack_encode))
            response = self.socket.recv()
        except zmq.error.Again:
            self._new_socket()
            raise
        decoded = msgpack.unpackb(response, object_hook=_msgpack_decode, raw=False)
        if isinstance(decoded, dict) and "error" in decoded:
            raise RuntimeError(f"Policy server error: {decoded['error']}")
        return decoded

    def ping(self) -> bool:
        try:
            self.call("ping")
        except (zmq.error.ZMQError, RuntimeError):
            return False
        return True

    def reset(self) -> None:
        self.call("reset", {"options": None})

    def get_action(self, observation: dict[str, Any]) -> dict[str, np.ndarray]:
        response = self.call("get_action", {"observation": observation, "options": None})
        if not isinstance(response, list) or len(response) != 2:
            raise ValueError(f"Unexpected get_action response: {type(response).__name__}")
        action = response[0]
        if not isinstance(action, dict):
            raise ValueError(f"Policy action must be a mapping, got {type(action).__name__}")
        return action

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None
        self.context.term()


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _policy_client(args: argparse.Namespace, output_dir: Path) -> Iterator[PolicyClient]:
    process = None
    log_file = None
    host = args.policy_host or "127.0.0.1"
    port = args.policy_port or _free_local_port()
    owns_server = args.policy_host is None
    try:
        if owns_server:
            if args.model_path is None:
                raise ValueError("--model-path is required when launching the policy server")
            if not args.gr00t_python.is_file():
                raise FileNotFoundError(f"GR00T Python does not exist: {args.gr00t_python}")
            server_log = output_dir / "policy_server.log"
            log_file = server_log.open("w")
            command = [
                str(args.gr00t_python),
                "-u",
                "gr00t/eval/run_gr00t_server.py",
                "--model-path",
                str(args.model_path.expanduser().resolve()),
                "--embodiment-tag",
                "BOOSTER_T2_MOTION_COMMAND",
                "--device",
                args.policy_device,
                "--host",
                host,
                "--port",
                str(port),
                "--offline",
            ]
            process = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            print(
                f"[t2-motion-command-eval] policy server pid={process.pid} log={server_log}",
                flush=True,
            )

        client = PolicyClient(host, port, args.policy_timeout_s)
        deadline = time.monotonic() + args.server_ready_timeout_s
        while not client.ping():
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"GR00T policy server exited with rc={process.returncode}; "
                    f"see {output_dir / 'policy_server.log'}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Policy server at {host}:{port} did not become ready")
            time.sleep(1.0)
        print(f"[t2-motion-command-eval] connected to {host}:{port}", flush=True)
        yield client
    finally:
        if "client" in locals():
            if owns_server:
                try:
                    client.call("kill")
                except Exception:
                    pass
            client.close()
        if process is not None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if log_file is not None:
            log_file.close()


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _root_quat_wxyz(simulator) -> np.ndarray:
    root_quat_xyzw = _to_numpy(simulator.robot_root_states[:, 3:7]).astype(np.float32)
    return root_quat_xyzw[:, [3, 0, 1, 2]]


def _default_joint_pos_control(simulator) -> np.ndarray:
    return np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None] + _to_numpy(
        simulator.default_dof_pos_offset
    ).astype(np.float32)


def _policy_observation(state: np.ndarray, instruction: str) -> dict[str, Any]:
    if state.shape != (1, GR00T_STATE_HISTORY, GR00T_STATE_DIM):
        raise ValueError(f"Unexpected T2 GR00T state shape: {state.shape}")
    return {
        "state": {
            key: np.asarray(state[:, :, indices], dtype=np.float32)
            for key, indices in STATE_SLICES.items()
        },
        "language": {"annotation.human.task_description": [[instruction]]},
    }


def _standing_reset(simulator, enable_dr: bool) -> None:
    simulator.reset_from_motion_starts(
        root_pos=np.array([[0.0, 0.0, 1.05]], dtype=np.float32),
        root_quat_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        root_lin_vel=np.zeros((1, 3), dtype=np.float32),
        root_ang_vel=np.zeros((1, 3), dtype=np.float32),
        joint_pos=np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None],
        joint_vel=np.zeros((1, ACTION_DIM), dtype=np.float32),
        enable_dr=enable_dr,
    )


def _load_instructions(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_INSTRUCTIONS)
    value = json.loads(path.read_text())
    if isinstance(value, dict):
        value = value.get("instructions")
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError("Instructions JSON must be a non-empty string list")
    return value


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _run_instruction(
    instruction_index: int,
    instruction: str,
    client: PolicyClient,
    controller: T2EqdOnnxController,
    simulator,
    renderer: T2QposRenderer | None,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    _standing_reset(simulator, args.domain_randomization)
    client.reset()
    controller.reset(_root_quat_wxyz(simulator)[0])
    predicted_chunk: dict[str, np.ndarray] | None = None
    chunk_index = 0
    policy_calls = 0
    root_heights: list[float] = []
    upright: list[bool] = []
    clamp_deltas: list[float] = []
    frames: list[np.ndarray] = []
    root_trajectory_records: list[dict[str, np.ndarray | int]] = []
    failure_reason = None
    fall_step = None
    total_steps = math.ceil(args.duration_s * CONTROL_HZ)
    upright_cosine = math.cos(math.radians(args.max_upright_tilt_deg))
    start_xy = (
        _to_numpy(simulator.robot_root_states[:, :2]) - _to_numpy(simulator.env_origins[:, :2])
    )[0]
    started_at = time.monotonic()

    for step in range(total_steps):
        root_quat = _root_quat_wxyz(simulator)[0]
        default_joint_pos = _default_joint_pos_control(simulator)[0]
        gr00t_state = controller.gr00t_state(
            base_ang_vel=_to_numpy(simulator.base_ang_vel)[0],
            joint_pos_control=_to_numpy(simulator.dof_pos)[0],
            joint_vel_control=_to_numpy(simulator.dof_vel)[0],
            root_quat_wxyz=root_quat,
            default_joint_pos_control=default_joint_pos,
        )[None]
        if predicted_chunk is None or chunk_index >= args.execution_horizon:
            action = client.get_action(_policy_observation(gr00t_state, instruction))
            expected_shapes = {
                "motion_joint_pos": (1, ACTION_HORIZON, ACTION_DIM),
                "motion_root_orientation_6d": (1, ACTION_HORIZON, 6),
                "motion_root_position": (1, ACTION_HORIZON, 3),
            }
            optional_shapes = {"motion_joint_vel": (1, ACTION_HORIZON, ACTION_DIM)}
            action_keys = set(action)
            if not set(expected_shapes) <= action_keys or action_keys - set(expected_shapes) != (
                set(optional_shapes) if "motion_joint_vel" in action_keys else set()
            ):
                raise ValueError(
                    "Expected controller-reference actions "
                    f"{sorted(expected_shapes)} with optional motion_joint_vel, "
                    f"got {sorted(action)}"
                )
            predicted_chunk = {}
            for key, expected_shape in (expected_shapes | optional_shapes).items():
                if key not in action:
                    continue
                value = np.asarray(action[key], dtype=np.float32)
                if value.shape != expected_shape or not np.all(np.isfinite(value)):
                    raise ValueError(
                        f"Expected finite action.{key} shape {expected_shape}, got {value.shape}"
                    )
                predicted_chunk[key] = value
            canonical_root_orientation = rotation_6d_from_quat_wxyz(
                controller.canonical_root_quat(root_quat)
            )
            predicted_chunk["motion_root_orientation_6d"] = align_root_orientation_chunk(
                predicted_chunk["motion_root_orientation_6d"], canonical_root_orientation
            )
            # Keep velocity as a supervised output while using position-consistent
            # finite differences for this evaluator's EQD controller input.
            predicted_chunk["motion_joint_vel"] = finite_difference_joint_velocity(
                predicted_chunk["motion_joint_pos"][0]
            )[None]
            root_trajectory_records.append(
                {
                    "control_step": step,
                    "anchor_root_position": np.asarray(
                        simulator.qpos(0)[:3], dtype=np.float32
                    ).copy(),
                    "anchor_root_quat_wxyz": root_quat.copy(),
                    "motion_root_position": predicted_chunk["motion_root_position"][0].copy(),
                    "motion_root_orientation_6d": predicted_chunk["motion_root_orientation_6d"][
                        0
                    ].copy(),
                }
            )
            chunk_index = 0
            policy_calls += 1

        window_indices = np.minimum(
            chunk_index + np.arange(FUTURE_COMMAND_FRAMES), ACTION_HORIZON - 1
        )
        controller_output = controller.infer(
            reference_joint_pos_policy=predicted_chunk["motion_joint_pos"][0, window_indices],
            reference_joint_vel_policy=predicted_chunk["motion_joint_vel"][0, window_indices],
            reference_root_orientation_6d=predicted_chunk["motion_root_orientation_6d"][
                0, window_indices
            ],
            projected_gravity=_to_numpy(simulator.projected_gravity)[0],
            base_ang_vel=_to_numpy(simulator.base_ang_vel)[0],
            joint_pos_control=_to_numpy(simulator.dof_pos)[0],
            joint_vel_control=_to_numpy(simulator.dof_vel)[0],
            root_quat_wxyz=root_quat,
            default_joint_pos_control=default_joint_pos,
        )
        chunk_index += 1
        requested_target = controller_output.absolute_joint_target_control[None]
        sim_action, executed_target = simulator.absolute_joint_targets_to_action(requested_target)
        clamp_deltas.append(float(np.mean(np.abs(executed_target - requested_target))))
        terminated, truncated, _ = simulator.step(sim_action)

        root_height = float(
            (_to_numpy(simulator.robot_root_states[:, 2]) - _to_numpy(simulator.env_origins[:, 2]))[
                0
            ]
        )
        upright_score = float(-_to_numpy(simulator.projected_gravity)[0, 2])
        is_upright = root_height >= args.fall_height and upright_score >= upright_cosine
        root_heights.append(root_height)
        upright.append(is_upright)
        if not is_upright and fall_step is None:
            fall_step = step
        if renderer is not None:
            frames.append(renderer.render_qpos(simulator.qpos(0)))
        ended = bool(_to_numpy(terminated).reshape(-1)[0] or _to_numpy(truncated).reshape(-1)[0])
        if ended and step + 1 < total_steps:
            failure_reason = "simulator_terminated_early"
            break
        if fall_step is not None and not args.continue_after_fall:
            break

    root_trajectory_path = output_dir / f"instruction_{instruction_index:02d}_root_trajectory.npz"
    if root_trajectory_records:
        np.savez_compressed(
            root_trajectory_path,
            control_step=np.asarray([record["control_step"] for record in root_trajectory_records]),
            anchor_root_position=np.stack(
                [record["anchor_root_position"] for record in root_trajectory_records]
            ),
            anchor_root_quat_wxyz=np.stack(
                [record["anchor_root_quat_wxyz"] for record in root_trajectory_records]
            ),
            motion_root_position=np.stack(
                [record["motion_root_position"] for record in root_trajectory_records]
            ),
            motion_root_orientation_6d=np.stack(
                [record["motion_root_orientation_6d"] for record in root_trajectory_records]
            ),
        )

    video_path = output_dir / f"instruction_{instruction_index:02d}.mp4"
    if renderer is not None and frames:
        import mediapy as media

        media.write_video(str(video_path), frames, fps=CONTROL_HZ)
    final_xy = (
        _to_numpy(simulator.robot_root_states[:, :2]) - _to_numpy(simulator.env_origins[:, :2])
    )[0]
    executed_steps = len(root_heights)
    result = {
        "instruction_index": instruction_index,
        "instruction": instruction,
        "control_hz": CONTROL_HZ,
        "action_horizon": ACTION_HORIZON,
        "execution_horizon": args.execution_horizon,
        "replan_hz": CONTROL_HZ / args.execution_horizon,
        "requested_duration_s": args.duration_s,
        "executed_steps": executed_steps,
        "executed_duration_s": executed_steps / CONTROL_HZ,
        "policy_calls": policy_calls,
        "failure_reason": failure_reason,
        "fell": fall_step is not None,
        "fall_time_s": None if fall_step is None else (fall_step + 1) / CONTROL_HZ,
        "upright_fraction": float(np.mean(upright)) if upright else None,
        "minimum_root_height_m": min(root_heights) if root_heights else None,
        "final_root_height_m": root_heights[-1] if root_heights else None,
        "root_xy_displacement_m": float(np.linalg.norm(final_xy - start_xy)),
        "target_clamp_mean_abs_rad": float(np.mean(clamp_deltas)) if clamp_deltas else None,
        "root_trajectory": str(root_trajectory_path) if root_trajectory_records else None,
        "wall_time_s": time.monotonic() - started_at,
        "video": str(video_path) if renderer is not None and frames else None,
    }
    _write_json(output_dir / f"instruction_{instruction_index:02d}.json", result)
    status = "fell" if result["fell"] else "upright"
    print(
        f"[t2-motion-command-eval] {instruction_index:02d} {status} "
        f"steps={executed_steps}/{total_steps} calls={policy_calls} instruction={instruction!r}",
        flush=True,
    )
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--model-path", type=Path)
    policy.add_argument("--policy-host")
    parser.add_argument("--policy-port", type=int, default=0)
    parser.add_argument("--policy-device", default="cuda:0")
    parser.add_argument("--policy-timeout-s", type=float, default=180.0)
    parser.add_argument("--server-ready-timeout-s", type=float, default=300.0)
    parser.add_argument("--gr00t-python", type=Path, default=DEFAULT_GR00T_PYTHON)
    parser.add_argument("--controller-onnx", type=Path, default=DEFAULT_CONTROLLER_ONNX)
    parser.add_argument("--controller-device-id", type=int, default=None)
    parser.add_argument("--booster-train-root", type=Path, default=DEFAULT_BOOSTER_TRAIN_ROOT)
    parser.add_argument("--mjcf-path", type=Path, default=None)
    parser.add_argument("--sim-device", default="cuda:0")
    parser.add_argument("--duration-s", type=float, default=6.0)
    parser.add_argument("--execution-horizon", type=int, default=10)
    parser.add_argument("--fall-height", type=float, default=0.55)
    parser.add_argument("--max-upright-tilt-deg", type=float, default=60.0)
    parser.add_argument("--continue-after-fall", action="store_true")
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--render-size", type=int, default=480)
    parser.add_argument("--instructions-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.model_path is not None and not args.model_path.is_dir():
        parser.error(f"--model-path does not exist: {args.model_path}")
    if args.policy_host is not None and args.policy_port <= 0:
        parser.error("--policy-port must be positive with --policy-host")
    if not 1 <= args.execution_horizon <= ACTION_HORIZON:
        parser.error(f"--execution-horizon must be in [1, {ACTION_HORIZON}]")
    if not args.controller_onnx.is_file():
        parser.error(f"--controller-onnx does not exist: {args.controller_onnx}")
    if args.controller_device_id is not None and args.controller_device_id < 0:
        parser.error("--controller-device-id must be non-negative")
    if args.duration_s <= 0 or args.render_size <= 0:
        parser.error("duration and render size must be positive")
    return args


def main() -> None:
    args = _parse_args()
    instructions = _load_instructions(args.instructions_file)
    output_dir = (
        (
            args.output_dir
            if args.output_dir is not None
            else REPO_ROOT
            / "outputs/t2_motion_command/mujoco_eval"
            / datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        .expanduser()
        .resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    simulator = None
    renderer = None
    controller = T2EqdOnnxController(args.controller_onnx, device_id=args.controller_device_id)
    results = []
    try:
        simulator, build_info, asset = build_t2_mjlab_simulator(
            booster_train_root=args.booster_train_root.expanduser().resolve(),
            mjcf_path=args.mjcf_path,
            num_envs=1,
            max_episode_length_s=args.duration_s + 1.0 / CONTROL_HZ,
            device=args.sim_device,
            seed=args.seed,
            disable_dr=not args.domain_randomization,
        )
        if not args.no_render:
            renderer = T2QposRenderer(asset.mjcf_path, render_size=args.render_size)
        _write_json(
            output_dir / "config.json",
            {
                "model_path": None if args.model_path is None else str(args.model_path.resolve()),
                "embodiment_tag": "BOOSTER_T2_MOTION_COMMAND",
                "controller_onnx": str(args.controller_onnx.resolve()),
                "controller_device_id": args.controller_device_id,
                "instructions": instructions,
                "control_hz": CONTROL_HZ,
                "action_horizon": ACTION_HORIZON,
                "execution_horizon": args.execution_horizon,
                "replan_hz": CONTROL_HZ / args.execution_horizon,
                "domain_randomization": args.domain_randomization,
                "simulator": build_info,
            },
        )
        with _policy_client(args, output_dir) as client:
            for index, instruction in enumerate(instructions, start=1):
                results.append(
                    _run_instruction(
                        index,
                        instruction,
                        client,
                        controller,
                        simulator,
                        renderer,
                        args,
                        output_dir,
                    )
                )
    finally:
        if renderer is not None:
            renderer.close()
        if simulator is not None:
            simulator.close()

    summary = {
        "num_instructions": len(results),
        "num_upright": sum(not bool(item["fell"]) for item in results),
        "results": results,
    }
    _write_json(output_dir / "summary.json", summary)
    print(f"[t2-motion-command-eval] summary={output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
