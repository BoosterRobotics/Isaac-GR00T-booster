#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Preflight or launch the Booster T2 EQD RT task with native TensorRT.

Run preflight and real deployment as separate invocations. The real portal
forks its policy process, so the parent process must not initialize CUDA before
that fork.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np


REPO_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOSTER_ROOT = BUNDLE_ROOT
DEFAULT_ONNX_MODEL_PATH = (
    BUNDLE_ROOT
    / "checkpoints"
    / (
        "2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_"
        "exp13-8-2_model_125800_motion_token.onnx"
    )
)
if str(REPO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_SCRIPTS_DIR))

from t2_eqd_deploy_contract import (  # noqa: E402
    apply_t2_eqd_deploy_contract,
    load_t2_eqd_deploy_contract,
)
from t2_eqd_native_trt import T2EqdTensorRTSession  # noqa: E402


DEFAULT_TASK = "t2_eqds_rt"
DEFAULT_REFERENCE_HOST = "127.0.0.1"
DEFAULT_REFERENCE_PORT = 5556
DEFAULT_REFERENCE_TOPIC = "retarget_rt.reference_50hz"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Booster sandbox/hjw/t2 RT task with ONNX-declared T2 "
            "parameters and a native TensorRT controller."
        )
    )
    parser.add_argument(
        "--booster-root",
        type=Path,
        default=DEFAULT_BOOSTER_ROOT,
        help="Bundle root; defaults to the directory containing this script",
    )
    parser.add_argument(
        "--onnx-model-path",
        type=Path,
        default=DEFAULT_ONNX_MODEL_PATH,
        help="T2 EQD controller ONNX; defaults to the existing 125800 motion_token checkpoint",
    )
    parser.add_argument("--reference-host", default=DEFAULT_REFERENCE_HOST)
    parser.add_argument("--reference-port", type=int, default=DEFAULT_REFERENCE_PORT)
    parser.add_argument("--reference-topic", default=DEFAULT_REFERENCE_TOPIC)
    parser.add_argument("--trt-benchmark-steps", type=int, default=50)
    parser.add_argument("--run", action="store_true", help="Start the real ROS2 portal")
    parser.add_argument(
        "--allow-real-robot",
        action="store_true",
        help="Required together with --run; this is an explicit physical-deployment acknowledgement",
    )
    return parser.parse_args()


def _install_tensorrt_policy_patch() -> None:
    """Make both BmmEqdPolicy and BmmEqdRtPolicy use the native TRT session."""

    from tasks.bmm_eqd import bmm_eqd

    # The booster policy checks that onnxruntime is importable before it calls
    # the session factory. The factory is replaced below, so keep robot-side
    # deployment independent of ONNX Runtime itself.
    if bmm_eqd.ort is None:
        bmm_eqd.ort = object()

    def make_session(model_path: str):
        return T2EqdTensorRTSession(Path(model_path))

    bmm_eqd.BmmEqdPolicy._make_onnx_session = staticmethod(make_session)


def _build_task_config(
    booster_root: Path,
    model_path: Path,
    reference_host: str,
    reference_port: int,
    reference_topic: str,
):
    root = booster_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Booster deployment checkout does not exist: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from tasks.bmm_eqd_rt.t2 import T2EqdDynFormula4SonicStyleRtControllerCfg

    contract = load_t2_eqd_deploy_contract(model_path)
    task_cfg = T2EqdDynFormula4SonicStyleRtControllerCfg()
    apply_t2_eqd_deploy_contract(task_cfg, contract)
    task_cfg.policy.rt_reference_host = str(reference_host)
    task_cfg.policy.rt_reference_port = int(reference_port)
    task_cfg.policy.rt_reference_topic = str(reference_topic)
    task_cfg.policy.device = "cpu"
    task_cfg.policy.onnx_model_path = str(model_path.expanduser().resolve())
    task_cfg.policy.action_offset_source = "command"
    return task_cfg, contract


def _validate_static_joint_contract(contract) -> None:
    """Validate the known T2 order without importing booster/MuJoCo."""

    from t2_booster_contract import CONTROL_JOINT_NAMES, POLICY_JOINT_NAMES

    if contract.control_joint_names != tuple(CONTROL_JOINT_NAMES):
        raise ValueError("T2 ONNX control joint order does not match the T2 adapter")
    if contract.policy_joint_names != tuple(POLICY_JOINT_NAMES):
        raise ValueError("T2 ONNX policy joint order does not match the T2 adapter")


def _preflight(model_path: Path, benchmark_steps: int) -> None:
    if benchmark_steps < 1:
        raise ValueError("--trt-benchmark-steps must be positive")
    session = T2EqdTensorRTSession(model_path)
    try:
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        feed = {item.name: np.zeros(tuple(item.shape), dtype=np.float32) for item in inputs}
        for _ in range(5):
            session.run([outputs[0].name], feed)
        latencies_ms = []
        for _ in range(benchmark_steps):
            started = time.perf_counter()
            result = session.run([outputs[0].name], feed)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        action = np.asarray(result[0])
        p50, p99 = np.percentile(np.asarray(latencies_ms), [50.0, 99.0])
        print("[t2-eqd-robot] TensorRT preflight PASS", flush=True)
        print(f"  providers: {session.get_providers()}", flush=True)
        print(f"  inputs: {[item.name + str(item.shape) for item in inputs]}", flush=True)
        print(f"  output_shape: {action.shape}", flush=True)
        print(f"  latency_ms: p50={p50:.2f} p99={p99:.2f}", flush=True)
    finally:
        session.close()


def main() -> None:
    args = _parse_args()
    if args.run and not args.allow_real_robot:
        raise SystemExit("--run requires --allow-real-robot")

    model_path = args.onnx_model_path.expanduser().resolve()
    contract = load_t2_eqd_deploy_contract(model_path)
    _validate_static_joint_contract(contract)
    print(f"[t2-eqd-robot] contract={contract.summary()}", flush=True)
    if not args.run:
        _preflight(model_path, args.trt_benchmark_steps)
        print("[t2-eqd-robot] preflight only; ROS2 portal was not started", flush=True)
        return

    # BoosterRobotPortal creates its inference process with Linux fork. CUDA
    # cannot be initialized safely in the parent before that fork; doing so
    # makes TensorRT in the child fail with cudaErrorInitializationError (3).
    # A preceding preflight-only invocation builds and validates the cache.
    print(
        "[t2-eqd-robot] run mode: parent CUDA preflight skipped; "
        "TensorRT will initialize in the inference child",
        flush=True,
    )

    task_cfg, contract = _build_task_config(
        args.booster_root,
        model_path,
        args.reference_host,
        args.reference_port,
        args.reference_topic,
    )
    _install_tensorrt_policy_patch()

    # Importing this path does not initialize the legacy SDK. The portal uses
    # the sandbox/hjw/t2 ROS2 low_state/joint_ctrl path.
    from booster_deploy.controllers.booster_robot_controller import BoosterRobotPortal

    print("[t2-eqd-robot] starting ROS2 portal; ARM remains an operator action", flush=True)
    with BoosterRobotPortal(task_cfg, use_sim_time=False) as portal:
        portal.run()


if __name__ == "__main__":
    main()
