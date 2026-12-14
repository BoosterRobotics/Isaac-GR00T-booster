#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed the t2_eqds controller and MuJoCo contract into an ONNX copy."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from t2_motion_command_adapter import (  # noqa: E402
    CONTROL_CONTRACT_METADATA_KEY,
    CONTROL_CONTRACT_SCHEMA_VERSION,
    MOTION_COMMAND_DIM,
    ROBOT_STATE_DIM,
    T2EqdControlContract,
)


DEFAULT_BOOSTER_DEPLOY_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
DEFAULT_BOOSTER_DEPLOY_REF = "origin/sandbox/hjw/t2"
DEFAULT_MJCF_PATH = Path(
    "/home/ubuntu/projects/IM_retargeter/assets/booster_t2_v1p2/T2_v1p2_31dof.xml"
)
DEFAULT_SOURCE_ONNX = REPO_ROOT / Path(
    "checkpoints/2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_"
    "exp13-5_s11_model_82400.onnx"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob(booster_deploy_root: Path, ref: str, relative_path: str) -> bytes:
    root = booster_deploy_root.expanduser().resolve()
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "show", f"{ref}:{relative_path}"],
            stderr=subprocess.STDOUT,
        )
    except subprocess.CalledProcessError as error:
        output = error.output.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Cannot read {relative_path} from booster_deploy ref {ref!r}: {output.strip()}"
        ) from error


def _git_commit(booster_deploy_root: Path, ref: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(booster_deploy_root.expanduser().resolve()), "rev-parse", ref],
        text=True,
    ).strip()


def _assignment_call(tree: ast.AST, target_name: str) -> ast.Call:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == target_name for target in targets):
            if isinstance(node.value, ast.Call):
                return node.value
    raise ValueError(f"Could not find call assignment {target_name!r} in authoritative source")


def _call_keyword(call: ast.Call, name: str, default: Any = None) -> Any:
    for keyword in call.keywords:
        if keyword.arg == name:
            return ast.literal_eval(keyword.value)
    return default


def _class_field(tree: ast.AST, class_name: str, field_name: str, default: Any) -> Any:
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for child in node.body:
            if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
                if child.target.id == field_name and child.value is not None:
                    return ast.literal_eval(child.value)
    return default


def _method_assignment(
    tree: ast.AST,
    class_name: str,
    method_name: str,
    robot_field: str,
    default: Any,
) -> Any:
    """Read a literal ``self.robot.<field> = ...`` task override, if present."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for method in node.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if method.name != method_name:
                continue
            for child in ast.walk(method):
                if not isinstance(child, ast.Assign):
                    continue
                for target in child.targets:
                    if not (
                        isinstance(target, ast.Attribute)
                        and target.attr == robot_field
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "robot"
                        and isinstance(target.value.value, ast.Name)
                        and target.value.value.id == "self"
                    ):
                        continue
                    return ast.literal_eval(child.value)
    return default


def _load_t2_robot_config(
    booster_deploy_root: Path, ref: str, deployment_task: str | None = None
) -> Any:
    robot_source = _git_blob(booster_deploy_root, ref, "booster_deploy/robots/booster.py")
    robot_call = _assignment_call(ast.parse(robot_source), "T2_32DOF_CFG")
    controller_source = _git_blob(
        booster_deploy_root, ref, "booster_deploy/controllers/controller_cfg.py"
    )
    controller_tree = ast.parse(controller_source)
    config = SimpleNamespace(
        joint_names=_call_keyword(robot_call, "joint_names"),
        sim_joint_names=_call_keyword(robot_call, "sim_joint_names"),
        joint_stiffness=_call_keyword(robot_call, "joint_stiffness"),
        joint_damping=_call_keyword(robot_call, "joint_damping"),
        action_scale_factor=_class_field(controller_tree, "RobotCfg", "action_scale_factor", 0.25),
        default_joint_pos=_call_keyword(robot_call, "default_joint_pos"),
        effort_limit=_call_keyword(robot_call, "effort_limit"),
        joint_pos_limit_low=_call_keyword(robot_call, "joint_pos_limit_low"),
        joint_pos_limit_high=_call_keyword(robot_call, "joint_pos_limit_high"),
        mjcf_path=_call_keyword(robot_call, "mjcf_path"),
        policy_dt=_class_field(controller_tree, "ControllerCfg", "policy_dt", 0.02),
    )
    if deployment_task:
        task_source = _git_blob(booster_deploy_root, ref, deployment_task)
        task_tree = ast.parse(task_source)
        task_class = "T2EqdDynFormula4SonicStyleRtControllerCfg"
        for field in ("joint_stiffness", "joint_damping", "effort_limit", "action_scale_factor"):
            value = _method_assignment(task_tree, task_class, "__post_init__", field, None)
            if value is not None:
                setattr(config, field, value)
    return config


def _shape_last_dim(value_info: Any) -> int | None:
    dimensions = value_info.type.tensor_type.shape.dim
    if not dimensions:
        return None
    value = dimensions[-1].dim_value
    return int(value) if value > 0 else None


def _validate_graph_contract(model: onnx.ModelProto) -> None:
    inputs = {value.name: _shape_last_dim(value) for value in model.graph.input}
    outputs = {value.name: _shape_last_dim(value) for value in model.graph.output}
    if len(inputs) != 2 or sorted(inputs.values()) != [MOTION_COMMAND_DIM, ROBOT_STATE_DIM]:
        raise ValueError(f"Unexpected EQD ONNX inputs: {inputs}")
    unexpected_outputs = set(outputs) - {"output", "motion_token"}
    if (
        outputs.get("output") != 31
        or unexpected_outputs
        or ("motion_token" in outputs and outputs["motion_token"] != 64)
    ):
        raise ValueError(f"Unexpected EQD ONNX outputs: {outputs}")


def _task_mujoco_config(booster_deploy_root: Path, ref: str) -> dict[str, Any]:
    task_source = _git_blob(booster_deploy_root, ref, "tasks/bmm_eqd/t2.py")
    task_call = _assignment_call(ast.parse(task_source), "mujoco")
    return {
        "init_pos": _call_keyword(task_call, "init_pos"),
        "decimation": _call_keyword(task_call, "decimation"),
        "disable_self_collision": _call_keyword(task_call, "disable_self_collision"),
    }


def _contract_payload(
    source_onnx: Path,
    booster_deploy_root: Path,
    booster_deploy_ref: str,
    mjcf_path: Path,
    deployment_task: str | None = None,
) -> dict[str, Any]:
    robot = _load_t2_robot_config(booster_deploy_root, booster_deploy_ref, deployment_task)
    task_mujoco = _task_mujoco_config(booster_deploy_root, booster_deploy_ref)
    stiffness = np.asarray(robot.joint_stiffness, dtype=np.float64)
    effort_limit = np.asarray(robot.effort_limit, dtype=np.float64)
    action_scale_factor = float(robot.action_scale_factor)
    action_scale = action_scale_factor * effort_limit / stiffness
    root = booster_deploy_root.expanduser().resolve()
    source_paths = {
        "robot_config": "booster_deploy/robots/booster.py",
        "controller_config": "booster_deploy/controllers/controller_cfg.py",
        "task_config": "tasks/bmm_eqd/t2.py",
        "task_registration": "tasks/bmm_eqd/__init__.py",
        "policy_implementation": "tasks/bmm_eqd/bmm_eqd.py",
        "mujoco_implementation": "booster_deploy/controllers/mujoco_controller.py",
    }
    source_files = {
        name: {
            "path": path,
            "sha256": hashlib.sha256(
                _git_blob(booster_deploy_root, booster_deploy_ref, path)
            ).hexdigest(),
        }
        for name, path in source_paths.items()
    }
    mjcf = mjcf_path.expanduser().resolve()
    if not mjcf.is_file():
        raise FileNotFoundError(f"MJCF does not exist: {mjcf}")
    if Path(str(robot.mjcf_path)).name != mjcf.name:
        raise ValueError(
            f"MJCF {mjcf.name!r} does not match authoritative task asset "
            f"{Path(str(robot.mjcf_path)).name!r}"
        )
    if not np.isclose(float(robot.policy_dt), 0.02):
        raise ValueError(f"Unexpected authoritative t2_eqds policy_dt={robot.policy_dt}")
    decimation = int(task_mujoco["decimation"])
    return {
        "schema_version": CONTROL_CONTRACT_SCHEMA_VERSION,
        "task_name": "t2_eqds",
        "control_joint_names": list(robot.joint_names),
        "policy_joint_names": list(robot.sim_joint_names),
        "default_joint_pos_control": list(robot.default_joint_pos),
        "joint_position_limit_lower": list(robot.joint_pos_limit_low),
        "joint_position_limit_upper": list(robot.joint_pos_limit_high),
        "stiffness": list(robot.joint_stiffness),
        "damping": list(robot.joint_damping),
        "effort_limit": list(robot.effort_limit),
        "residual_action_clip": 10.0,
        "residual_action_scale_factor": action_scale_factor,
        "residual_action_scale_control": action_scale.tolist(),
        "action_offset_source": "reference_joint_position",
        # The authoritative MujocoController assigns qvel[3:6] directly to
        # robot.data.root_ang_vel_b before the EQD network consumes it.
        "base_angular_velocity_source": "mujoco_free_joint_qvel_3_to_6",
        "torque_limit_model": "constant_effort",
        "control_frequency_hz": 1.0 / float(robot.policy_dt),
        "physics_timestep_s": float(robot.policy_dt) / decimation,
        "physics_substeps": decimation,
        "initial_root_position": task_mujoco["init_pos"],
        "disable_self_collision": task_mujoco["disable_self_collision"],
        "mjcf_sha256": _sha256(mjcf),
        "provenance": {
            "source_onnx": str(source_onnx),
            "source_onnx_sha256": _sha256(source_onnx),
            "booster_deploy_root": str(root),
            "booster_deploy_ref": booster_deploy_ref,
            "booster_deploy_commit": _git_commit(booster_deploy_root, booster_deploy_ref),
            "source_files": source_files,
            "authoritative_mjcf_asset": str(robot.mjcf_path),
            "runtime_mjcf": str(mjcf),
        },
    }


def embed_contract(
    source_onnx: Path,
    output_onnx: Path,
    booster_deploy_root: Path,
    booster_deploy_ref: str,
    mjcf_path: Path,
    deployment_task: str | None = None,
) -> Path:
    source = source_onnx.expanduser().resolve()
    output = output_onnx.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source ONNX does not exist: {source}")
    if source == output:
        raise ValueError("Refusing to overwrite the source ONNX; choose a derived output path")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(source))
    _validate_graph_contract(model)
    props = {item.key: item.value for item in model.metadata_props}
    if CONTROL_CONTRACT_METADATA_KEY in props:
        raise ValueError(f"Source ONNX already contains {CONTROL_CONTRACT_METADATA_KEY!r}")
    payload = _contract_payload(
        source, booster_deploy_root, booster_deploy_ref, mjcf_path, deployment_task
    )
    raw_contract = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    T2EqdControlContract.from_custom_metadata({CONTROL_CONTRACT_METADATA_KEY: raw_contract})
    props[CONTROL_CONTRACT_METADATA_KEY] = raw_contract
    onnx.helper.set_model_props(model, props)
    onnx.checker.check_model(model)

    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        onnx.save(model, str(temporary))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE_ONNX)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--booster-deploy-root", type=Path, default=DEFAULT_BOOSTER_DEPLOY_ROOT)
    parser.add_argument("--booster-deploy-ref", default=DEFAULT_BOOSTER_DEPLOY_REF)
    parser.add_argument(
        "--deployment-task",
        help="Optional task file whose T2 RT __post_init__ robot overrides define the contract",
    )
    parser.add_argument("--mjcf-path", type=Path, default=DEFAULT_MJCF_PATH)
    args = parser.parse_args()
    output = args.output
    if output is None:
        output = args.input.with_name(f"{args.input.stem}.t2-eqds-contract-v2.onnx")
    result = embed_contract(
        args.input,
        output,
        args.booster_deploy_root,
        args.booster_deploy_ref,
        args.mjcf_path,
        args.deployment_task,
    )
    print(result)
    print(f"sha256={_sha256(result)}")


if __name__ == "__main__":
    main()
