#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen contract for the Booster T2 EQD teacher used by the collector.

The values in this module come from the persisted ``env.yaml`` and ``agent.yaml``
of the run named below.  Keeping them in a dependency-free module lets both the
GR00T Python environment and the MJLab Python environment validate the same
contract without importing Isaac Lab or the Booster training package.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any


TASK_ID = "Booster-T2-EQD-Dyn-formula4-SonicStyle-SmallModel-RobustDenoise-Rough-v0"
EXPERIMENT_NAME = "T2-EQD-Dyn-formula4-SonicStyle-SmallModel-RobustDenoise-v0"
# Kept for compatibility with the cycle scripts written before the Gym task ID was recorded.
TASK_NAME = EXPERIMENT_NAME
RUN_NAME = "2026-07-29_19-41-43_t2_scale_bones_f10d2a2_12kX8_2"
DEFAULT_BOOSTER_TRAIN_ROOT = Path("/Workspace2/hanjunwei/gitRepo/booster_train")
RUN_RELATIVE_PATH = Path("logs/rsl_rl") / EXPERIMENT_NAME / RUN_NAME
T2_MJCF_RELATIVE_PATH = Path(
    "source/booster_rl_tasks/booster_rl_tasks/assets/descriptions/t2/t2_31dof.xml"
)

CONTROL_JOINT_NAMES = (
    "aa_head_yaw_joint",
    "head_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Isaac Lab preserves this order for the teacher action/observation tensors.
POLICY_JOINT_NAMES = (
    "aa_head_yaw_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "waist_yaw_joint",
    "left_elbow_yaw_joint",
    "right_elbow_yaw_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
)

BODY_NAMES = (
    "trunk",
    "head_yaw_link",
    "head_pitch_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    "left_elbow_yaw_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "left_wrist_roll_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    "right_elbow_yaw_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    "right_wrist_roll_link",
    "waist_pitch_link",
    "waist_roll_link",
    "waist_yaw_link",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_pitch_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_pitch_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
)

DEFAULT_JOINT_POS = (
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
)


@dataclass(frozen=True)
class JointActuatorSpec:
    model: str
    stiffness: float
    damping: float
    effort_limit: float
    effort_limit_sim: float
    velocity_limit: float
    velocity_limit_sim: float
    knee_point_velocity: float
    armature: float
    delay_group: str

    @property
    def action_scale(self) -> float:
        return 0.5 * self.effort_limit_sim / self.stiffness


_ACTUATOR_PATTERNS = (
    (
        r"(?:aa_head_yaw_joint|head_pitch_joint)",
        JointActuatorSpec(
            "B4522-35",
            28.459991249354385,
            1.81181931512652,
            22.0,
            26.4,
            18.535396656179778,
            92.6769832808989,
            12.775810124598491,
            0.007209,
            "head",
        ),
    ),
    (
        r".*_wrist_(?:pitch|yaw|roll)_joint",
        JointActuatorSpec(
            "B4522-35",
            28.459991249354385,
            1.81181931512652,
            22.0,
            26.4,
            18.535396656179778,
            92.6769832808989,
            12.775810124598491,
            0.007209,
            "arms",
        ),
    ),
    (
        r".*_shoulder_pitch_joint",
        JointActuatorSpec(
            "B6030-24",
            67.11330992357117,
            4.27256600876,
            74.0,
            88.8,
            23.457225146803786,
            117.28612573401892,
            11.519173063162574,
            0.017,
            "arms",
        ),
    ),
    (
        r".*_(?:shoulder_roll|elbow_pitch|elbow_yaw)_joint",
        JointActuatorSpec(
            "B6025-24",
            54.08543211487794,
            3.4431855482360003,
            60.0,
            72.0,
            23.771384412162767,
            118.85692206081384,
            12.880529879718152,
            0.0137,
            "arms",
        ),
    ),
    (
        r"waist_pitch_joint",
        JointActuatorSpec(
            "B6025_waist_pitch",
            155.99612391906513,
            9.931021690241876,
            138.0,
            165.6,
            11.885692206081384,
            59.42846103040692,
            6.440264939859076,
            0.0395142798,
            "waist",
        ),
    ),
    (
        r"waist_roll_joint",
        JointActuatorSpec(
            "B6025_waist_roll",
            206.91296099349296,
            13.17248821313447,
            144.0,
            172.8,
            9.508553764865107,
            47.542768824325535,
            5.152211951887261,
            0.0524116653,
            "waist",
        ),
    ),
    (
        r"waist_yaw_joint",
        JointActuatorSpec(
            "B7629-22",
            110.93435346190293,
            7.062300285068,
            135.0,
            162.0,
            20.94395102393195,
            104.71975511965977,
            6.178465552059926,
            0.0281,
            "waist",
        ),
    ),
    (
        r".*_(?:hip_pitch|hip_roll|hip_yaw|knee_pitch)_joint",
        JointActuatorSpec(
            "B7629-22",
            110.93435346190293,
            7.062300285068,
            135.0,
            162.0,
            20.94395102393195,
            104.71975511965977,
            6.178465552059926,
            0.0281,
            "legs",
        ),
    ),
    (
        r".*_ankle_pitch_joint",
        JointActuatorSpec(
            "B6025_ankle_pitch",
            141.70426482443713,
            9.021173681862706,
            132.0,
            158.4,
            16.639969088513936,
            83.19984544256968,
            9.016370915802705,
            0.0358941096,
            "feet",
        ),
    ),
    (
        r".*_ankle_roll_joint",
        JointActuatorSpec(
            "B6025_ankle_roll",
            52.646862382943205,
            3.3516033547054644,
            72.0,
            86.4,
            23.771384412162767,
            118.85692206081384,
            12.880529879718152,
            0.01333560603,
            "feet",
        ),
    ),
)


def actuator_spec(joint_name: str) -> JointActuatorSpec:
    matches = [spec for pattern, spec in _ACTUATOR_PATTERNS if re.fullmatch(pattern, joint_name)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one Booster actuator spec for {joint_name!r}, got {len(matches)}"
        )
    return matches[0]


JOINT_ACTUATOR_SPECS = tuple(actuator_spec(name) for name in CONTROL_JOINT_NAMES)
ACTION_SCALE_CONTROL = tuple(spec.action_scale for spec in JOINT_ACTUATOR_SPECS)

SIM_DT = 0.005
DECIMATION = 4
CONTROL_HZ = 1.0 / (SIM_DT * DECIMATION)
ACTION_CLIP = 10.0
ACTUATOR_DELAY_FRAMES = (0, 8)
SOFT_JOINT_LIMIT_FACTOR = 0.9

TERRAIN = {
    "size": (10.0, 10.0),
    "border_width": 20.0,
    "border_height": 1.0,
    "num_rows": 5,
    "num_cols": 10,
    "horizontal_scale": 0.1,
    "vertical_scale": 0.005,
    "slope_threshold": 0.75,
    "noise_range": (0.0, 0.01),
    "noise_step": 0.01,
    "subterrain_border_width": 0.25,
    "difficulty_range": (0.0, 1.0),
}

STARTUP_DR = {
    "sliding_friction_range": (0.3, 1.2),
    "static_friction_range_source": (0.3, 1.6),
    "restitution_range_source": (0.0, 0.5),
    "joint_default_pos_range": (-0.01, 0.01),
    "joint_default_vel_range": (-0.5, 0.5),
    "trunk_com_x": (-0.025, 0.025),
    "trunk_com_y": (-0.05, 0.05),
    "trunk_com_z": (-0.05, 0.05),
}

PUSH_INTERVAL_S = (1.0, 3.0)
PUSH_VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

# MotionCommand applies these around the selected clip start.  The collector owns
# motion assignment, so these are the reset ranges that matter for its explicit
# motion-start reset.
MOTION_POSE_RANGE = {
    "x": (-0.05, 0.05),
    "y": (-0.05, 0.05),
    "z": (-0.01, 0.01),
    "roll": (-0.1, 0.1),
    "pitch": (-0.1, 0.1),
    "yaw": (-0.2, 0.2),
}
MOTION_VELOCITY_RANGE = PUSH_VELOCITY_RANGE
MOTION_JOINT_POSITION_RANGE = (-0.1, 0.1)

# These reset events are retained in metadata for auditing.  They run in the
# original manager reset path, while MotionCommand subsequently places the robot
# at the selected motion start.
TASK_RESET_EVENT_RANGES = {
    "joint_position": (-0.15, 0.15),
    "root_linear_x": (-0.75, 0.75),
    "root_linear_y": (-0.75, 0.75),
    "root_linear_z": (-0.3, 0.3),
    "root_angular_roll": (-0.78, 0.78),
    "root_angular_pitch": (-0.78, 0.78),
    "root_angular_yaw": (-1.17, 1.17),
}

POLICY_PROPRIO_NOISE = {
    "base_ang_vel": (-0.2, 0.2),
    "joint_pos": (-0.01, 0.01),
    "joint_vel": (-0.5, 0.5),
    "last_action": (-0.1, 0.1),
}

ROBUST_COMMAND = {
    "delay_frames": (0, 3, 5, 10, 20, 30),
    "delay_probs": (0.55, 0.20, 0.12, 0.07, 0.04, 0.02),
    "delay_resample_prob": 0.05,
    "packet_drop_prob": 0.02,
    "packet_drop_steps_range": (1, 3),
    "future_frame_drop_prob": 0.02,
    "joint_pos_noise_range": (-0.005, 0.005),
    "joint_vel_noise_range": (-0.10, 0.10),
    "joint_pos_bias_range": (-0.01, 0.01),
    "joint_vel_bias_range": (-0.05, 0.05),
    "anchor_ori_noise_range": (-0.03, 0.03),
}


def source_paths(booster_train_root: Path = DEFAULT_BOOSTER_TRAIN_ROOT) -> dict[str, Path]:
    root = booster_train_root.expanduser().resolve()
    run = root / RUN_RELATIVE_PATH
    return {
        "booster_train_root": root,
        "run_dir": run,
        "env_yaml": run / "params/env.yaml",
        "agent_yaml": run / "params/agent.yaml",
        "run_diff": run / "git/booster_train.diff",
        "mjcf": root / T2_MJCF_RELATIVE_PATH,
    }


def _load_persisted_yaml(path: Path) -> dict[str, Any]:
    """Load Isaac Lab's tagged YAML without importing Isaac Lab classes."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to validate the persisted Booster run") from exc

    class IsaacYamlLoader(yaml.SafeLoader):
        pass

    def construct_unknown(loader, _tag_suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)

    IsaacYamlLoader.add_multi_constructor("", construct_unknown)
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.load(stream, Loader=IsaacYamlLoader)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in persisted Booster config: {path}")
    return value


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same_value(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, (tuple, list)):
        return (
            isinstance(actual, (tuple, list))
            and len(actual) == len(expected)
            and all(_same_value(left, right) for left, right in zip(actual, expected, strict=True))
        )
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and math.isclose(
            float(actual), float(expected), rel_tol=1.0e-10, abs_tol=1.0e-12
        )
    return actual == expected


def _resolve_joint_value(value: Any, joint_name: str) -> Any:
    if not isinstance(value, dict):
        return value
    matches = [item for pattern, item in value.items() if re.fullmatch(pattern, joint_name)]
    if len(matches) != 1:
        raise ValueError(
            f"Persisted Booster mapping must match {joint_name!r} exactly once; got {len(matches)}"
        )
    return matches[0]


def validate_persisted_contract(
    booster_train_root: Path = DEFAULT_BOOSTER_TRAIN_ROOT,
) -> dict[str, Any]:
    """Fail fast unless the frozen collector constants match the saved Booster run."""
    paths = source_paths(booster_train_root)
    required = (paths["env_yaml"], paths["agent_yaml"], paths["run_diff"])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Persisted Booster run contract is incomplete: {missing}")

    env = _load_persisted_yaml(paths["env_yaml"])
    agent = _load_persisted_yaml(paths["agent_yaml"])
    checks: list[str] = []

    def expect(label: str, actual: Any, expected: Any) -> None:
        if not _same_value(actual, expected):
            raise ValueError(
                f"Persisted Booster contract mismatch at {label}: "
                f"saved={actual!r}, collector={expected!r}"
            )
        checks.append(label)

    expect("sim.dt", env["sim"]["dt"], SIM_DT)
    expect("decimation", env["decimation"], DECIMATION)
    expect(
        "scene.robot.soft_joint_pos_limit_factor",
        env["scene"]["robot"]["soft_joint_pos_limit_factor"],
        SOFT_JOINT_LIMIT_FACTOR,
    )
    expect("agent.experiment_name", agent["experiment_name"], EXPERIMENT_NAME)
    expect("agent.clip_actions", agent["clip_actions"], ACTION_CLIP)
    for key, expected in {
        "token_dim": 32,
        "max_num_tokens": 2,
        "quantizer_levels": 32,
        "num_encoder_frames": 10,
        "num_joints": len(POLICY_JOINT_NAMES),
    }.items():
        expect(f"agent.policy.{key}", agent["policy"][key], expected)
    expect(
        "agent.policy.tokenizer_feature_dims",
        agent["policy"]["tokenizer_feature_dims"],
        {"command_multi_future_nonflat": 620, "motion_anchor_ori_b_mf_nonflat": 60},
    )
    expect(
        "agent.policy.encoder_input_features",
        agent["policy"]["encoder_input_features"],
        ["command_multi_future_nonflat", "motion_anchor_ori_b_mf_nonflat"],
    )

    action = env["actions"]["joint_pos"]
    expect(
        "actions.joint_pos.class_type",
        action["class_type"],
        "booster_rl_tasks.tasks.manager_based.general_tracking.mdp.actions:ResidualJointPositionAction",
    )
    expect("actions.joint_pos.use_default_offset", action["use_default_offset"], True)
    expect("actions.joint_pos.command_name", action["command_name"], "motion")
    for joint_name, expected in zip(CONTROL_JOINT_NAMES, ACTION_SCALE_CONTROL, strict=True):
        expect(
            f"actions.joint_pos.scale.{joint_name}",
            _resolve_joint_value(action["scale"], joint_name),
            expected,
        )

    actuator_groups = env["scene"]["robot"]["actuators"]
    for joint_name, spec in zip(CONTROL_JOINT_NAMES, JOINT_ACTUATOR_SPECS, strict=True):
        group = actuator_groups[spec.delay_group]
        for key, expected in {
            "stiffness": spec.stiffness,
            "damping": spec.damping,
            "effort_limit": spec.effort_limit,
            "effort_limit_sim": spec.effort_limit_sim,
            "velocity_limit": spec.velocity_limit,
            "velocity_limit_sim": spec.velocity_limit_sim,
            "knee_point_velocity": spec.knee_point_velocity,
            "armature": spec.armature,
        }.items():
            expect(
                f"scene.robot.actuators.{spec.delay_group}.{key}.{joint_name}",
                _resolve_joint_value(group[key], joint_name),
                expected,
            )
        expect(f"scene.robot.actuators.{spec.delay_group}.min_delay", group["min_delay"], 0)
        expect(f"scene.robot.actuators.{spec.delay_group}.max_delay", group["max_delay"], 8)
        model_cfgs = group["booster_joint_cfgs"]
        model_cfg = (
            model_cfgs
            if "joint_model_name" in model_cfgs
            else _resolve_joint_value(model_cfgs, joint_name)
        )
        expect(
            f"scene.robot.actuators.{spec.delay_group}.model.{joint_name}",
            model_cfg["joint_model_name"],
            spec.model,
        )
        expect(
            f"scene.robot.actuators.{spec.delay_group}.damping_ratio.{joint_name}",
            model_cfg["damping_ratio"],
            2.0,
        )

    terrain = env["scene"]["terrain"]["terrain_generator"]
    for key in (
        "size",
        "border_width",
        "border_height",
        "num_rows",
        "num_cols",
        "horizontal_scale",
        "vertical_scale",
        "slope_threshold",
        "difficulty_range",
    ):
        expect(f"scene.terrain.{key}", terrain[key], TERRAIN[key])
    saved_subterrain = terrain["sub_terrains"]["steps"]
    for saved_key, contract_key in {
        "size": "size",
        "border_width": "subterrain_border_width",
        "horizontal_scale": "horizontal_scale",
        "vertical_scale": "vertical_scale",
        "slope_threshold": "slope_threshold",
        "noise_range": "noise_range",
        "noise_step": "noise_step",
    }.items():
        expect(
            f"scene.terrain.steps.{saved_key}", saved_subterrain[saved_key], TERRAIN[contract_key]
        )
    expect("scene.terrain.steps.proportion", saved_subterrain["proportion"], 1.0)

    command = env["commands"]["motion"]
    expect(
        "commands.motion.default_motion_joint_names",
        command["default_motion_joint_names"],
        list(CONTROL_JOINT_NAMES),
    )
    expect("commands.motion.num_future_frames", command["num_future_frames"], 10)
    expect("commands.motion.frame_interval", command["frame_interval"], 0)
    expect("commands.motion.pose_range", command["pose_range"], MOTION_POSE_RANGE)
    expect("commands.motion.velocity_range", command["velocity_range"], MOTION_VELOCITY_RANGE)
    expect(
        "commands.motion.joint_position_range",
        command["joint_position_range"],
        MOTION_JOINT_POSITION_RANGE,
    )
    expect("commands.motion.obs_motion_delay_frames", command["obs_motion_delay_frames"], [0])
    expect("commands.motion.obs_motion_delay_probs", command["obs_motion_delay_probs"], [1.0])

    policy = env["observations"]["policy"]
    robust = policy["command"]["params"].copy()
    expect("observations.policy.command.command_name", robust.pop("command_name"), "motion")
    expect("observations.policy.command.robust", robust, ROBUST_COMMAND)
    expect(
        "observations.policy.projected_gravity.history_length",
        policy["projected_gravity"]["history_length"],
        10,
    )
    for term, noise_key in (
        ("base_ang_vel", "base_ang_vel"),
        ("joint_pos", "joint_pos"),
        ("joint_vel", "joint_vel"),
        ("actions", "last_action"),
    ):
        expect(f"observations.policy.{term}.history_length", policy[term]["history_length"], 10)
        noise = policy[term]["noise"]
        expect(
            f"observations.policy.{term}.noise",
            (noise["n_min"], noise["n_max"]),
            POLICY_PROPRIO_NOISE[noise_key],
        )

    events = env["events"]
    expect(
        "events.physics_material.static_friction_range",
        events["physics_material"]["params"]["static_friction_range"],
        STARTUP_DR["static_friction_range_source"],
    )
    expect(
        "events.physics_material.dynamic_friction_range",
        events["physics_material"]["params"]["dynamic_friction_range"],
        STARTUP_DR["sliding_friction_range"],
    )
    expect(
        "events.physics_material.restitution_range",
        events["physics_material"]["params"]["restitution_range"],
        STARTUP_DR["restitution_range_source"],
    )
    expect(
        "events.add_joint_default_pos",
        events["add_joint_default_pos"]["params"]["pos_distribution_params"],
        STARTUP_DR["joint_default_pos_range"],
    )
    expect(
        "events.add_joint_default_vel",
        events["add_joint_default_vel"]["params"]["vel_distribution_params"],
        STARTUP_DR["joint_default_vel_range"],
    )
    saved_com = events["base_com"]["params"]["com_range"]
    for axis in ("x", "y", "z"):
        expect(f"events.base_com.{axis}", saved_com[axis], STARTUP_DR[f"trunk_com_{axis}"])
    expect(
        "events.push_robot.interval_range_s",
        events["push_robot"]["interval_range_s"],
        PUSH_INTERVAL_S,
    )
    expect(
        "events.push_robot.velocity_range",
        events["push_robot"]["params"]["velocity_range"],
        PUSH_VELOCITY_RANGE,
    )

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    return {
        "validated": True,
        "checks": len(checks),
        "env_yaml_sha256": sha256(paths["env_yaml"]),
        "agent_yaml_sha256": sha256(paths["agent_yaml"]),
        "run_diff_sha256": sha256(paths["run_diff"]),
    }


def contract_metadata(booster_train_root: Path = DEFAULT_BOOSTER_TRAIN_ROOT) -> dict[str, Any]:
    paths = source_paths(booster_train_root)
    return {
        "task_id": TASK_ID,
        "experiment_name": EXPERIMENT_NAME,
        "task_name": TASK_NAME,
        "run_name": RUN_NAME,
        "source_paths": {key: str(value) for key, value in paths.items()},
        "sim_dt": SIM_DT,
        "decimation": DECIMATION,
        "control_hz": CONTROL_HZ,
        "action_clip": ACTION_CLIP,
        "action_scale_control": list(ACTION_SCALE_CONTROL),
        "actuator_delay_frames": list(ACTUATOR_DELAY_FRAMES),
        "actuators": [asdict(spec) for spec in JOINT_ACTUATOR_SPECS],
        "terrain": TERRAIN,
        "startup_dr": STARTUP_DR,
        "push_interval_s": PUSH_INTERVAL_S,
        "push_velocity_range": PUSH_VELOCITY_RANGE,
        "motion_pose_range": MOTION_POSE_RANGE,
        "motion_velocity_range": MOTION_VELOCITY_RANGE,
        "motion_joint_position_range": MOTION_JOINT_POSITION_RANGE,
        "task_reset_event_ranges": TASK_RESET_EVENT_RANGES,
        "policy_proprio_noise": POLICY_PROPRIO_NOISE,
        "robust_command": ROBUST_COMMAND,
    }
