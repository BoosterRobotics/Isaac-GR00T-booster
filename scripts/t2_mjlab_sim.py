#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal MJLab simulator for the persisted Booster T2 physical contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from t2_booster_contract import (
    ACTION_SCALE_CONTROL,
    ACTUATOR_DELAY_FRAMES,
    BODY_NAMES,
    CONTROL_JOINT_NAMES,
    DECIMATION,
    DEFAULT_BOOSTER_TRAIN_ROOT,
    DEFAULT_JOINT_POS,
    JOINT_ACTUATOR_SPECS,
    MOTION_JOINT_POSITION_RANGE,
    MOTION_POSE_RANGE,
    MOTION_VELOCITY_RANGE,
    PUSH_INTERVAL_S,
    PUSH_VELOCITY_RANGE,
    SIM_DT,
    SOFT_JOINT_LIMIT_FACTOR,
    STARTUP_DR,
    TERRAIN,
    contract_metadata,
    source_paths,
    validate_persisted_contract,
)


@dataclass(frozen=True)
class T2MjlabAsset:
    mjcf_path: Path


def _quat_mul_xyzw(left, right):
    import torch

    lx, ly, lz, lw = left.unbind(dim=-1)
    rx, ry, rz, rw = right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        dim=-1,
    )


def _quat_rotate_inverse_xyzw(quaternion, vector):
    import torch

    inverse_xyz = -quaternion[..., :3]
    cross = 2.0 * torch.cross(inverse_xyz, vector, dim=-1)
    return vector + quaternion[..., 3:4] * cross + torch.cross(inverse_xyz, cross, dim=-1)


def _sample_uniform(shape: tuple[int, ...], value_range: tuple[float, float], device: str):
    import torch

    return torch.empty(shape, device=device).uniform_(*value_range)


def _randomize_joint_defaults(env, env_ids, position_range, velocity_range) -> None:
    """Match Booster's startup default-position/default-velocity events."""
    import torch

    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    position = robot.data.default_joint_pos[env_ids].clone()
    velocity = robot.data.default_joint_vel[env_ids].clone()
    position += _sample_uniform(position.shape, position_range, env.device)
    velocity += _sample_uniform(velocity.shape, velocity_range, env.device)
    robot.data.default_joint_pos[env_ids] = position
    robot.data.default_joint_vel[env_ids] = velocity

    action = env.action_manager.get_term("actions")
    action._offset[env_ids] = position[:, action.target_ids]


def _observation_joint_pos(env):
    return env.scene["robot"].data.joint_pos


def _zero_reward(env):
    import torch

    return torch.zeros(env.num_envs, device=env.device)


def _clean_robot_spec(mjcf_path: Path):
    import mujoco

    spec = mujoco.MjSpec.from_file(str(mjcf_path))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for geom in list(spec.geoms):
        if geom.name == "ground":
            spec.delete(geom)
    for light in list(spec.lights):
        spec.delete(light)
    for joint in spec.joints:
        if joint.name != "world_joint":
            joint.actfrclimited = False
    return spec


def _build_env_cfg(
    *,
    mjcf_path: Path,
    num_envs: int,
    max_episode_length_s: float,
    seed: int,
    disable_dr: bool,
):
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs import ManagerBasedRlEnvCfg, mdp as mjlab_mdp
    from mjlab.envs.mdp import dr as mjlab_dr, terminations as mjlab_terminations
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.scene import SceneCfg
    from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg
    from mjlab.sim import MujocoCfg, SimulationCfg
    from mjlab.terrains import HfRandomUniformTerrainCfg, TerrainEntityCfg, TerrainGeneratorCfg
    from t2_booster_mjlab_actuator import BoosterDelayedActuatorCfg

    leaders: set[str] = set()
    actuators = []
    for joint_name, spec in zip(CONTROL_JOINT_NAMES, JOINT_ACTUATOR_SPECS, strict=True):
        leader = spec.delay_group not in leaders
        leaders.add(spec.delay_group)
        actuators.append(
            BoosterDelayedActuatorCfg(
                target_names_expr=(joint_name,),
                stiffness=spec.stiffness,
                damping=spec.damping,
                effort_limit=spec.effort_limit,
                velocity_limit=spec.velocity_limit,
                knee_point_velocity=spec.knee_point_velocity,
                armature=spec.armature,
                delay_min_lag=ACTUATOR_DELAY_FRAMES[0],
                delay_max_lag=ACTUATOR_DELAY_FRAMES[1],
                delay_group=spec.delay_group,
                delay_group_leader=leader,
            )
        )

    robot_cfg = EntityCfg(
        spec_fn=lambda: _clean_robot_spec(mjcf_path),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.05),
            rot=(1.0, 0.0, 0.0, 0.0),
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            joint_pos=dict(zip(CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS, strict=True)),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators),
            soft_joint_pos_limit_factor=SOFT_JOINT_LIMIT_FACTOR,
        ),
        sort_actuators=True,
    )
    terrain_generator = TerrainGeneratorCfg(
        seed=seed,
        curriculum=False,
        size=TERRAIN["size"],
        border_width=TERRAIN["border_width"],
        border_height=TERRAIN["border_height"],
        num_rows=TERRAIN["num_rows"],
        num_cols=TERRAIN["num_cols"],
        color_scheme="none",
        difficulty_range=TERRAIN["difficulty_range"],
        sub_terrains={
            "steps": HfRandomUniformTerrainCfg(
                proportion=1.0,
                size=TERRAIN["size"],
                noise_range=TERRAIN["noise_range"],
                noise_step=TERRAIN["noise_step"],
                horizontal_scale=TERRAIN["horizontal_scale"],
                vertical_scale=TERRAIN["vertical_scale"],
                border_width=TERRAIN["subterrain_border_width"],
            )
        },
    )
    terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=terrain_generator,
        env_spacing=2.5,
        textures=(),
        materials=(),
        lights=(),
    )
    sensors = (
        ContactSensorCfg(
            name="body_contact",
            primary=ContactMatch(mode="body", pattern=BODY_NAMES, entity="robot"),
            fields=("found", "force"),
            reduce="netforce",
            history_length=DECIMATION,
        ),
    )
    observations = {
        "actor": ObservationGroupCfg(
            terms={"joint_pos": ObservationTermCfg(func=_observation_joint_pos)},
            concatenate_terms=True,
            enable_corruption=False,
        )
    }
    actions = {
        "actions": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=CONTROL_JOINT_NAMES,
            preserve_order=True,
            scale=dict(zip(CONTROL_JOINT_NAMES, ACTION_SCALE_CONTROL, strict=True)),
            use_default_offset=True,
        )
    }
    events = {}
    if not disable_dr:
        events = {
            "physics_material": EventTermCfg(
                mode="startup",
                func=mjlab_dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=".*"),
                    "ranges": STARTUP_DR["sliding_friction_range"],
                    "operation": "abs",
                    "axes": [0],
                },
            ),
            "joint_defaults": EventTermCfg(
                mode="startup",
                func=_randomize_joint_defaults,
                params={
                    "position_range": STARTUP_DR["joint_default_pos_range"],
                    "velocity_range": STARTUP_DR["joint_default_vel_range"],
                },
            ),
            "base_com": EventTermCfg(
                mode="startup",
                func=mjlab_dr.body_com_offset,
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
                    "operation": "add",
                    "ranges": {
                        0: STARTUP_DR["trunk_com_x"],
                        1: STARTUP_DR["trunk_com_y"],
                        2: STARTUP_DR["trunk_com_z"],
                    },
                },
            ),
            "push_robot": EventTermCfg(
                mode="interval",
                func=mjlab_mdp.push_by_setting_velocity,
                interval_range_s=PUSH_INTERVAL_S,
                params={"velocity_range": PUSH_VELOCITY_RANGE},
            ),
        }

    return ManagerBasedRlEnvCfg(
        decimation=DECIMATION,
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.5,
            terrain=terrain,
            entities={"robot": robot_cfg},
            sensors=sensors,
        ),
        observations=observations,
        actions=actions,
        rewards={"collector": RewardTermCfg(func=_zero_reward, weight=0.0)},
        terminations={
            "time_out": TerminationTermCfg(func=mjlab_terminations.time_out, time_out=True)
        },
        events=events,
        seed=seed,
        sim=SimulationCfg(
            nconmax=512,
            njmax=4096,
            contact_sensor_maxmatch=256,
            mujoco=MujocoCfg(timestep=SIM_DT),
        ),
        episode_length_s=max_episode_length_s,
        auto_reset=False,
        scale_rewards_by_dt=False,
    )


class T2MjlabSimulator:
    """Small MJLab surface required by the GR00T data collector."""

    def __init__(self, manager_env: Any):
        import torch

        self._manager = manager_env
        self.robot = manager_env.scene["robot"]
        self.device = str(manager_env.device)
        self.num_envs = int(manager_env.num_envs)
        self.env_origins = manager_env.scene.env_origins
        self.dof_names = CONTROL_JOINT_NAMES
        self.body_names = BODY_NAMES

        manager_joint_names = tuple(self.robot.joint_names)
        manager_body_names = tuple(self.robot.body_names)
        missing_joints = [name for name in self.dof_names if name not in manager_joint_names]
        missing_bodies = [name for name in self.body_names if name not in manager_body_names]
        if missing_joints or missing_bodies:
            raise ValueError(
                f"MJLab T2 asset mismatch: missing_joints={missing_joints}, "
                f"missing_bodies={missing_bodies}"
            )
        self._joint_ids = torch.tensor(
            [manager_joint_names.index(name) for name in self.dof_names],
            device=self.device,
            dtype=torch.long,
        )
        self._body_ids = torch.tensor(
            [manager_body_names.index(name) for name in self.body_names],
            device=self.device,
            dtype=torch.long,
        )
        action_names = tuple(manager_env.action_manager.get_term("actions").target_names)
        if action_names != self.dof_names:
            raise ValueError(
                "MJLab action order must equal Booster control order: "
                f"actions={action_names}, control={self.dof_names}"
            )
        self.gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(self.num_envs, 1)
        nominal = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.default_dof_pos_offset = (
            self.robot.data.default_joint_pos[:, self._joint_ids] - nominal
        )
        self._refresh()

    def _read_contact_forces(self):
        import torch

        forces = torch.zeros(
            self.num_envs, len(self.body_names), 3, device=self.device, dtype=torch.float32
        )
        sensor = self._manager.scene.sensors.get("body_contact")
        if sensor is None or sensor.data.force is None:
            return forces
        body_index = {name: index for index, name in enumerate(self.body_names)}
        for sensor_index, name in enumerate(sensor.primary_names):
            index = body_index.get(name.split("/")[-1])
            if index is not None:
                forces[:, index] = sensor.data.force[:, sensor_index]
        return forces

    def _refresh(self) -> None:
        import torch

        data = self.robot.data
        self.dof_pos = data.joint_pos[:, self._joint_ids].clone()
        self.dof_vel = data.joint_vel[:, self._joint_ids].clone()
        root_pose_wxyz = data.root_link_pose_w.clone()
        root_velocity = data.root_link_vel_w.clone()
        self.base_quat = root_pose_wxyz[:, [4, 5, 6, 3]]
        self.robot_root_states = torch.cat(
            (root_pose_wxyz[:, :3], self.base_quat, root_velocity), dim=-1
        )
        self.base_ang_vel = _quat_rotate_inverse_xyzw(self.base_quat, root_velocity[:, 3:6])
        self.projected_gravity = _quat_rotate_inverse_xyzw(self.base_quat, self.gravity)
        body_pose = data.body_link_pose_w[:, self._body_ids]
        self.body_pos = body_pose[..., :3].clone()
        self.contact_forces = self._read_contact_forces()

    def reset_from_motion_starts(
        self,
        *,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_lin_vel: np.ndarray,
        root_ang_vel: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        enable_dr: bool,
    ) -> None:
        from mjlab.utils.lab_api.math import quat_from_euler_xyz
        import torch

        expected = self.num_envs
        arrays = {
            "root_pos": (root_pos, (expected, 3)),
            "root_quat_wxyz": (root_quat_wxyz, (expected, 4)),
            "root_lin_vel": (root_lin_vel, (expected, 3)),
            "root_ang_vel": (root_ang_vel, (expected, 3)),
            "joint_pos": (joint_pos, (expected, len(self.dof_names))),
            "joint_vel": (joint_vel, (expected, len(self.dof_names))),
        }
        tensors = {}
        for name, (value, shape) in arrays.items():
            if np.shape(value) != shape:
                raise ValueError(f"{name} must have shape {shape}, got {np.shape(value)}")
            tensors[name] = torch.as_tensor(value, dtype=torch.float32, device=self.device).clone()

        if enable_dr:
            for index, axis in enumerate(("x", "y", "z")):
                tensors["root_pos"][:, index] += _sample_uniform(
                    (expected,), MOTION_POSE_RANGE[axis], self.device
                )
                tensors["root_lin_vel"][:, index] += _sample_uniform(
                    (expected,), MOTION_VELOCITY_RANGE[axis], self.device
                )
            rpy = []
            for axis in ("roll", "pitch", "yaw"):
                rpy.append(_sample_uniform((expected,), MOTION_POSE_RANGE[axis], self.device))
                tensors["root_ang_vel"][:, len(rpy) - 1] += _sample_uniform(
                    (expected,), MOTION_VELOCITY_RANGE[axis], self.device
                )
            root_xyzw = tensors["root_quat_wxyz"][:, [1, 2, 3, 0]]
            rotation_noise = quat_from_euler_xyz(*rpy)[:, [1, 2, 3, 0]]
            root_xyzw = _quat_mul_xyzw(rotation_noise, root_xyzw)
            tensors["root_quat_wxyz"] = root_xyzw[:, [3, 0, 1, 2]]
            tensors["joint_pos"] += _sample_uniform(
                tensors["joint_pos"].shape, MOTION_JOINT_POSITION_RANGE, self.device
            )

        env_ids = torch.arange(expected, dtype=torch.long, device=self.device)
        self._manager.reset(env_ids=env_ids)
        root_state = torch.cat(
            (
                tensors["root_pos"] + self.env_origins,
                tensors["root_quat_wxyz"],
                tensors["root_lin_vel"],
                tensors["root_ang_vel"],
            ),
            dim=-1,
        )
        joint_limits = self.robot.data.soft_joint_pos_limits[:, self._joint_ids]
        tensors["joint_pos"] = tensors["joint_pos"].clamp(
            joint_limits[..., 0], joint_limits[..., 1]
        )
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            tensors["joint_pos"],
            tensors["joint_vel"],
            joint_ids=self._joint_ids,
            env_ids=env_ids,
        )
        self._manager.scene.write_data_to_sim()
        self._manager.sim.forward()
        self._manager.sim.sense()
        self._manager._manual_reset_pending[env_ids] = False
        self._refresh()

    def park(self, env_indices: np.ndarray) -> None:
        """Keep completed environments finite while longer clips finish."""
        import torch

        env_indices = np.asarray(env_indices, dtype=np.int64).reshape(-1)
        if not len(env_indices):
            return
        env_ids = torch.as_tensor(env_indices, dtype=torch.long, device=self.device)
        root_state = torch.zeros((len(env_indices), 13), dtype=torch.float32, device=self.device)
        root_state[:, :3] = self.env_origins[env_ids]
        root_state[:, 2] += 1.05
        root_state[:, 3] = 1.0
        joint_pos = self.robot.data.default_joint_pos[env_ids][:, self._joint_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)

        self._manager.action_manager.reset(env_ids)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            joint_ids=self._joint_ids,
            env_ids=env_ids,
        )
        self._manager.scene.write_data_to_sim()
        self._manager.sim.forward()
        self._manager.sim.sense()
        self._manager._manual_reset_pending[env_ids] = False
        self._refresh()

    def absolute_joint_targets_to_action(
        self, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Clamp absolute control-order targets and convert them to MJLab actions."""
        import torch

        expected_shape = (self.num_envs, len(self.dof_names))
        if np.shape(targets) != expected_shape:
            raise ValueError(
                f"Joint targets must have shape {expected_shape}, got {np.shape(targets)}"
            )
        target_tensor = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits[:, self._joint_ids]
        clamped = target_tensor.clamp(limits[..., 0], limits[..., 1])
        defaults = self.robot.data.default_joint_pos[:, self._joint_ids]
        scale = torch.as_tensor(ACTION_SCALE_CONTROL, dtype=torch.float32, device=self.device)
        action = (clamped - defaults) / scale
        return action.detach().cpu().numpy(), clamped.detach().cpu().numpy()

    def step(self, action: np.ndarray):
        import torch

        action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        _observation, _reward, terminated, truncated, info = self._manager.step(action_tensor)
        self._refresh()
        return terminated, truncated, info

    def qpos(self, env_index: int = 0) -> np.ndarray:
        import torch

        root_xyzw = self.robot_root_states[env_index, 3:7]
        root_wxyz = root_xyzw[[3, 0, 1, 2]]
        value = torch.cat(
            (
                self.robot_root_states[env_index, :3] - self.env_origins[env_index],
                root_wxyz,
                self.dof_pos[env_index],
            )
        )
        return value.detach().cpu().numpy().astype(np.float64)

    def close(self) -> None:
        self._manager.close()


class T2QposRenderer:
    """Pure MuJoCo renderer for policy/reference qpos playback."""

    def __init__(
        self,
        xml_path: Path,
        render_size: int = 480,
        *,
        camera_distance: float = 3.0,
        camera_azimuth: float = 135.0,
        camera_elevation: float = -18.0,
    ):
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, render_size)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, render_size)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=render_size, width=render_size)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = camera_distance
        self.camera.azimuth = camera_azimuth
        self.camera.elevation = camera_elevation
        if self.model.nq != 38:
            raise ValueError(f"Expected T2 renderer nq=38, got {self.model.nq}")

    def render_qpos(self, qpos: np.ndarray) -> np.ndarray:
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if qpos.size != self.model.nq:
            raise ValueError(f"Expected qpos size {self.model.nq}, got {qpos.size}")
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        self._mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [qpos[0], qpos[1], max(qpos[2], 0.75)]
        self.renderer.update_scene(self.data, camera=self.camera)
        return np.ascontiguousarray(self.renderer.render()[..., :3].astype(np.uint8))

    def close(self) -> None:
        self.renderer.close()


def build_t2_mjlab_simulator(
    *,
    booster_train_root: Path = DEFAULT_BOOSTER_TRAIN_ROOT,
    mjcf_path: Path | None = None,
    num_envs: int,
    max_episode_length_s: float,
    device: str,
    seed: int,
    disable_dr: bool,
) -> tuple[T2MjlabSimulator, dict[str, Any], T2MjlabAsset]:
    from mjlab.envs import ManagerBasedRlEnv

    paths = source_paths(booster_train_root)
    validation = validate_persisted_contract(booster_train_root)
    resolved_mjcf = (mjcf_path or paths["mjcf"]).expanduser().resolve()
    if not resolved_mjcf.is_file():
        raise FileNotFoundError(f"Booster T2 MJCF does not exist: {resolved_mjcf}")

    cfg = _build_env_cfg(
        mjcf_path=resolved_mjcf,
        num_envs=num_envs,
        max_episode_length_s=max_episode_length_s,
        seed=seed,
        disable_dr=disable_dr,
    )
    manager = ManagerBasedRlEnv(cfg, device=device)
    simulator = T2MjlabSimulator(manager)
    build_info = {
        "contract": {
            **contract_metadata(booster_train_root),
            "validation": validation,
        },
        "mjcf_path": str(resolved_mjcf),
        "domain_randomization_enabled": not disable_dr,
        "termination_policy": "time_out_only_collect_full_motion",
        "restitution_mapping": "not_available_in_mujoco_contact_model",
        "friction_mapping": "source_dynamic_range_to_mujoco_sliding_friction",
        "terrain_slope_threshold_mapping": "not_available_in_mjlab_1_4_heightfield_cfg",
    }
    return simulator, build_info, T2MjlabAsset(resolved_mjcf)
