#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MJLab implementation of the delayed Booster torque-speed actuator."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg
from mjlab.entity import Entity
import mujoco
import mujoco_warp as mjwarp
import torch


def knee_point_effort_limit(
    velocity: torch.Tensor,
    effort_limit: torch.Tensor,
    knee_point_velocity: torch.Tensor,
    velocity_limit: torch.Tensor,
) -> torch.Tensor:
    denominator = torch.clamp(velocity_limit - knee_point_velocity, min=1.0e-6)
    linear_limit = effort_limit * (velocity_limit - velocity.abs()) / denominator
    maximum = torch.minimum(torch.clamp(linear_limit, min=0.0), effort_limit)
    maximum = torch.where(torch.isfinite(velocity_limit), maximum, effort_limit)
    return torch.where(velocity_limit > 0.0, maximum, torch.zeros_like(maximum))


@dataclass(kw_only=True)
class BoosterDelayedActuatorCfg(IdealPdActuatorCfg):
    velocity_limit: float
    knee_point_velocity: float
    delay_group: str
    delay_group_leader: bool = False
    delay_hold_prob: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.velocity_limit <= 0.0:
            raise ValueError("velocity_limit must be positive")
        if not 0.0 <= self.knee_point_velocity <= self.velocity_limit:
            raise ValueError("knee_point_velocity must be in [0, velocity_limit]")
        if self.delay_max_lag > 0 and self.delay_hold_prob != 1.0:
            raise ValueError("The Booster run samples one actuator lag per reset")

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> BoosterDelayedActuator:
        return BoosterDelayedActuator(self, entity, target_ids, target_names)


class BoosterDelayedActuator(IdealPdActuator[BoosterDelayedActuatorCfg]):
    cfg: BoosterDelayedActuatorCfg

    def __init__(
        self,
        cfg: BoosterDelayedActuatorCfg,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.velocity_limit: torch.Tensor | None = None
        self.knee_point_velocity: torch.Tensor | None = None
        self._joint_velocity: torch.Tensor | None = None

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self.target_names))
        self.velocity_limit = torch.full(
            shape, self.cfg.velocity_limit, dtype=torch.float, device=device
        )
        self.knee_point_velocity = torch.full(
            shape, self.cfg.knee_point_velocity, dtype=torch.float, device=device
        )
        self._joint_velocity = torch.zeros(shape, dtype=torch.float, device=device)
        self._resample_delay(None)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self._resample_delay(env_ids)

    def _resample_delay(self, env_ids: torch.Tensor | slice | None) -> None:
        if self._delay_buffer is None:
            return
        assert self.force_limit is not None
        all_env_ids = torch.arange(self.force_limit.shape[0], device=self.force_limit.device)
        selected_env_ids = all_env_ids if env_ids is None else all_env_ids[env_ids]
        registry = getattr(self.entity, "_booster_t2_delay_group_lags", None)
        if registry is None:
            registry = {}
            setattr(self.entity, "_booster_t2_delay_group_lags", registry)

        group = self.cfg.delay_group
        if self.cfg.delay_group_leader:
            if group not in registry:
                registry[group] = torch.zeros(
                    self.force_limit.shape[0], dtype=torch.long, device=self.force_limit.device
                )
            registry[group][selected_env_ids] = torch.randint(
                self.cfg.delay_min_lag,
                self.cfg.delay_max_lag + 1,
                (len(selected_env_ids),),
                device=self.force_limit.device,
            )
        if group not in registry:
            raise RuntimeError(f"Delay group leader for {group!r} must be initialized first")
        self.set_lags(registry[group][selected_env_ids], selected_env_ids)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self._joint_velocity is not None
        self._joint_velocity[:] = cmd.vel
        return super().compute(cmd)

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        assert self.force_limit is not None
        assert self.velocity_limit is not None
        assert self.knee_point_velocity is not None
        assert self._joint_velocity is not None
        limit = knee_point_effort_limit(
            self._joint_velocity,
            self.force_limit,
            self.knee_point_velocity,
            self.velocity_limit,
        )
        return torch.clamp(effort, min=-limit, max=limit)
