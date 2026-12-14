# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""One-frame T2 motion-token training with Revo2 hands or EG2 end effectors."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


_ABSOLUTE_ACTION = ActionConfig(
    rep=ActionRepresentation.ABSOLUTE,
    type=ActionType.NON_EEF,
    format=ActionFormat.DEFAULT,
)


def _motion_token_config(end_effector_keys: tuple[str, str]) -> dict[str, ModalityConfig]:
    state_fields = ("position", "velocity", "effort")
    end_effector_states = [f"{key}_{field}" for key in end_effector_keys for field in state_fields]
    return {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["ego_view", "wrist_left", "wrist_right"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "joint_pos",
                "joint_vel",
                "root_orientation_6d",
                "base_ang_vel",
                *end_effector_states,
            ],
            validity_keys={
                f"{key}_{field}": f"telemetry.{key}_state_{field}_valid"
                for key in end_effector_keys
                for field in state_fields
            },
        ),
        "action": ModalityConfig(
            delta_indices=list(range(40)),
            modality_keys=["motion_token", *end_effector_keys],
            action_configs=[_ABSOLUTE_ACTION] * 3,
            validity_keys={key: f"telemetry.{key}_valid" for key in end_effector_keys},
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.task_description"],
        ),
    }


t2_motion_token_config = _motion_token_config(("hand_left", "hand_right"))


register_modality_config(
    t2_motion_token_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)

register_modality_config(
    _motion_token_config(("gripper_left", "gripper_right")),
    embodiment_tag=EmbodimentTag.BOOSTER_T2_MOTION_TOKEN_EG2,
)
