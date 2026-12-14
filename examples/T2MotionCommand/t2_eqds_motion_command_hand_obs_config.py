# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""T2 EQDS modality with hand observations and motion-command/hand targets."""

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


t2_eqds_motion_command_hand_obs_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    "state": ModalityConfig(
        delta_indices=[-50, -40, -30, -20, -10, 0],
        modality_keys=[
            "joint_pos",
            "joint_vel",
            "root_orientation_6d",
            "base_ang_vel",
            "hand_left_position",
            "hand_left_velocity",
            "hand_left_effort",
            "hand_right_position",
            "hand_right_velocity",
            "hand_right_effort",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=[
            "motion_joint_pos",
            "motion_joint_vel",
            "motion_root_orientation_6d",
            "hand_left",
            "hand_right",
        ],
        action_start_indices=[0, 31, 62, 68, 74],
        action_configs=[_ABSOLUTE_ACTION] * 5,
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}


register_modality_config(
    t2_eqds_motion_command_hand_obs_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
