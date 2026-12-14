# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Default T2 EQDS modality: wrist cameras, hand observations, and current state.

New T2 modality configurations should use this motion-token configuration as
their baseline. T2 training entrypoints pair it with training-time RTC; model
training options are configured separately from the observation/action layout.
"""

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


t2_eqds_motion_token_hand_obs_current_state_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "ego_view",
            "wrist_left",  # optional
            "wrist_right",  # optional
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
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
        modality_keys=["motion_token", "hand_left", "hand_right"],
        action_start_indices=[0, 64, 70],
        action_configs=[_ABSOLUTE_ACTION] * 3,
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}


register_modality_config(
    t2_eqds_motion_token_hand_obs_current_state_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
