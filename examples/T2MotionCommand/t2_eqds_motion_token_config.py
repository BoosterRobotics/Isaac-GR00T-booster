# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""T2 EQDS modality: six-frame T2 state history to motion tokens and hands."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


t2_eqds_motion_token_config = {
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
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=["motion_token", "hand_left", "hand_right"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}


# NEW_EMBODIMENT is the supported custom-projector slot. It maps to the same
# projector slot as the existing T2 checkpoint while keeping this modality
# separate from the legacy 40x68 T2 motion-command configuration.
register_modality_config(
    t2_eqds_motion_token_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
