# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct 43-DoF Unitree G1 joint-control modality configuration."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


def joint_action(key: str, rep: ActionRepresentation) -> ActionConfig:
    return ActionConfig(
        rep=rep,
        type=ActionType.NON_EEF,
        format=ActionFormat.DEFAULT,
        state_key=key,
    )


g1_joint_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    # Keep this order aligned with UNITREE_G1_SONIC's first 43 state dimensions.
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_leg",
            "right_leg",
            "waist",
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(40)),
        modality_keys=[
            "left_leg",
            "right_leg",
            "waist",
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
        ],
        action_configs=[
            joint_action("left_leg", ActionRepresentation.RELATIVE),
            joint_action("right_leg", ActionRepresentation.RELATIVE),
            joint_action("waist", ActionRepresentation.ABSOLUTE),
            joint_action("left_arm", ActionRepresentation.RELATIVE),
            joint_action("right_arm", ActionRepresentation.RELATIVE),
            joint_action("left_hand", ActionRepresentation.ABSOLUTE),
            joint_action("right_hand", ActionRepresentation.ABSOLUTE),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(g1_joint_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
