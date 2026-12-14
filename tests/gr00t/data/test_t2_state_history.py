# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
import numpy as np
import pandas as pd


def test_t2_history_offsets_repeat_first_episode_frame():
    episode = pd.DataFrame(
        {
            "state.x": [np.asarray([index], dtype=np.float32) for index in range(61)],
            "action.x": [np.asarray([index], dtype=np.float32) for index in range(61)],
            "language.task": ["walk"] * 61,
        }
    )
    configs = {
        "state": ModalityConfig(delta_indices=[-50, -40, -30, -20, -10, 0], modality_keys=["x"]),
        "action": ModalityConfig(delta_indices=[0], modality_keys=["x"]),
        "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
    }

    step = extract_step_data(
        episode,
        step_index=25,
        modality_configs=configs,
        embodiment_tag=EmbodimentTag.BOOSTER_T2_MOTION_COMMAND,
        allow_padding=True,
    )

    np.testing.assert_array_equal(step.states["x"][:, 0], (0, 0, 0, 5, 15, 25))
