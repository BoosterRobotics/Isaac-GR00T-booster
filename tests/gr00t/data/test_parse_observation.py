# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gr00t.data.types import ModalityConfig
from gr00t.data.utils import parse_observation_gr00t
import numpy as np


def test_parse_observation_supports_text_only_config():
    configs = {
        "state": ModalityConfig(delta_indices=[0], modality_keys=["proprio"]),
        "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
    }
    observation = {
        "state.proprio": np.zeros((1, 4), dtype=np.float32),
        "task": "walk forward",
    }

    parsed = parse_observation_gr00t(observation, configs)

    assert set(parsed) == {"state", "language"}
    assert parsed["state"]["proprio"].shape == (1, 1, 4)
    assert parsed["language"]["task"] == [["walk forward"]]
