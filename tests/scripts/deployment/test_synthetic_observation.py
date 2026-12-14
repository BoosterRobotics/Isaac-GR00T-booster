# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from _synthetic_observation import prepare_synthetic_observation  # noqa: E402
from gr00t.data.types import ModalityConfig  # noqa: E402


class _Policy:
    embodiment_tag = SimpleNamespace(value="unitree_g1_sonic")
    processor = SimpleNamespace(
        statistics={
            "unitree_g1_sonic": {
                "state": {
                    "joint": {"mean": [1.0, 2.0]},
                    "gravity": {"mean": [0.0, 0.0, -1.0]},
                }
            }
        }
    )

    def get_modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
            "state": ModalityConfig(delta_indices=[0], modality_keys=["joint", "gravity"]),
            "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.task"]),
        }

    def check_observation(self, observation):
        self.checked = observation


def test_prepare_synthetic_observation_uses_checkpoint_dimensions():
    policy = _Policy()
    observation = prepare_synthetic_observation(policy, image_height=12, image_width=16)

    assert observation["video"]["ego_view"].shape == (1, 1, 12, 16, 3)
    assert observation["video"]["ego_view"].dtype == np.uint8
    assert observation["state"]["joint"].shape == (1, 1, 2)
    assert observation["state"]["gravity"].shape == (1, 1, 3)
    assert observation["state"]["joint"].dtype == np.float32
    assert policy.checked is observation


def test_prepare_synthetic_observation_accepts_nested_processor_statistics():
    policy = _Policy()
    policy.processor = SimpleNamespace(
        statistics={},
        state_action_processor=SimpleNamespace(statistics=_Policy.processor.statistics),
    )

    observation = prepare_synthetic_observation(policy)

    assert observation["state"]["joint"].shape == (1, 1, 2)


def test_prepare_synthetic_observation_supports_g1_joint_interface():
    dimensions = {
        "left_leg": 6,
        "right_leg": 6,
        "waist": 3,
        "left_arm": 7,
        "right_arm": 7,
        "left_hand": 7,
        "right_hand": 7,
    }
    policy = _Policy()
    policy.embodiment_tag = SimpleNamespace(value="new_embodiment")
    policy.processor = SimpleNamespace(
        statistics={
            "new_embodiment": {
                "state": {
                    key: {"mean": np.zeros(dimension, dtype=np.float32)}
                    for key, dimension in dimensions.items()
                }
            }
        }
    )
    policy.get_modality_config = lambda: {
        "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
        "state": ModalityConfig(delta_indices=[0], modality_keys=list(dimensions)),
        "language": ModalityConfig(
            delta_indices=[0], modality_keys=["annotation.human.task_description"]
        ),
    }

    observation = prepare_synthetic_observation(policy)

    assert sum(value.shape[-1] for value in observation["state"].values()) == 43
    assert {key: value.shape[-1] for key, value in observation["state"].items()} == dimensions
