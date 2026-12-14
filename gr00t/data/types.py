# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from gr00t.data.embodiment_tags import EmbodimentTag


class MessageType(Enum):
    START_OF_EPISODE = "start_of_episode"
    END_OF_EPISODE = "end_of_episode"
    EPISODE_STEP = "episode_step"
    IMAGE = "image"
    TEXT = "text"


class ActionRepresentation(Enum):
    RELATIVE = "relative"
    DELTA = "delta"
    ABSOLUTE = "absolute"


class ActionType(Enum):
    EEF = "eef"
    NON_EEF = "non_eef"


class ActionFormat(Enum):
    DEFAULT = "default"
    XYZ_ROT6D = "xyz+rot6d"
    XYZ_ROTVEC = "xyz+rotvec"


@dataclass
class VLAStepData:
    """
    Represents a single step of VLA (Vision-Language-Action) data.

    This is the core data structure returned by datasets, containing raw observation
    and action data that will be processed by the SequenceVLAProcessor.
    """

    # Core data
    images: dict[str, list[np.ndarray]]  # view_name -> list[np.ndarray] (for temporal stacking)
    states: dict[
        str, np.ndarray
    ]  # state_name -> np.ndarray (dim,) for single step or (horizon, dim) for trajectory
    actions: dict[str, np.ndarray]  # action_name -> np.ndarray (horizon, dim) for action chunk
    masks: dict[str, list[np.ndarray]] | None = None  # view_name -> list[np.ndarray] (H, W)
    text: str | None = None  # Optional task description or instruction
    embodiment: EmbodimentTag = (
        EmbodimentTag.NEW_EMBODIMENT
    )  # Optional embodiment tag for cross-embodiment training
    is_demonstration: bool = False  # Whether the step is a demonstration. If True, no loss should be computed for this step.

    # Flexible metadata that can be extended by users
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionConfig:
    rep: ActionRepresentation
    type: ActionType
    format: ActionFormat
    state_key: str | None = None


@dataclass
class ModalityConfig:
    """Configuration for a modality defining how data should be sampled and loaded.

    This class specifies which indices to sample relative to a base index and which
    keys to load for a particular modality (e.g., video, state, action).
    """

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""
    sin_cos_embedding_keys: list[str] | None = None
    """Optional list of keys to apply sin/cos encoding. If None or empty, use min/max normalization for all keys."""
    mean_std_embedding_keys: list[str] | None = None
    """Optional list of keys to apply mean/std normalization. If None or empty, use min/max normalization for all keys."""
    action_configs: list[ActionConfig] | None = None
    auxiliary_keys: list[str] | None = None
    """Keys loaded with this modality but kept out of the model input/output vector."""
    action_start_indices: list[int] | None = None
    """Optional sparse output start index for each action key, in modality-key order."""
    validity_keys: dict[str, str] | None = None
    """Optional mapping from modality keys to per-frame boolean validity columns, when present."""
    random_yaw_rotation_6d_keys: list[str] | None = None
    """Rotation-6D keys that share one random world-yaw augmentation per training sample."""
    root_frame_position_keys: dict[str, str] | None = None
    """Action position key to state rotation-6D key mappings for root-frame targets."""

    def __post_init__(self):
        """Validate fields and set default values."""
        if self.delta_indices is None or not isinstance(self.delta_indices, list):
            raise ValueError(f"delta_indices must be a non-None list, got {self.delta_indices!r}")
        if (
            self.modality_keys is None
            or not isinstance(self.modality_keys, list)
            or len(self.modality_keys) == 0
        ):
            raise ValueError(f"modality_keys must be a non-empty list, got {self.modality_keys!r}")
        if self.action_configs is not None:
            assert len(self.action_configs) == len(self.modality_keys), (
                f"Number of action configs ({len(self.action_configs)}) must match number of modality keys ({len(self.modality_keys)})"
            )
            parsed_action_configs = []
            for action_config in self.action_configs:
                if isinstance(action_config, dict):
                    action_config = ActionConfig(
                        rep=ActionRepresentation[action_config["rep"]],
                        type=ActionType[action_config["type"]],
                        format=ActionFormat[action_config["format"]],
                        state_key=action_config.get("state_key", None),
                    )
                parsed_action_configs.append(action_config)
            self.action_configs = parsed_action_configs
        if self.auxiliary_keys is not None:
            if not isinstance(self.auxiliary_keys, list):
                raise ValueError(
                    f"auxiliary_keys must be a list or None, got {self.auxiliary_keys!r}"
                )
            overlap = set(self.modality_keys) & set(self.auxiliary_keys)
            if overlap:
                raise ValueError(
                    f"auxiliary_keys must not duplicate modality_keys, got {sorted(overlap)}"
                )
        if self.action_start_indices is not None:
            if len(self.action_start_indices) != len(self.modality_keys):
                raise ValueError(
                    "action_start_indices must match modality_keys length: "
                    f"{len(self.action_start_indices)} != {len(self.modality_keys)}"
                )
            if any(index < 0 for index in self.action_start_indices):
                raise ValueError("action_start_indices must be non-negative")
        if self.validity_keys is not None:
            unknown = self.validity_keys.keys() - set(self.modality_keys)
            if unknown:
                raise ValueError(f"Unknown modality groups in validity_keys: {sorted(unknown)}")
