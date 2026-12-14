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

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any, Dict
import warnings

import albumentations as A
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms
from transformers import AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import cached_file

from gr00t.configs.data.embodiment_configs import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.utils import parse_modality_configs, to_json_serializable
from gr00t.utils.hf_model_name import normalize_hf_model_name

from .image_augmentations import (
    apply_with_replay,
    build_image_transformations,
    build_image_transformations_albumentations,
)


try:
    from transformers import Qwen3VLProcessor
except ImportError:
    Qwen3VLProcessor = None

# Suppress protobuf deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.protobuf")

logger = logging.getLogger(__name__)

### Projector-index assignments, declared as ``{projector_index: {tags}}``.
#
# This grouped form is the source of truth: a tag only shares a projector with
# another tag if it is deliberately placed inside that index's set, so an
# accidental collision can't slip in unnoticed. Multiple tags share an index
# only when they describe the *same physical embodiment*. To add a brand-new
# embodiment, give it an unused index; to add a data-source/subtask variant of
# an existing one, add its tag to that group.
#
# ``EMBODIMENT_TAG_TO_PROJECTOR_INDEX`` below is derived from this and is the
# public, tag-keyed lookup used everywhere else.
_PROJECTOR_INDEX_GROUPS: dict[int, set[str]] = {
    0: {"simpler_env_google"},
    1: {"simpler_env_widowx"},
    2: {"libero_sim"},
    # Finetune placeholder projector; custom embodiment tags initialize from
    # `new_embodiment` and learn this slot during finetuning.
    10: {
        "new_embodiment",
        "booster_t2_motion_command",
        "booster_t2_motion_command_with_hands",
        "robocasa_panda_omron",
        "robocasa_gr1_tabletop",
    },
    11: {"unitree_g1_sonic"},
    12: {"booster_t2_motion_token_eg2"},
    24: {"oxe_droid_relative_eef_relative_joint"},
    # Same G1 embodiment either side of the pretrain/posttrain boundary
    # (`real_g1_*` is pretrain, `unitree_g1_full_body_*` is posttrain).
    25: {
        "real_g1_relative_eef_relative_joints",
        "unitree_g1_full_body_with_waist_height_nav_cmd",
    },
    # One R1 Pro Sharpa robot, four data-source variants.
    26: {
        "real_r1_pro_sharpa_relative_eef",
        "real_r1_pro_sharpa_relative_eef_human",
        "real_r1_pro_sharpa_relative_eef_maxinsights",
        "real_r1_pro_sharpa_relative_eef_mecka",
    },
    # xdof base + subtask refinement.
    27: {
        "xdof_relative_eef_relative_joint",
        "xdof_relative_eef_relative_joint_subtask",
    },
}


def _build_tag_to_projector_index(groups: dict[int, set[str]]) -> dict[str, int]:
    """Flatten ``{index: {tags}}`` into ``{tag: index}``.

    Guards against a tag accidentally appearing in two groups, which would
    otherwise be silently resolved by insertion order into a single mapping.
    """
    mapping: dict[str, int] = {}
    for index, tags in groups.items():
        for tag in tags:
            if tag in mapping:
                raise ValueError(
                    f"Embodiment tag {tag!r} is assigned to multiple projector "
                    f"indices ({mapping[tag]} and {index}) in "
                    "_PROJECTOR_INDEX_GROUPS; each tag must map to exactly one index."
                )
            mapping[tag] = index
    return mapping


EMBODIMENT_TAG_TO_PROJECTOR_INDEX: dict[str, int] = _build_tag_to_projector_index(
    _PROJECTOR_INDEX_GROUPS
)


def build_processor(model_name: str, transformers_loading_kwargs: dict) -> Qwen3VLProcessor:
    if Qwen3VLProcessor is None:
        raise ImportError(
            "Qwen3VLProcessor is not available. "
            "Please upgrade transformers: pip install transformers>=4.52.0"
        )
    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)


def validate_action_horizons(modality_configs, max_action_horizon: int) -> None:
    """Fail at processor construction if any configured embodiment's action horizon
    (the number of action ``delta_indices``) exceeds ``max_action_horizon``.

    ``max_action_horizon`` is set from the model's ``action_horizon``; without this
    check a horizon/model mismatch (e.g. a 50-step embodiment on a 40-step model)
    surfaces only deep in the first forward, after the model and dataset are built.
    """
    offenders: dict[str, int] = {}
    for tag, config in modality_configs.items():
        action = config.get("action") if isinstance(config, dict) else None
        delta_indices = getattr(action, "delta_indices", None)
        if delta_indices is None:
            continue
        horizon = len(delta_indices)
        if horizon > max_action_horizon:
            offenders[tag] = horizon
    if offenders:
        required = max(offenders.values())
        details = ", ".join(f"{tag}={horizon}" for tag, horizon in sorted(offenders.items()))
        raise ValueError(
            f"Embodiment action horizon exceeds max_action_horizon ({max_action_horizon}): "
            f"{details}. Increase model config action_horizon to >= {required} (or reduce the "
            "embodiment action delta_indices)."
        )


def _rotation_matrix_from_6d(rotation_6d: np.ndarray) -> np.ndarray:
    """Project controller-layout first-two-column rotations onto SO(3)."""

    rotation_6d = np.asarray(rotation_6d, dtype=np.float32)
    if rotation_6d.shape[-1] != 6 or not np.all(np.isfinite(rotation_6d)):
        raise ValueError(f"Expected finite [..., 6] rotation, got {rotation_6d.shape}")
    columns = rotation_6d.reshape(*rotation_6d.shape[:-1], 3, 2)
    first = columns[..., :, 0]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm <= 1.0e-6):
        raise ValueError("Rotation-6D first axis is degenerate")
    first = first / first_norm
    second = columns[..., :, 1].copy()
    second -= np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm <= 1.0e-6):
        raise ValueError("Rotation-6D axes are collinear")
    second = second / second_norm
    return np.stack((first, second, np.cross(first, second)), axis=-1).astype(np.float32)


def _rotate_6d_world_yaw(rotation_6d: np.ndarray, yaw_radians: float) -> np.ndarray:
    """Left-multiply one or more world-frame rotations by a common yaw."""

    matrix = _rotation_matrix_from_6d(rotation_6d)
    cosine = np.float32(np.cos(yaw_radians))
    sine = np.float32(np.sin(yaw_radians))
    yaw = np.asarray(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float32,
    )
    rotated = np.matmul(yaw, matrix)
    return rotated[..., :2].reshape(rotation_6d.shape).astype(np.float32)


def _prepare_root_frame_actions(
    state: dict[str, np.ndarray],
    action: dict[str, np.ndarray],
    action_config: ModalityConfig,
) -> None:
    """Convert stored world-frame root positions to current-root-frame trajectories."""

    if not action:
        return
    for position_key, orientation_key in (action_config.root_frame_position_keys or {}).items():
        if position_key not in action:
            raise KeyError(f"Root-frame action key {position_key!r} is missing")
        if orientation_key not in state:
            raise KeyError(f"Root-frame orientation state key {orientation_key!r} is missing")
        positions = np.asarray(action[position_key], dtype=np.float32)
        orientations = np.asarray(state[orientation_key], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[-1] != 3 or len(positions) == 0:
            raise ValueError(f"Expected {position_key} with shape [T, 3], got {positions.shape}")
        if orientations.ndim != 2 or orientations.shape[-1] != 6 or len(orientations) == 0:
            raise ValueError(
                f"Expected {orientation_key} with shape [T, 6], got {orientations.shape}"
            )
        current_rotation = _rotation_matrix_from_6d(orientations[-1])
        action[position_key] = ((positions - positions[0]) @ current_rotation).astype(np.float32)


def _augment_world_yaw(
    state: dict[str, np.ndarray],
    action: dict[str, np.ndarray],
    state_config: ModalityConfig,
    action_config: ModalityConfig,
    yaw_radians: float,
) -> None:
    """Apply one rigid world-yaw rotation to every configured orientation sequence."""

    for key in state_config.random_yaw_rotation_6d_keys or []:
        if key not in state:
            raise KeyError(f"Yaw-augmentation state key {key!r} is missing")
        state[key] = _rotate_6d_world_yaw(state[key], yaw_radians)
    for key in action_config.random_yaw_rotation_6d_keys or []:
        if key not in action:
            raise KeyError(f"Yaw-augmentation action key {key!r} is missing")
        action[key] = _rotate_6d_world_yaw(action[key], yaw_radians)


def _normalize_checkpoint_modality_metadata(processor_kwargs, statistics) -> None:
    modality_configs = processor_kwargs.get("modality_configs", {})
    extension_fields = (
        "auxiliary_keys",
        "random_yaw_rotation_6d_keys",
        "root_frame_position_keys",
    )
    for embodiment, modalities in modality_configs.items():
        action_config = modalities.get("action", {})
        action_start_indices = None
        for modality, config in modalities.items():
            if not isinstance(config, dict):
                continue
            for field in extension_fields:
                value = config.pop(field, None)
                if value is not None:
                    raise ValueError(
                        f"Checkpoint modality {embodiment}.{modality} uses unsupported "
                        f"extension {field}={value!r}"
                    )
            starts = config.pop("action_start_indices", None)
            if starts is not None and modality != "action":
                raise ValueError(
                    f"Checkpoint modality {embodiment}.{modality} has action_start_indices; "
                    "this field is only valid for action modalities"
                )
            if modality == "action":
                action_start_indices = starts
        if action_start_indices is None:
            continue
        keys = action_config.get("modality_keys", [])
        action_statistics = statistics.get(embodiment, {}).get("action", {})
        expected_starts = []
        next_start = 0
        for key in keys:
            values = action_statistics.get(key, {}).get("min", [])
            dimension = len(values)
            if dimension == 0:
                raise ValueError(
                    f"Cannot validate checkpoint action layout for {embodiment}.{key}: "
                    "missing action dimensions in statistics"
                )
            expected_starts.append(next_start)
            next_start += dimension
        if list(action_start_indices) != expected_starts:
            raise ValueError(
                f"Checkpoint action layout for {embodiment} is not contiguous: "
                f"starts={action_start_indices}, expected={expected_starts} "
                "from action statistics"
            )


class Gr00tN1d7DataCollator:
    def __init__(
        self,
        model_name: str,
        model_type: str = "qwen",
        transformers_loading_kwargs: dict = {},
    ):
        ### We need to use the same processor for padding input ids and concat
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # Set padding side to 'left' for Flash Attention compatibility
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type
        self.model_name = model_name
        self.inference_cache_enabled = False
        self._inference_cache = None
        self.inference_dtype = None

    def enable_inference_cache(self, enabled: bool = True, *, dtype=None) -> None:
        if dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError("Inference preprocessing dtype must be float32 or bfloat16")
        self.inference_cache_enabled = enabled
        self._inference_cache = None
        self.inference_dtype = dtype

    def _process_vlm(self, texts, images):
        self.last_image_preprocess_mode = "original"
        if not images:
            return self.processor(text=texts, return_tensors="pt", padding=True)
        supported = Qwen3VLProcessor is not None and type(self.processor) is Qwen3VLProcessor
        if not self.inference_cache_enabled or not supported:
            return self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        key = (
            tuple(texts),
            tuple((tuple(image.shape), str(image.dtype)) for image in images),
            self.processor.tokenizer.padding_side,
        )
        cached = self._inference_cache
        if cached is not None and cached[0] == key:
            from .inference_images import QwenImagePreprocessCache

            if not hasattr(self, "_inference_patch_cache"):
                self._inference_patch_cache = QwenImagePreprocessCache()
            image_inputs = self._inference_patch_cache.apply(
                self.processor.image_processor,
                images,
                dtype=self.inference_dtype or torch.float32,
            )
            if image_inputs is None:
                image_inputs = self.processor.image_processor(images=images, return_tensors="pt")
            else:
                self.last_image_preprocess_mode = (
                    "uint8_lut_bf16"
                    if image_inputs["pixel_values"].dtype == torch.bfloat16
                    else "uint8_lut"
                )
            if torch.equal(image_inputs["image_grid_thw"], cached[1]):
                return {**deepcopy(cached[2]), **image_inputs}
        result = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        self._inference_cache = (
            key,
            result["image_grid_thw"].clone(),
            {
                name: value.clone()
                for name, value in result.items()
                if name not in ("pixel_values", "image_grid_thw")
            },
        )
        return result

    def __call__(self, features: list[Dict[str, Any]]) -> BatchFeature:
        batch = {}
        keys = list(set().union(*(elem.keys() for elem in features)))

        for key in keys:
            values = [elem[key] for elem in features if key in elem]
            if key == "vlm_content":
                # Handle vlm_content specially - extract text and images
                text_list = []
                image_inputs = []
                for v in values:
                    curr_text_list = [v["text"]]

                    text_list += curr_text_list
                    curr_image_inputs = v["images"]
                    image_inputs += curr_image_inputs

                vlm_inputs = self._process_vlm(text_list, image_inputs)
                for k, v in vlm_inputs.items():
                    batch[k] = v
            elif key in (
                "pixel_values",
                "image_grid_thw",
                "attention_mask",
                "input_ids",
            ):
                raise Exception("Not implemented")
            else:
                # state, state_mask, action and action_mask - stack to form batch dimension
                if self.inference_cache_enabled and len(values) == 1:
                    value = values[0]
                    if isinstance(value, np.ndarray) and any(
                        stride < 0 for stride in value.strides
                    ):
                        value = value.copy()
                    value = torch.as_tensor(value)
                    batch[key] = (
                        value.to(dtype=self.inference_dtype, copy=True).unsqueeze(0)
                        if self.inference_dtype is not None and torch.is_floating_point(value)
                        else value.unsqueeze(0).clone()
                    )
                else:
                    batch[key] = torch.from_numpy(np.stack(values))
        return BatchFeature(data={"inputs": batch})

    def __str__(self):
        return f"Gr00tN1d7DataCollator(model_name={self.model_name}, model_type={self.model_type})"


class Gr00tN1d7Processor(BaseProcessor):
    data_collator_class = Gr00tN1d7DataCollator

    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: (dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None) = None,
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        image_crop_size: list[int] = None,
        image_target_size: list[int] = None,
        shortest_image_edge: int = 256,
        crop_fraction: float = 0.95,
        random_rotation_angle: int | None = None,
        color_jitter_params: dict[str, float] | None = None,
        formalize_language: bool = True,
        model_name: str = "nvidia/Cosmos-Reason2-2B",
        model_type: str = "qwen",
        max_state_dim: int = 29,
        max_action_dim: int = 29,
        max_action_horizon: int = 50,
        apply_sincos_state_encoding: bool = False,
        use_albumentations: bool = False,
        extra_augmentation_config: dict | None = None,
        use_relative_action: bool = False,
        embodiment_id_mapping: dict[str, int] | None = None,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
        # State augmentation
        exclude_state: bool = False,
        state_dropout_prob: float = 0.0,
        # Normalization
        use_mean_std: bool = False,
        letter_box_transform: bool = False,
    ):
        self.modality_configs = parse_modality_configs(modality_configs)

        # Initialize StateActionProcessor for state/action normalization
        self.state_action_processor = StateActionProcessor(
            modality_configs=modality_configs,
            statistics=statistics,
            use_percentiles=use_percentiles,
            clip_outliers=clip_outliers,
            apply_sincos_state_encoding=apply_sincos_state_encoding,
            use_relative_action=use_relative_action,
        )

        # Save state action processor settings
        self.use_percentiles = use_percentiles
        self.use_mean_std = use_mean_std
        self.clip_outliers = clip_outliers
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action
        self.extra_augmentation_config = extra_augmentation_config

        # State augmentation settings
        self.exclude_state = exclude_state
        self.state_dropout_prob = state_dropout_prob

        self.letter_box_transform = letter_box_transform

        # Save VLM settings
        self.formalize_language = formalize_language
        self.model_name = model_name
        self.model_type = model_type

        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.max_action_horizon = max_action_horizon
        validate_action_horizons(self.modality_configs, self.max_action_horizon)

        # Save image processing settings
        self.image_crop_size = image_crop_size
        self.image_target_size = image_target_size
        self.random_rotation_angle = random_rotation_angle
        self.color_jitter_params = color_jitter_params
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # Set padding side to 'left' for Flash Attention compatibility
        self.processor.tokenizer.padding_side = "left"
        self.embodiment_id_mapping = embodiment_id_mapping or EMBODIMENT_TAG_TO_PROJECTOR_INDEX
        # Merge any missing pre-trained embodiment tags into the custom mapping
        for k, v in EMBODIMENT_TAG_TO_PROJECTOR_INDEX.items():
            if k not in self.embodiment_id_mapping:
                self.embodiment_id_mapping[k] = v
        self.shortest_image_edge = shortest_image_edge
        self.crop_fraction = crop_fraction

        # Statistics cache (mirrors state_action_processor.statistics for serialization)
        self.statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}

        # Choose between torchvision and albumentations transforms
        self.use_albumentations = use_albumentations
        if use_albumentations:
            self.train_image_transform, self.eval_image_transform = (
                build_image_transformations_albumentations(
                    image_target_size,
                    image_crop_size,
                    random_rotation_angle,
                    color_jitter_params,
                    shortest_image_edge,
                    crop_fraction,
                    extra_augmentation_config=self.extra_augmentation_config,
                    letter_box_transform=self.letter_box_transform,
                )
            )
        else:
            self.train_image_transform, self.eval_image_transform = build_image_transformations(
                image_target_size,
                image_crop_size,
                random_rotation_angle,
                color_jitter_params,
                letter_box_transform=self.letter_box_transform,
            )
        self._collator = self.data_collator_class(
            model_name=model_name,
            model_type=model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )
        self.train()

    @property
    def collator(self):
        return self._collator

    def train(self):
        super().train()
        self.state_action_processor.train()

    def eval(self):
        super().eval()
        self.state_action_processor.eval()

    def set_statistics(
        self,
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]],
        override: bool = False,
    ) -> None:
        """Set dataset statistics for normalization."""
        for key in statistics:
            if key not in self.statistics or override:
                if override:
                    logger.info("Overriding statistics for embodiment %r", key)
                self.statistics[key] = deepcopy(statistics[key])
            else:
                # Surfaced as a warning (not print) because callers running with
                # override_pretraining_statistics=False on a mixture dataset will
                # otherwise silently keep the pre-existing pretraining stats and
                # discard newly-merged per-dataset stats — training proceeds with
                # the wrong mean/std and only an easy-to-miss stdout line records
                # the drop.
                logger.warning(
                    "Statistics for embodiment %r already present; new stats "
                    "DISCARDED (override=False). If the new data differs from "
                    "the existing distribution this will cause silent "
                    "normalization mismatch — pass override=True (or "
                    "override_pretraining_statistics=True at the dataset level) "
                    "to use the merged stats instead.",
                    key,
                )

        self.state_action_processor.set_statistics(statistics, override=override)

        # Compute action dimensions for convenience
        self.action_dim = {}
        for embodiment_tag in self.state_action_processor.statistics:
            self.action_dim[embodiment_tag] = self.state_action_processor.get_action_dim(
                embodiment_tag
            )

    def _action_group_layout(self, embodiment_tag: str) -> list[tuple[str, int, int]]:
        action_config = self.modality_configs[embodiment_tag]["action"]
        starts = action_config.action_start_indices
        layout = []
        next_start = 0
        occupied: set[int] = set()
        for index, key in enumerate(action_config.modality_keys):
            dim = int(
                self.state_action_processor.norm_params[embodiment_tag]["action"][key]["dim"].item()
            )
            start = starts[index] if starts is not None else next_start
            end = start + dim
            if end > self.max_action_dim:
                raise ValueError(
                    f"Action group {key!r} uses [{start}:{end}], beyond max_action_dim "
                    f"{self.max_action_dim}"
                )
            group_indices = set(range(start, end))
            if occupied & group_indices:
                raise ValueError(f"Sparse action layout overlaps at group {key!r}")
            occupied.update(group_indices)
            layout.append((key, start, end))
            next_start = end
        return layout

    def get_action_normalization_affine(self, embodiment_tag: str) -> tuple[np.ndarray, np.ndarray]:
        """Return sparse ``physical = normalized * scale + offset`` vectors."""

        scale = np.ones(self.max_action_dim, dtype=np.float32)
        offset = np.zeros(self.max_action_dim, dtype=np.float32)
        action_config = self.modality_configs[embodiment_tag]["action"]
        mean_std_keys = set(action_config.mean_std_embedding_keys or [])
        for key, start, end in self._action_group_layout(embodiment_tag):
            params = self.state_action_processor.norm_params[embodiment_tag]["action"][key]
            if key in mean_std_keys:
                group_scale = np.asarray(params["std"], dtype=np.float32)
                group_offset = np.asarray(params["mean"], dtype=np.float32)
            else:
                minimum = np.asarray(params["min"], dtype=np.float32)
                maximum = np.asarray(params["max"], dtype=np.float32)
                group_scale = 0.5 * (maximum - minimum)
                group_offset = 0.5 * (maximum + minimum)
            scale[start:end] = np.maximum(group_scale, 1.0e-8)
            offset[start:end] = group_offset
        return scale, offset

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ):
        """Undo action normalization and convert relative actions to absolute."""
        # Split concatenated action into joint groups
        out_dict = {}
        action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)
        for key, start, end in self._action_group_layout(embodiment_tag.value):
            out_dict[key] = action[..., :action_horizon, start:end]

        # Use StateActionProcessor to unnormalize and convert to absolute
        return self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=state
        )

    def unapply(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
        prev_action: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Undo action normalization and convert relative→absolute.

        Args:
            action: Normalized action array of shape (..., action_horizon, action_dim)
            embodiment_tag: Embodiment tag
            state: State observations with "state." prefixed keys (for relative actions)
            prev_action: Unused (kept for API compatibility)

        Returns:
            Dict mapping "action.<key>" to unnormalized (absolute) action arrays.
        """
        out_dict = {}
        action_horizon = len(self.modality_configs[embodiment_tag.value]["action"].delta_indices)
        for key, start, end in self._action_group_layout(embodiment_tag.value):
            out_dict[key] = action[..., :action_horizon, start:end]

        # Strip "state." prefix for StateActionProcessor
        stripped_state = None
        if state is not None:
            stripped_state = {k.replace("state.", ""): v for k, v in state.items()}

        result = self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=stripped_state
        )
        return {f"action.{key}": value for key, value in result.items()}

    def process_observation(self, observation: dict[str, Any], embodiment_tag: EmbodimentTag):
        """Process batched observation tensors for inference.

        Args:
            observation: Dict with keys like "video.<view>", "state.<key>", "<language_key>"
                Video values expected as numpy arrays of shape (B, T, H, W, C).
            embodiment_tag: Embodiment tag identifying the robot configuration.

        Returns:
            BatchFeature with tokenized VLM inputs, state, embodiment_id, and action_mask.
        """
        modality_config = self.modality_configs[embodiment_tag.value]
        transformed_observation = {}

        # Normalize states
        state_keys = modality_config["state"].modality_keys
        state_data = {key: observation[f"state.{key}"] for key in state_keys}
        exclude_state = self.exclude_state or getattr(
            modality_config["state"], "exclude_state", False
        )
        if exclude_state:
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            norm_state_dict = self.state_action_processor.apply_state(
                state=state_data, embodiment_tag=embodiment_tag.value
            )
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )

        assert normalized_states.shape[1] <= self.max_state_dim, (
            f"State dimension {normalized_states.shape[1]} exceeds max_state_dim {self.max_state_dim}"
        )
        padding_shape = (
            *normalized_states.shape[:-1],
            self.max_state_dim - normalized_states.shape[-1],
        )
        normalized_states = torch.cat([normalized_states, torch.zeros(padding_shape)], dim=-1)
        transformed_observation["state"] = normalized_states

        B = normalized_states.shape[0]
        transformed_images = None
        if "video" in modality_config:
            # Observation values are (B, T, H, W, C) numpy arrays.
            image_keys = modality_config["video"].modality_keys
            images_dict = {
                view: torch.from_numpy(observation[f"video.{view}"]) for view in image_keys
            }
            images = torch.stack(
                [images_dict[view] for view in image_keys], dim=2
            )  # (B, T, V, H, W, C)
            assert images.ndim == 6
            image_B, T, V, img_H, img_W, img_C = images.shape
            assert image_B == B, f"Image batch size {image_B} does not match state batch size {B}"

            if self.use_albumentations:
                images_flat = images.reshape(B * T * V, img_H, img_W, img_C)
                pil_images = [Image.fromarray(img.numpy()) for img in images_flat]
                transformed_pil, _ = apply_with_replay(self.eval_image_transform, pil_images)
                transformed_stacked = torch.stack(transformed_pil)  # (B*T*V, C, H_new, W_new)
                _, img_C_new, img_H_new, img_W_new = transformed_stacked.shape
                transformed_images = transformed_stacked.reshape(
                    B, T * V, img_C_new, img_H_new, img_W_new
                ).numpy()
            else:
                # Rearrange (B, T, V, H, W, C) → (B, T*V, C, H, W).
                images_perm = images.permute(0, 1, 2, 5, 3, 4).reshape(
                    B, T * V, img_C, img_H, img_W
                )
                transformed_images = self.eval_image_transform(images_perm).numpy()

        language_key = modality_config["language"].modality_keys[0]
        language = [
            re.sub(r"[^\w\s]", "", lang.lower()) if self.formalize_language else lang
            for lang in observation[language_key]
        ]

        texts, all_images = [], []
        for i in range(B):
            sample_images = transformed_images[i] if transformed_images is not None else None
            vlm_inputs = self._apply_vlm_processing(sample_images, language[i])
            vc = vlm_inputs["vlm_content"]
            texts.append(vc["text"])
            all_images.extend(vc["images"])
        processor_kwargs = {"text": texts, "return_tensors": "pt", "padding": True}
        if all_images:
            processor_kwargs["images"] = all_images
        tokenized = self.processor(**processor_kwargs)
        for k, v in tokenized.items():
            transformed_observation[k] = v

        embodiment_id = (
            torch.ones(B, dtype=torch.int32) * self.embodiment_id_mapping[embodiment_tag.value]
        )
        transformed_observation["embodiment_id"] = embodiment_id

        # Action mask: shape (B, max_action_horizon), 1 in the valid horizon window
        action_config = modality_config["action"]
        action_horizon = len(action_config.delta_indices)
        assert action_horizon <= self.max_action_horizon, (
            f"Action horizon {action_horizon} (from delta_indices) exceeds"
            f" max_action_horizon {self.max_action_horizon}. Increase model config"
            f" action_horizon to >= {action_horizon}."
        )
        action_mask = torch.zeros((B, self.max_action_horizon), dtype=torch.float32)
        if action_horizon > 0:
            action_mask[:, :action_horizon] = 1.0
        transformed_observation["action_mask"] = action_mask

        return BatchFeature(transformed_observation)

    def _apply_vlm_processing(
        self, images: np.ndarray | list[torch.Tensor] | None, language: str
    ) -> BatchFeature:
        """
        Args:
            batch:
                video: [T, C, H, W]
        Returns: vlm_content format for collation
        """
        frames = [torch.as_tensor(v) for v in images] if images is not None else []

        # Create conversation with images and text
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in frames],
                    {"type": "text", "text": language},
                ],
            }
        ]

        # Apply chat template but don't process yet - let collator handle it
        cache_key = (language, len(frames))
        cached = getattr(self, "_inference_chat_cache", None)
        cache_enabled = getattr(self, "inference_cache_enabled", False) and not self.training
        if cache_enabled and cached is not None and cached[0] == cache_key:
            text = cached[1]
        else:
            text = self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=False
            )
            if cache_enabled:
                self._inference_chat_cache = (cache_key, text)

        # Return vlm_content format for collation
        return {
            "vlm_content": {
                "text": text,
                "images": frames,
                "conversation": conversation,
            }
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
    ):
        assert len(messages) == 1
        content = messages[0]["content"]
        embodiment_tag = content.embodiment
        action_data = {key: np.asarray(value).copy() for key, value in content.actions.items()}
        state_data = {key: np.asarray(value).copy() for key, value in content.states.items()}
        modality_config = self.modality_configs[embodiment_tag.value]
        state_config = modality_config["state"]
        action_config = modality_config["action"]

        _prepare_root_frame_actions(state_data, action_data, action_config)
        yaw_keys = (state_config.random_yaw_rotation_6d_keys or []) + (
            action_config.random_yaw_rotation_6d_keys or []
        )
        if self.training and yaw_keys:
            _augment_world_yaw(
                state_data,
                action_data,
                state_config,
                action_config,
                random.uniform(-np.pi, np.pi),
            )

        # Use StateActionProcessor to handle relative conversion and normalization
        norm_state_dict, normalized_actions = self.state_action_processor.apply(
            state=state_data,
            action=action_data,
            embodiment_tag=embodiment_tag.value,
        )

        if normalized_actions:
            action_horizon = len(next(iter(normalized_actions.values())))
            packed_actions = torch.zeros(action_horizon, self.max_action_dim)
            packed_physical_targets = torch.zeros_like(packed_actions)
            action_mask = torch.zeros_like(packed_actions)
            for key, start, end in self._action_group_layout(embodiment_tag.value):
                normalized = torch.from_numpy(normalized_actions[key])
                physical = torch.from_numpy(action_data[key])
                validity = content.metadata.get(f"action_validity.{key}")
                if validity is not None:
                    valid = torch.from_numpy(validity)
                    normalized = torch.where(valid, normalized, 0)
                    physical = torch.where(valid, physical, 0)
                    action_mask[:, start:end] = valid
                else:
                    action_mask[:, start:end] = 1
                packed_actions[:, start:end] = normalized
                packed_physical_targets[:, start:end] = physical
            normalized_actions = packed_actions
            # Pad action to max_action_horizon
            assert action_horizon <= self.max_action_horizon, (
                f"Action sequence length {action_horizon} exceeds max_action_horizon"
                f" {self.max_action_horizon}. Increase model config action_horizon to"
                f" >= {action_horizon}."
            )
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        self.max_action_horizon - normalized_actions.shape[0],
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )  # (max_action_horizon, max_action_dim)
            action_mask = torch.cat(
                [
                    action_mask,
                    torch.zeros(
                        self.max_action_horizon - action_horizon,
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )
            packed_physical_targets = torch.cat(
                [
                    packed_physical_targets,
                    torch.zeros(
                        self.max_action_horizon - action_horizon,
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )
        else:
            assert not self.training, "Action is required in training mode"
            normalized_actions = None
            action_mask = None
            packed_physical_targets = None

        # Concatenate states with optional dropout/noise augmentation
        state_keys = self.modality_configs[embodiment_tag.value]["state"].modality_keys
        exclude_state = self.exclude_state or getattr(
            self.modality_configs[embodiment_tag.value]["state"], "exclude_state", False
        )
        if exclude_state or (
            self.state_dropout_prob > 0
            and random.random() < self.state_dropout_prob
            and self.training
        ):
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            for key in state_keys:
                validity = content.metadata.get(f"state_validity.{key}")
                if validity is not None:
                    norm_state_dict[key] = np.where(validity, norm_state_dict[key], 0)
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )
        normalized_states = torch.cat(
            [
                normalized_states,
                torch.zeros(
                    normalized_states.shape[0],
                    self.max_state_dim - normalized_states.shape[1],
                ),
            ],
            dim=-1,
        )

        # Crop and resize images.
        if self.training:
            image_transform = self.train_image_transform
        else:
            image_transform = self.eval_image_transform
        video_config = self.modality_configs[embodiment_tag.value].get("video")
        image_keys = video_config.modality_keys if video_config is not None else []

        if self.formalize_language:
            language = content.text.lower()
            language = re.sub(r"[^\w\s]", "", language)
        else:
            language = content.text

        vlm_inputs = self._get_vlm_inputs(
            image_keys=image_keys,
            images=content.images,
            masks=content.masks,
            image_transform=image_transform,
            language=language,
        )

        transformed_inputs = {
            "state": normalized_states.to(torch.get_default_dtype()),
        }
        if normalized_actions is not None:
            transformed_inputs["action"] = normalized_actions.to(torch.get_default_dtype())
        # Add VLM inputs
        transformed_inputs.update(vlm_inputs)
        if action_mask is not None:
            transformed_inputs["action_mask"] = action_mask
        auxiliary_action_keys = action_config.auxiliary_keys or []
        target_velocity = None
        # Inference messages intentionally have no action labels.  Auxiliary
        # targets are only needed when the action batch was packed above.
        if packed_physical_targets is not None:
            if "motion_joint_vel" in action_config.modality_keys:
                target_velocity = action_data["motion_joint_vel"]
            elif auxiliary_action_keys:
                if auxiliary_action_keys != ["motion_joint_vel"]:
                    raise ValueError(
                        "T2 motion auxiliary loss currently expects only motion_joint_vel, got "
                        f"{auxiliary_action_keys}"
                    )
                target_velocity = content.metadata.get("auxiliary_action.motion_joint_vel")
                if target_velocity is None:
                    raise KeyError("Missing auxiliary_action.motion_joint_vel training target")
        if packed_physical_targets is not None and target_velocity is not None:
            transformed_inputs["motion_aux_action_target"] = packed_physical_targets.numpy()
            transformed_inputs["motion_aux_joint_velocity"] = np.asarray(
                target_velocity, dtype=np.float32
            )
        transformed_inputs["embodiment_id"] = self.embodiment_id_mapping[embodiment_tag.value]
        if "feedback_id" in content.metadata:
            transformed_inputs["feedback_id"] = np.asarray(
                content.metadata["feedback_id"], dtype=np.int64
            )
        for key in (
            "recap_return",
            "awr_progress_reward_raw",
            "awr_takeover_reward_raw",
            "awr_terminal_reward_raw",
            "awr_reward_raw",
            "awr_reward_valid_fraction",
            "awr_return_raw",
            "awr_actor_mask",
        ):
            if key in content.metadata:
                transformed_inputs[key] = np.asarray(content.metadata[key], dtype=np.float32)
        if "awr_done" in content.metadata:
            transformed_inputs["awr_done"] = np.asarray(
                content.metadata["awr_done"], dtype=np.int64
            )
        return transformed_inputs

    def _get_vlm_inputs(
        self,
        image_keys: list[str],
        images: dict[str, list[Image.Image]],
        masks: dict[str, list[np.ndarray]] | None,
        image_transform: transforms.Compose | A.Compose,
        language: str,
    ):
        if not image_keys:
            if masks:
                raise ValueError("Image masks were provided for a text-only embodiment")
            return self._apply_vlm_processing(None, language)

        temporal_stacked_images = {}
        if (
            self.use_albumentations
            and not self.training
            and getattr(self, "inference_cache_enabled", False)
        ):
            from .inference_images import EvalImageReplayCache

            if not hasattr(self, "_inference_image_cache"):
                self._inference_image_cache = EvalImageReplayCache()
            temporal_stacked_images = (
                self._inference_image_cache.apply(image_transform, image_keys, images, masks) or {}
            )

        if self.use_albumentations and not temporal_stacked_images:
            # Use albumentations transforms
            replay = None
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                if masks is not None:
                    assert view in masks, f"{view} not in masks"
                view_masks = masks.get(view) if masks else None
                view_images = images[view]

                # Apply transforms with replay for consistency
                transformed_images, replay = apply_with_replay(
                    image_transform, view_images, view_masks, replay
                )
                temporal_stacked_images[view] = torch.stack(transformed_images)  # (T, C, H, W)
        elif not self.use_albumentations:
            if masks is not None:
                raise ValueError(
                    "Mask transforms require albumentations. Set use_albumentations_transforms=True."
                )
            # Use torchvision transforms
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                temporal_stacked_images[view] = torch.stack(
                    [image_transform(img) for img in images[view]]
                )  # (T, C, H, W)

        for k, v in temporal_stacked_images.items():
            assert isinstance(k, str), f"{k} is not a string"
            assert isinstance(v, torch.Tensor), f"{v} is not a torch tensor"
            assert v.ndim == 4, f"{v} is not a 4D tensor"
            assert v.dtype == torch.uint8, f"{v} is not a uint8 tensor"
            assert v.shape[1] == 3, f"{v} is not a 3 channel tensor"

        frames = [
            temporal_stacked_images[view][time_index]
            for time_index in range(temporal_stacked_images[image_keys[0]].shape[0])
            for view in image_keys
        ]
        return self._apply_vlm_processing(frames, language)

    def save_pretrained(self, save_directory: str | Path) -> list[Path]:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        main_config_file = save_directory / "processor_config.json"
        statistics_file = save_directory / "statistics.json"
        embodiment_id_file = save_directory / "embodiment_id.json"

        config = {
            "processor_class": self.__class__.__name__,
            "processor_kwargs": {
                "modality_configs": to_json_serializable(self.modality_configs),
                # Image processing settings
                "image_crop_size": self.image_crop_size,
                "image_target_size": self.image_target_size,
                "use_albumentations": self.use_albumentations,
                "random_rotation_angle": self.random_rotation_angle,
                "color_jitter_params": self.color_jitter_params,
                "shortest_image_edge": self.shortest_image_edge,
                "crop_fraction": self.crop_fraction,
                "letter_box_transform": self.letter_box_transform,
                # VLM settings
                "model_name": self.model_name,
                "model_type": self.model_type,
                "formalize_language": self.formalize_language,
                # State action dimensions
                "max_state_dim": self.max_state_dim,
                "max_action_dim": self.max_action_dim,
                "max_action_horizon": self.max_action_horizon,
                # StateActionProcessor settings
                "use_percentiles": self.use_percentiles,
                "use_mean_std": self.use_mean_std,
                "clip_outliers": self.clip_outliers,
                "apply_sincos_state_encoding": self.apply_sincos_state_encoding,
                "use_relative_action": self.use_relative_action,
                # State augmentation
                "exclude_state": self.exclude_state,
                "state_dropout_prob": self.state_dropout_prob,
            },
        }
        with open(main_config_file, "w") as f:
            json.dump(config, f, indent=2)
        # Save statistics
        with open(statistics_file, "w") as f:
            json.dump(
                to_json_serializable(self.state_action_processor.statistics),
                f,
                indent=2,
            )
        # Save embodiment id mapping
        with open(embodiment_id_file, "w") as f:
            json.dump(self.embodiment_id_mapping, f, indent=2)
        return [main_config_file, statistics_file, embodiment_id_file]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs):
        transformers_loading_kwargs = kwargs.pop(
            "transformers_loading_kwargs", {"trust_remote_code": True}
        )
        hub_keys = (
            "_commit_hash",
            "cache_dir",
            "force_download",
            "local_files_only",
            "proxies",
            "revision",
            "subfolder",
            "token",
        )
        hub_kwargs = {key: kwargs.pop(key) for key in hub_keys if key in kwargs}
        use_auth_token = kwargs.pop("use_auth_token", None)
        if "token" not in hub_kwargs and use_auth_token is not None:
            hub_kwargs["token"] = use_auth_token
        pretrained_model_name_or_path = Path(pretrained_model_name_or_path)
        config_file = pretrained_model_name_or_path / "processor_config.json"
        statistics_file = pretrained_model_name_or_path / "statistics.json"
        embodiment_id_file = pretrained_model_name_or_path / "embodiment_id.json"
        is_local = os.path.isdir(pretrained_model_name_or_path)
        if not is_local:
            config_file = Path(
                cached_file(pretrained_model_name_or_path, "processor_config.json", **hub_kwargs)
            )
            statistics_file = Path(
                cached_file(pretrained_model_name_or_path, "statistics.json", **hub_kwargs)
            )
            embodiment_id_file = Path(
                cached_file(pretrained_model_name_or_path, "embodiment_id.json", **hub_kwargs)
            )

        with open(config_file, "r") as f:
            config = json.load(f)
        with open(statistics_file, "r") as f:
            statistics = json.load(f)
        if embodiment_id_file.exists():
            with open(embodiment_id_file, "r") as f:
                embodiment_id_mapping = json.load(f)
        else:
            embodiment_id_mapping = None
        processor_kwargs = config["processor_kwargs"]
        processor_kwargs["statistics"] = statistics
        processor_kwargs["embodiment_id_mapping"] = embodiment_id_mapping
        _normalize_checkpoint_modality_metadata(processor_kwargs, statistics)

        # Backfill fields that older checkpoints may not have serialized.
        # Without these, __init__ defaults silently apply — correct today but
        # fragile if defaults ever change.
        processor_kwargs.setdefault("model_name", "nvidia/Cosmos-Reason2-2B")
        processor_kwargs.setdefault("model_type", "qwen")
        processor_kwargs.setdefault("clip_outliers", True)
        processor_kwargs["model_name"] = normalize_hf_model_name(processor_kwargs["model_name"])

        # Directly override other processor kwargs
        if kwargs:
            # Override modality configs while keeping pretrained embodiment configs
            modality_configs = kwargs.pop("modality_configs", {})
            for embodiment_tag, modality_config in modality_configs.items():
                processor_kwargs["modality_configs"][embodiment_tag] = modality_config
            override_keys = [
                "random_rotation_angle",
                "color_jitter_params",
                "use_relative_action",
                "exclude_state",
                "state_dropout_prob",
                "use_mean_std",
                "model_name",
                "model_type",
                "max_action_horizon",
                "max_state_dim",
                "max_action_dim",
            ]
            for key in override_keys:
                if key in kwargs:
                    override = kwargs.pop(key)
                    if override is not None:
                        processor_kwargs[key] = override
        return cls(**processor_kwargs, transformers_loading_kwargs=transformers_loading_kwargs)


AutoProcessor.register("Gr00tN1d7", Gr00tN1d7Processor)
