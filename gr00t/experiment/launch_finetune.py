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

# Launch finetuning for N1.7 on "single node".
# This script tries to provide a similar user experience as current OSS.

import json
import os
from pathlib import Path

import tyro

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib
    import sys

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    # All rank workers should register the modality configs.
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    dataset_paths = [path for path in ft_config.dataset_path.split(os.pathsep) if path]
    tags = [EmbodimentTag.resolve(tag).value for tag in ft_config.embodiment_tag.split(",")]
    if len(tags) == 1:
        tags *= len(dataset_paths)
    if not dataset_paths or len(tags) != len(dataset_paths):
        raise ValueError("Provide one embodiment tag for all datasets or one tag per dataset path")

    paths_by_tag = {}
    for tag, path in zip(tags, dataset_paths, strict=True):
        paths_by_tag.setdefault(tag, []).append(path)
    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {"dataset_paths": paths, "mix_ratio": 1.0, "embodiment_tag": tag}
                    for tag, paths in paths_by_tag.items()
                ],
            }
        }
    )
    config.load_config_path = None

    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    state_offsets = {tuple(MODALITY_CONFIGS[tag]["state"].delta_indices) for tag in paths_by_tag}
    history_lengths = {len(offsets) for offsets in state_offsets}
    if len(history_lengths) != 1:
        raise ValueError("All datasets must use the same number of state history frames")
    config.model.state_history_length = history_lengths.pop()
    config.data.allow_padding = any(min(offsets) < 0 for offsets in state_offsets)

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.use_training_time_rtc = ft_config.use_training_time_rtc
    config.model.rtc_max_delay = ft_config.rtc_max_delay
    config.model.rtc_mask_loss = ft_config.rtc_mask_loss
    config.model.motion_aux_loss_enabled = ft_config.motion_aux_loss_enabled
    config.model.motion_aux_compile = ft_config.motion_aux_compile
    config.model.motion_aux_velocity_weight = ft_config.motion_aux_velocity_weight
    config.model.motion_aux_root_height_weight = ft_config.motion_aux_root_height_weight
    config.model.motion_aux_root_trajectory_weight = ft_config.motion_aux_root_trajectory_weight
    config.model.motion_aux_root_orientation_weight = ft_config.motion_aux_root_orientation_weight
    config.model.motion_aux_root_angular_velocity_weight = (
        ft_config.motion_aux_root_angular_velocity_weight
    )
    config.model.motion_aux_fk_weight = ft_config.motion_aux_fk_weight
    config.model.motion_aux_fps = ft_config.motion_aux_fps
    config.model.motion_aux_fk_frame_stride = ft_config.motion_aux_fk_frame_stride
    config.model.motion_aux_fk_scale = ft_config.motion_aux_fk_scale
    config.model.motion_aux_root_angular_velocity_scale = (
        ft_config.motion_aux_root_angular_velocity_scale
    )
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    config.model.use_percentiles = ft_config.use_percentiles
    if (ft_config.shortest_image_edge is None) != (ft_config.crop_fraction is None):
        raise ValueError("shortest_image_edge and crop_fraction must be set together")
    if ft_config.shortest_image_edge is not None:
        config.model.shortest_image_edge = ft_config.shortest_image_edge
        config.model.crop_fraction = ft_config.crop_fraction
        config.model.image_crop_size = None
        config.model.image_target_size = None
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    backbone_model_path = os.environ.get("GROOT_BACKBONE_MODEL_PATH")
    if backbone_model_path:
        backbone_path = Path(backbone_model_path).resolve()
        if not backbone_path.is_dir():
            raise FileNotFoundError(
                f"GROOT_BACKBONE_MODEL_PATH is not a directory: {backbone_path}"
            )
        if not (backbone_path / "config.json").is_file():
            raise FileNotFoundError(
                f"GROOT_BACKBONE_MODEL_PATH has no config.json: {backbone_path}"
            )
        config.model.model_name = str(backbone_path)
        config.training.transformers_local_files_only = True
        print(f"Using local VLM backbone snapshot: {backbone_path}")
    else:
        config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True
    config.model.awr_enabled = ft_config.offline_rl_manifest is not None
    config.model.recap_enabled = ft_config.recap_enabled
    config.model.recap_advantage_threshold = ft_config.recap_advantage_threshold
    config.model.recap_advantage_dropout = ft_config.recap_advantage_dropout
    config.model.recap_value_loss_coef = ft_config.recap_value_loss_coef

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    if ft_config.fixed_eval_steps > 0:
        if ft_config.global_batch_size % ft_config.num_gpus != 0:
            raise ValueError("fixed evaluation requires global_batch_size divisible by num_gpus")
        subset_size = ft_config.fixed_eval_subset_size or ft_config.global_batch_size
        if subset_size < 1:
            raise ValueError("fixed_eval_subset_size must be positive")
        config.training.eval_strategy = "steps"
        config.training.eval_steps = ft_config.fixed_eval_steps
        config.training.eval_batch_size = ft_config.global_batch_size // ft_config.num_gpus
        config.training.fixed_eval_subset_size = subset_size
        config.training.fixed_eval_seed = ft_config.fixed_eval_seed
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project
    config.training.awr_beta = ft_config.awr_beta
    config.training.awr_value_loss_coef = ft_config.awr_value_loss_coef
    config.training.awr_bc_loss_coef = ft_config.awr_bc_loss_coef
    config.training.awr_max_weight = ft_config.awr_max_weight
    config.training.awr_critic_warmup_steps = ft_config.awr_critic_warmup_steps
    config.training.awr_reward_scale = ft_config.awr_reward_scale

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch
    config.data.progress_anchor_manifest = ft_config.progress_anchor_manifest
    config.data.offline_rl_manifest = ft_config.offline_rl_manifest
    config.data.recap_enabled = ft_config.recap_enabled
    config.data.ds_weights_alpha = ft_config.ds_weights_alpha
    config.data.successful_episodes_only = ft_config.successful_episodes_only
    config.data.exclude_failed_episodes = ft_config.exclude_failed_episodes
    config.data.filter_static_joint_anchors = ft_config.filter_static_joint_anchors
    config.data.static_joint_delta_threshold = ft_config.static_joint_delta_threshold
    config.data.static_joint_min_duration_seconds = ft_config.static_joint_min_duration_seconds
    config.data.filter_invalid_action_anchors = ft_config.filter_invalid_action_anchors
    if ft_config.teleop_sampling_weight is not None:
        config.data.sampling_group_weights = {
            "teleop": ft_config.teleop_sampling_weight,
            "autonomous": ft_config.autonomous_sampling_weight,
            "intervention": ft_config.intervention_sampling_weight,
        }
    config.data.override_pretraining_statistics = ft_config.override_pretraining_statistics
    config.data.dataset_cycle_root = ft_config.dataset_cycle_root
    config.data.dataset_cycle_check_steps = ft_config.dataset_cycle_check_steps

    config.training.save_only_model = ft_config.save_only_model
    config.training.deploy_checkpoint_steps = ft_config.deploy_checkpoint_steps
    config.training.resume_from_checkpoint = ft_config.resume_from_checkpoint
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)
