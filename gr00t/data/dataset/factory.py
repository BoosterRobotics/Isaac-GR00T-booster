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

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from gr00t.configs.base_config import Config
from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.stats import generate_rel_stats, generate_stats
from gr00t.utils.dist_utils import run_or_wait_on_rank0


INTERVENTION_CONTROL_SOURCE = "intervention.control_source"


def _has_intervention_metadata(dataset_path: str | Path) -> bool:
    info_path = Path(dataset_path) / "meta" / "info.json"
    with open(info_path) as f:
        info = json.load(f)
    return INTERVENTION_CONTROL_SOURCE in info.get("features", {})


class DatasetFactory:
    """
    Factory class for building training datasets. Model-agnostic.
    """

    def __init__(self, config: Config):
        self.config = config

    def build(self, processor: BaseProcessor) -> tuple[ShardedMixtureDataset, object | None]:
        """Build the dataset. Returns a tuple of (train_dataset, eval_dataset)."""
        if self.config.training.eval_strategy != "no" and not (
            self.config.training.eval_strategy == "steps"
            and self.config.training.fixed_eval_subset_size > 0
        ):
            raise ValueError("Sharded datasets only support step-based fixed-subset evaluation")

        all_datasets = []
        all_weights = []
        datasets_by_group: dict[str, list[ShardedSingleStepDataset]] = {
            "teleop": [],
            "autonomous": [],
            "intervention": [],
        }
        sampling_group_weights = self.config.data.sampling_group_weights
        if sampling_group_weights is not None and self.config.data.ds_weights_alpha is not None:
            raise ValueError("sampling_group_weights cannot be combined with ds_weights_alpha")
        prepared_paths = set()
        for dataset_spec in tqdm(
            self.config.data.datasets,
            total=len(self.config.data.datasets),
            desc="Initializing datasets",
        ):
            datasets = []
            for dataset_path in dataset_spec.dataset_paths:
                embodiment_tag = dataset_spec.embodiment_tag
                assert embodiment_tag is not None, "Embodiment tag is required"
                assert self.config.data.mode == "single_turn", "Only single turn mode is supported"
                # rank-0 writes stats; helper barriers before peers read them.
                if dataset_path not in prepared_paths:
                    with run_or_wait_on_rank0(label=f"generate_stats({dataset_path})") as is_rank0:
                        if is_rank0:
                            generate_stats(dataset_path)
                            generate_rel_stats(dataset_path, EmbodimentTag(embodiment_tag))
                    prepared_paths.add(dataset_path)

                progress_anchor_manifest = self.config.data.progress_anchor_manifest
                offline_rl_manifest = self.config.data.offline_rl_manifest
                if (
                    progress_anchor_manifest is not None or offline_rl_manifest is not None
                ) and len(dataset_spec.dataset_paths) != 1:
                    raise ValueError("Anchor manifests currently support exactly one dataset root")

                sample_groups = [None]
                if sampling_group_weights is not None:
                    sample_groups = (
                        ["autonomous", "intervention"]
                        if _has_intervention_metadata(dataset_path)
                        else ["teleop"]
                    )

                for sample_group in sample_groups:
                    dataset = ShardedSingleStepDataset(
                        dataset_path=dataset_path,
                        embodiment_tag=EmbodimentTag(embodiment_tag),
                        modality_configs=self.config.data.modality_configs[embodiment_tag],
                        shard_size=self.config.data.shard_size,
                        episode_sampling_rate=self.config.data.episode_sampling_rate,
                        seed=self.config.data.seed,
                        allow_padding=self.config.data.allow_padding,
                        successful_episodes_only=self.config.data.successful_episodes_only,
                        exclude_failed_episodes=self.config.data.exclude_failed_episodes,
                        recap_enabled=self.config.data.recap_enabled,
                        sample_group=sample_group,
                        filter_static_joint_anchors=self.config.data.filter_static_joint_anchors,
                        static_joint_delta_threshold=self.config.data.static_joint_delta_threshold,
                        static_joint_min_duration_seconds=(
                            self.config.data.static_joint_min_duration_seconds
                        ),
                        filter_invalid_action_anchors=self.config.data.filter_invalid_action_anchors,
                        progress_anchor_manifest=progress_anchor_manifest,
                        offline_rl_manifest=offline_rl_manifest,
                    )
                    if sample_group is None:
                        datasets.append(dataset)
                    else:
                        datasets_by_group[sample_group].append(dataset)

            if sampling_group_weights is not None:
                continue
            dataset_lengths = np.array([len(dataset) for dataset in datasets])
            dataset_relative_lengths = dataset_lengths / dataset_lengths.sum()
            for dataset, relative_length in zip(datasets, dataset_relative_lengths):
                weight = relative_length * dataset_spec.mix_ratio
                all_datasets.append(dataset)
                all_weights.append(weight)

        if sampling_group_weights is not None:
            for group_name, target_weight in sampling_group_weights.items():
                group_datasets = datasets_by_group[group_name]
                if target_weight > 0 and not group_datasets:
                    raise ValueError(f"No datasets are available for sampling group {group_name!r}")
                group_lengths = np.array(
                    [sum(dataset.shard_lengths) for dataset in group_datasets], dtype=np.float64
                )
                if len(group_lengths) == 0:
                    continue
                group_relative_lengths = group_lengths / group_lengths.sum()
                for dataset, relative_length in zip(group_datasets, group_relative_lengths):
                    all_datasets.append(dataset)
                    all_weights.append(target_weight * relative_length)

        alpha = self.config.data.ds_weights_alpha
        if alpha is not None and len(all_datasets) > 1:
            ds_lengths = np.array([len(dataset) for dataset in all_datasets], dtype=np.float64)
            all_weights = (np.power(ds_lengths, alpha) / np.power(ds_lengths[0], alpha)).tolist()
            print(
                f"Applied ds_weights_alpha={alpha} across {len(all_datasets)} datasets; "
                "this overrides per-dataset mix_ratio sampling weights."
            )

        train_dataset = ShardedMixtureDataset(
            datasets=all_datasets,
            weights=all_weights,
            processor=processor,
            seed=self.config.data.seed,
            training=True,
            num_shards_per_epoch=self.config.data.num_shards_per_epoch,
            override_pretraining_statistics=self.config.data.override_pretraining_statistics,
        )
        eval_dataset = None
        if self.config.training.fixed_eval_subset_size > 0:
            from gr00t.data.dataset.fixed_eval_dataset import build_fixed_eval_subset

            eval_dataset = build_fixed_eval_subset(
                train_dataset,
                subset_size=self.config.training.fixed_eval_subset_size,
                seed=self.config.training.fixed_eval_seed,
                noise_beta_alpha=self.config.model.noise_beta_alpha,
                noise_beta_beta=self.config.model.noise_beta_beta,
                noise_s=self.config.model.noise_s,
            )
        return train_dataset, eval_dataset
