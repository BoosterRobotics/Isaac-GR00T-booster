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

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from gr00t.data.interfaces import ShardedDataset
from gr00t.data.progress import load_offline_rl_manifest, load_progress_anchor_manifest
from gr00t.data.types import EmbodimentTag, MessageType, ModalityConfig, VLAStepData
from gr00t.utils.recap import recap_return_target as _recap_return_target

from .lerobot_episode_loader import LeRobotEpisodeLoader


INTERVENTION_CONTROL_SOURCE = "intervention.control_source"
ROBOT_JOINT_STATE = "observation.state"
POLICY_VALID = "telemetry.policy_valid"
HUMAN_CONTROL_SOURCE = 1
# UNITREE_G1_SONIC observation.state layout: legs + waist + arms, excluding hand joints.
SONIC_BODY_JOINT_INDICES = np.r_[0:22, 29:36]
SAMPLE_GROUPS = {"teleop", "autonomous", "intervention"}
logger = logging.getLogger(__name__)


def extract_step_data(
    episode_data: pd.DataFrame,
    step_index: int,
    modality_configs: dict[str, ModalityConfig],
    embodiment_tag: EmbodimentTag,
    allow_padding: bool = False,
    metadata: dict | None = None,
) -> VLAStepData:
    step_data = {}
    metadata = {} if metadata is None else dict(metadata)

    # Extract data for each configured modality
    for modality, config in modality_configs.items():
        step_data[modality] = {}
        # Sample timesteps according to delta indices configuration
        indices_to_load = [step_index + delta_index for delta_index in config.delta_indices]
        if allow_padding:
            indices_to_load = [max(0, min(idx, len(episode_data) - 1)) for idx in indices_to_load]
        for key in config.modality_keys:
            if f"{modality}.{key}" in episode_data.columns:
                modality_data = episode_data[f"{modality}.{key}"].iloc[indices_to_load]
            else:
                raise KeyError(
                    f"{modality}.{key} not found in episode data, available keys: {episode_data.columns}"
                )
            if modality in ["state", "action"]:
                # Stack arrays for numerical modalities
                step_data[modality][key] = np.vstack(
                    [
                        np.array(modality_data.iloc[i]).astype(np.float32)
                        for i in range(len(modality_data))
                    ]
                )
            else:
                # Keep as lists for other modalities (video, language)
                step_data[modality][key] = modality_data.tolist()

        for key, column in (config.validity_keys or {}).items():
            if column in episode_data:
                validity = np.vstack(episode_data[column].iloc[indices_to_load].to_numpy())
                if validity.shape != (len(indices_to_load), 1) or validity.dtype.kind != "b":
                    raise ValueError(f"{column} must contain one boolean per frame")
                metadata[f"{modality}_validity.{key}"] = validity

        if modality == "action":
            for key in config.auxiliary_keys or []:
                modality_data = episode_data[f"action.{key}"].iloc[indices_to_load]
                metadata[f"auxiliary_action.{key}"] = np.vstack(
                    [
                        np.asarray(modality_data.iloc[i], dtype=np.float32)
                        for i in range(len(modality_data))
                    ]
                )

    # Parse extracted data into VLAStepData structure
    video_data = step_data.get("video", {})
    mask_data = step_data.get("mask", {})
    state_data = step_data.get("state", {})
    action_data = step_data.get("action", {})
    language_data = step_data.get("language", {})
    assert len(language_data) == 1, f"Expected 1 language, got {len(language_data)}"
    text = language_data[list(language_data.keys())[0]][0]

    vla_step_data = VLAStepData(
        images=video_data,
        masks=mask_data if mask_data else None,
        states=state_data,
        actions=action_data,
        text=text,
        embodiment=embodiment_tag,
        metadata=metadata,
    )
    return vla_step_data


class ShardedSingleStepDataset(ShardedDataset):
    """
    Single-step dataset that creates shards from individual timesteps across episodes.

    This dataset implementation provides step-level data access for VLA training by:
    1. Loading episodes using LeRobotEpisodeLoader
    2. Splitting episodes into individual timesteps
    3. Organizing timesteps into balanced shards for efficient loading
    4. Supporting episode subsampling for data efficiency

    The sharding strategy ensures balanced shard sizes while maintaining randomization
    across episodes and timesteps within episodes. Each shard contains a mix of
    timesteps from different episodes to improve training diversity.

    Key features:
    - Step-level data access (vs episode-level)
    - Balanced sharding for consistent batch sizes
    - Episode subsampling via sampling rate
    - Integration with LeRobot data format
    - Support for multi-modal data (video, state, action, language)

    Args:
        dataset_path: Path to LeRobot format dataset directory
        embodiment_tag: Embodiment identifier for cross-embodiment training
        modality_configs: Configuration for each modality (sampling, keys)
        shard_size: Target number of timesteps per shard
        episode_sampling_rate: Fraction of episode timesteps to use (for efficiency)
        seed: Random seed for reproducible sharding and sampling
        allow_padding: Whether to allow padding of indices to valid range [0, max_length - 1]

    Example:
        >>> dataset = ShardedSingleStepDataset(
        ...     dataset_path="/path/to/lerobot_dataset",
        ...     embodiment_tag=EmbodimentTag.FRANKA,
        ...     modality_configs={
        ...         "video": ModalityConfig(delta_indices=[0], modality_keys=["front_cam"]),
        ...         "state": ModalityConfig(delta_indices=[0], modality_keys=["joint_positions"]),
        ...         "action": ModalityConfig(
        ...             delta_indices=list(range(8)), modality_keys=["joint_velocities"]
        ...         ),
        ...     },
        ...     shard_size=1024,
        ...     episode_sampling_rate=0.1,
        ... )
        >>> shard_data = dataset.get_shard(0)  # Get first shard of processed timesteps
    """

    def __init__(
        self,
        dataset_path: str | Path,
        embodiment_tag: EmbodimentTag,
        modality_configs: dict[str, ModalityConfig],
        shard_size: int = 2**10,  # 1024 steps
        episode_sampling_rate: float = 0.1,
        seed: int = 42,
        allow_padding: bool = False,
        successful_episodes_only: bool = False,
        exclude_failed_episodes: bool = False,
        recap_enabled: bool = False,
        sample_group: str | None = None,
        filter_static_joint_anchors: bool = False,
        static_joint_delta_threshold: float = 0.006,
        static_joint_min_duration_seconds: float = 0.6,
        filter_invalid_action_anchors: bool = False,
        progress_anchor_manifest: str | Path | None = None,
        offline_rl_manifest: str | Path | None = None,
    ):
        """Initialize single-step dataset with sharding configuration."""
        super().__init__(dataset_path)
        self.embodiment_tag = embodiment_tag
        self.modality_configs = modality_configs
        self.shard_size = shard_size
        self.episode_sampling_rate = episode_sampling_rate
        self.seed = seed
        self.allow_padding = allow_padding
        self.successful_episodes_only = successful_episodes_only
        self.exclude_failed_episodes = exclude_failed_episodes
        self.recap_enabled = recap_enabled
        if sample_group not in SAMPLE_GROUPS | {None}:
            raise ValueError(f"Unknown sample group: {sample_group!r}")
        self.sample_group = sample_group
        self.filter_static_joint_anchors = filter_static_joint_anchors
        self.static_joint_delta_threshold = static_joint_delta_threshold
        self.static_joint_min_duration_seconds = static_joint_min_duration_seconds
        self.filter_invalid_action_anchors = filter_invalid_action_anchors
        if static_joint_delta_threshold <= 0:
            raise ValueError("static_joint_delta_threshold must be positive")
        if static_joint_min_duration_seconds <= 0:
            raise ValueError("static_joint_min_duration_seconds must be positive")
        self.processor = None
        self.rng = np.random.default_rng(seed)
        action_delta_indices = modality_configs["action"].delta_indices
        self.action_horizon = max(action_delta_indices) - min(action_delta_indices) + 1

        self.episode_loader = LeRobotEpisodeLoader(
            dataset_path=dataset_path,
            modality_configs=modality_configs,
        )
        self.recap_max_episode_length = max(self.episode_loader.episode_lengths, default=1)
        if progress_anchor_manifest is not None and offline_rl_manifest is not None:
            raise ValueError("offline_rl_manifest cannot be combined with progress_anchor_manifest")
        self.offline_rl_manifest = offline_rl_manifest
        self.progress_anchor_manifest = progress_anchor_manifest or offline_rl_manifest
        self._progress_anchor_indices: dict[int, np.ndarray] = {}
        self._progress_anchor_metadata: dict[tuple[int, int], dict] = {}
        if self.progress_anchor_manifest is not None:
            manifest_loader = (
                load_offline_rl_manifest
                if offline_rl_manifest is not None
                else load_progress_anchor_manifest
            )
            manifest_indices, manifest_metadata, _ = manifest_loader(
                self.progress_anchor_manifest,
                dataset_path=dataset_path,
                expected_action_horizon=self.action_horizon,
            )
            episode_positions = {
                int(metadata["episode_index"]): position
                for position, metadata in enumerate(self.episode_loader.episodes_metadata)
            }
            for manifest_episode, step_indices in manifest_indices.items():
                if manifest_episode not in episode_positions:
                    raise ValueError(
                        f"Progress manifest references episode {manifest_episode}, which is not "
                        f"present in {dataset_path}"
                    )
                episode_position = episode_positions[manifest_episode]
                effective_length = self.get_effective_episode_length(episode_position)
                if np.any(step_indices >= effective_length):
                    raise ValueError(
                        f"Progress manifest contains an out-of-range anchor for episode "
                        f"{manifest_episode}; effective length is {effective_length}"
                    )
                self._progress_anchor_indices[episode_position] = step_indices
                for step_index in step_indices.tolist():
                    self._progress_anchor_metadata[(episode_position, int(step_index))] = (
                        manifest_metadata[(manifest_episode, int(step_index))]
                    )
        if self.filter_static_joint_anchors and not self.episode_loader.has_feature(
            ROBOT_JOINT_STATE
        ):
            raise ValueError(f"Static-joint filtering requires raw feature {ROBOT_JOINT_STATE!r}")
        if self.filter_invalid_action_anchors and not self.episode_loader.has_feature(POLICY_VALID):
            raise ValueError(f"Invalid-action filtering requires raw feature {POLICY_VALID!r}")
        self.static_joint_anchors_filtered = 0
        self.invalid_action_anchors_filtered = 0

        # Create balanced shards from episode timesteps
        self.shard_dataset()

    def shard_dataset(self):
        """
        Create balanced shards by distributing episode timesteps across shards.

        The sharding process:
        1. Shuffle episode order for randomization
        2. Split each episode into multiple sub-sequences based on sampling rate
        3. Distribute sub-sequences across shards to balance shard sizes
        4. Use greedy assignment to minimize shard size variance

        This approach ensures:
        - Balanced shard sizes for consistent training batches
        - Diversity within shards (mix of episodes and timesteps)
        - Reproducible sharding based on seed
        """
        eligible_episode_indices = self._get_eligible_episode_indices()
        shuffled_episode_indices = self.rng.permutation(eligible_episode_indices)
        num_splits = int(1 / self.episode_sampling_rate)

        assert len(shuffled_episode_indices) > 0, (
            f"No valid trajectories found for dataset {self.dataset_path}"
        )

        # Build non-empty episode sub-sequences first. Small datasets can have fewer
        # non-empty sub-sequences than the shard count implied by shard_size.
        episode_splits = []
        total_steps = 0
        for ep_idx in shuffled_episode_indices:
            step_indices = self._get_episode_step_indices(ep_idx)
            self.rng.shuffle(step_indices)
            total_steps += len(step_indices)
            for i in range(num_splits):
                split_step_indices = step_indices[i::num_splits]
                if len(split_step_indices) > 0:
                    episode_splits.append((ep_idx, split_step_indices))

        assert total_steps > 0 and len(episode_splits) > 0, (
            f"No valid timesteps found for dataset {self.dataset_path}; "
            f"episode lengths may be shorter than action horizon {self.action_horizon}"
        )

        # Calculate num_shards: bounded by total_steps/shard_size and episode_splits count
        # Never more shards than episode_splits to ensure all shards are non-empty
        num_shards = min(np.ceil(total_steps / self.shard_size).astype(int), len(episode_splits))

        # Initialize shard containers
        sharded_episodes = [[] for _ in range(num_shards)]
        shard_lengths = np.zeros(num_shards, dtype=int)

        # Distribute episode sub-sequences across shards
        # First pass: ensure each shard gets at least one episode_split (round-robin)
        # This guarantees no shard is empty when num_shards <= len(episode_splits)
        for i, (ep_idx, split_step_indices) in enumerate(episode_splits):
            if i < num_shards:
                # First num_shards items: one per shard (guarantees non-empty)
                shard_index = i
            else:
                # Remaining items: assign to shard with minimum current length (greedy balancing)
                shard_index = np.argmin(shard_lengths)
            sharded_episodes[shard_index].append((ep_idx, split_step_indices))
            shard_lengths[shard_index] += len(split_step_indices)

        # Validate shard creation
        assert all(shard_lengths[i] > 0 for i in range(num_shards)), (
            "All shards must have length greater than 0"
        )

        print(f"Generated {num_shards} shards for dataset {self.dataset_path}")
        print(
            f"Total steps: {total_steps}, average shard length: {total_steps / num_shards}, shard length std: {np.std(shard_lengths)}"
        )
        if self.filter_static_joint_anchors:
            print(
                f"Static-joint filter removed {self.static_joint_anchors_filtered} anchors "
                f"from {self.dataset_path} ({self.sample_group or 'all'} group)"
            )
        if self.filter_invalid_action_anchors:
            print(
                f"Invalid-policy filter removed {self.invalid_action_anchors_filtered} anchors "
                f"from {self.dataset_path} ({self.sample_group or 'all'} group)"
            )
        self.sharded_episodes = sharded_episodes
        self.shard_lengths = shard_lengths

    def _get_eligible_episode_indices(self) -> list[int]:
        """Filter episodes by outcome and episode-level intervention group."""
        self._control_source_by_episode: dict[int, np.ndarray] = {}
        if (
            not self.successful_episodes_only
            and not self.exclude_failed_episodes
            and self.sample_group is None
        ):
            if self.progress_anchor_manifest is not None:
                return sorted(self._progress_anchor_indices)
            return list(range(len(self.episode_loader.episode_lengths)))

        has_intervention_feature = self.episode_loader.has_feature(INTERVENTION_CONTROL_SOURCE)
        if self.sample_group == "teleop" and has_intervention_feature:
            raise ValueError(
                f"{self.dataset_path} contains intervention metadata and cannot be sampled as "
                "the teleop group"
            )
        if self.sample_group in {"autonomous", "intervention"} and not has_intervention_feature:
            raise ValueError(
                f"{self.dataset_path} does not contain {INTERVENTION_CONTROL_SOURCE!r}"
            )

        eligible = []
        outcome_presence = ["outcome" in meta for meta in self.episode_loader.episodes_metadata]
        if self.successful_episodes_only and any(outcome_presence) and not all(outcome_presence):
            raise ValueError(f"{self.dataset_path} has incomplete episode outcome metadata")

        for episode_index, episode_metadata in enumerate(self.episode_loader.episodes_metadata):
            if (
                self.progress_anchor_manifest is not None
                and episode_index not in self._progress_anchor_indices
            ):
                continue
            outcome = str(episode_metadata.get("outcome", "")).strip().lower()
            if self.exclude_failed_episodes and outcome == "failure":
                continue
            if self.successful_episodes_only and "outcome" in episode_metadata:
                if str(episode_metadata["outcome"]).lower() != "success":
                    continue

            if self.sample_group in {"autonomous", "intervention"}:
                control_source = self.episode_loader.load_raw_feature(
                    episode_index, INTERVENTION_CONTROL_SOURCE
                )
                self._control_source_by_episode[episode_index] = control_source
                episode_group = "intervention" if np.any(control_source != 0) else "autonomous"
                if episode_group != self.sample_group:
                    continue

            eligible.append(episode_index)
        return eligible

    def _get_static_joint_anchor_mask(self, episode_index: int) -> np.ndarray:
        """Keep anchors outside sustained near-static body-joint intervals."""
        effective_length = self.get_effective_episode_length(episode_index)
        keep = np.ones(effective_length, dtype=bool)
        if effective_length == 0:
            return keep

        joint_state = self.episode_loader.load_raw_array_feature(episode_index, ROBOT_JOINT_STATE)
        if joint_state.ndim != 2 or joint_state.shape[1] <= SONIC_BODY_JOINT_INDICES[-1]:
            raise ValueError(
                f"Static-joint filtering expects {ROBOT_JOINT_STATE!r} with at least "
                f"{SONIC_BODY_JOINT_INDICES[-1] + 1} values, got {joint_state.shape}"
            )

        frame_motion = np.full(len(joint_state), np.inf, dtype=np.float64)
        frame_motion[1:] = np.max(
            np.abs(np.diff(joint_state[:, SONIC_BODY_JOINT_INDICES], axis=0)), axis=1
        )
        static_frames = frame_motion < self.static_joint_delta_threshold
        edges = np.diff(np.r_[False, static_frames, False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)

        min_run_frames = max(
            1,
            int(np.ceil(self.static_joint_min_duration_seconds * self.episode_loader.fps)),
        )
        boundary_frames = max(1, int(round(0.2 * self.episode_loader.fps)))
        for start, end in zip(starts, ends):
            if end - start < min_run_frames:
                continue
            first_anchor = start + boundary_frames
            last_anchor_exclusive = min(end - boundary_frames, effective_length)
            if first_anchor < last_anchor_exclusive:
                keep[first_anchor:last_anchor_exclusive] = False

        # Retain one second of terminal hold supervision for successful stopping.
        terminal_keep_frames = max(1, int(round(self.episode_loader.fps)))
        keep[max(0, effective_length - terminal_keep_frames) :] = True
        return keep

    def _get_episode_step_indices(self, episode_index: int) -> np.ndarray:
        """Return valid anchors after control-source and static-joint filtering."""
        effective_length = self.get_effective_episode_length(episode_index)
        if self.progress_anchor_manifest is not None:
            eligible = np.zeros(effective_length, dtype=bool)
            eligible[
                self._progress_anchor_indices.get(episode_index, np.array([], dtype=np.int64))
            ] = True
        else:
            eligible = np.ones(effective_length, dtype=bool)

        if self.sample_group == "intervention":
            control_source = self._control_source_by_episode[episode_index]
            if len(control_source) != self.episode_loader.get_episode_length(episode_index):
                raise ValueError(
                    f"Episode {episode_index} has {len(control_source)} control-source values but "
                    f"length {self.episode_loader.get_episode_length(episode_index)}"
                )
            human_control = control_source == HUMAN_CONTROL_SOURCE
            if len(human_control) < self.action_horizon:
                return np.array([], dtype=np.int64)
            windows = np.lib.stride_tricks.sliding_window_view(human_control, self.action_horizon)
            eligible &= np.all(windows, axis=1)

        if self.filter_static_joint_anchors:
            before = int(np.count_nonzero(eligible))
            eligible &= self._get_static_joint_anchor_mask(episode_index)
            self.static_joint_anchors_filtered += before - int(np.count_nonzero(eligible))

        if self.filter_invalid_action_anchors:
            before = int(np.count_nonzero(eligible))
            policy_valid = self.episode_loader.load_raw_feature(episode_index, POLICY_VALID)
            expected_length = self.episode_loader.get_episode_length(episode_index)
            if len(policy_valid) != expected_length:
                raise ValueError(
                    f"Episode {episode_index} has {len(policy_valid)} policy-valid values but "
                    f"length {expected_length}"
                )
            valid_frames = np.asarray(policy_valid, dtype=bool)
            if len(valid_frames) < self.action_horizon:
                return np.array([], dtype=np.int64)
            valid_windows = np.lib.stride_tricks.sliding_window_view(
                valid_frames, self.action_horizon
            ).all(axis=1)
            eligible &= valid_windows
            self.invalid_action_anchors_filtered += before - int(np.count_nonzero(eligible))

        return np.flatnonzero(eligible)

    def get_effective_episode_length(self, episode_index: int) -> int:
        """Get the effective episode length accounting for action horizon."""
        original_length = self.episode_loader.get_episode_length(episode_index)
        return max(0, original_length - self.action_horizon + 1)

    def __len__(self):
        """Return the number of shards in the dataset."""
        return len(self.shard_lengths)

    def get_datapoint(
        self, episode_data: pd.DataFrame, step_index: int, metadata: dict | None = None
    ) -> dict:
        """
        Extract and process a single timestep from episode data.

        Converts raw episode data into a VLAStepData structure and applies
        the configured processor to create model-ready inputs.

        Args:
            episode_data: Complete episode DataFrame from LeRobotEpisodeLoader
            step_index: Timestep index within the episode to extract

        Returns:
            Processed datapoint ready for model training

        Raises:
            AssertionError: If processor is not set before calling this method
        """
        assert self.processor is not None, "Processor must be set before getting datapoints"
        vla_step_data = extract_step_data(
            episode_data,
            step_index,
            self.modality_configs,
            self.embodiment_tag,
            self.allow_padding,
            metadata,
        )
        # Apply processor to convert to model inputs
        if metadata is not None:
            vla_step_data.metadata.update(metadata)
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        return self.processor(messages)

    def get_shard_length(self, idx: int) -> int:
        """Get the number of timesteps in a specific shard."""
        return self.shard_lengths[idx]

    def get_shard(self, idx: int) -> list:
        """
        Load and process all timesteps in a specific shard.

        Loads the required episodes and extracts all timesteps assigned to this shard,
        applying the configured processor to each timestep.

        Args:
            idx: Shard index to load

        Returns:
            List of processed timesteps ready for model training
        """
        episodes = self.sharded_episodes[idx]
        datapoints = []
        for ep_idx, step_indices in episodes:
            # Load episode data once per episode in shard
            episode_data = self.episode_loader[ep_idx]
            episode_metadata = self.episode_loader.episodes_metadata[ep_idx]
            episode_sample_metadata = {}
            if "feedback_id" in episode_metadata:
                episode_sample_metadata["feedback_id"] = int(episode_metadata["feedback_id"])
            for step_index in step_indices:
                sample_metadata = dict(episode_sample_metadata)
                if self.recap_enabled:
                    sample_metadata["recap_return"] = _recap_return_target(
                        str(episode_metadata.get("outcome", "")),
                        int(step_index),
                        self.episode_loader.get_episode_length(ep_idx),
                        self.recap_max_episode_length,
                    )
                sample_metadata.update(
                    self._progress_anchor_metadata.get((ep_idx, int(step_index)), {})
                )
                datapoints.append(
                    self.get_datapoint(episode_data, step_index, metadata=sample_metadata or None)
                )
        return datapoints

    def get_dataset_statistics(self) -> dict:
        """Get dataset statistics from the underlying episode loader."""
        if self.progress_anchor_manifest is not None:
            return self._get_progress_anchor_statistics()
        return self.episode_loader.get_dataset_statistics()

    def _get_progress_anchor_statistics(self) -> dict:
        """Compute normalization statistics only from manifest-selected anchors.

        Action horizons are streamed episode by episode so a large manifest does
        not materialize all ``N * horizon`` action rows at once. Quantiles use a
        deterministic bounded sample; mean/std/min/max are accumulated exactly.
        """

        stats_accumulators: dict[str, dict[str, dict]] = {"state": {}, "action": {}}
        for modality in stats_accumulators:
            modality_config = self.modality_configs[modality]
            modality_meta = self.episode_loader.modality_meta[modality]
            for group in modality_config.modality_keys:
                group_meta = modality_meta[group]
                dimension = int(group_meta["end"]) - int(group_meta["start"])
                stats_accumulators[modality][group] = {
                    "original_key": group_meta.get(
                        "original_key",
                        "observation.state" if modality == "state" else "action",
                    ),
                    "start": int(group_meta["start"]),
                    "end": int(group_meta["end"]),
                    "count": 0,
                    "sum": np.zeros(dimension, dtype=np.float64),
                    "sumsq": np.zeros(dimension, dtype=np.float64),
                    "min": np.full(dimension, np.inf, dtype=np.float64),
                    "max": np.full(dimension, -np.inf, dtype=np.float64),
                    "samples": [],
                    "sample_count": 0,
                }

        sample_limit = 200_000
        total_anchor_count = sum(len(indices) for indices in self._progress_anchor_indices.values())
        total_rows = {
            "state": total_anchor_count,
            "action": total_anchor_count * len(self.modality_configs["action"].delta_indices),
        }
        for episode_index, anchor_indices in self._progress_anchor_indices.items():
            raw_cache: dict[str, np.ndarray] = {}
            for modality, groups in stats_accumulators.items():
                if modality == "state":
                    source_indices = anchor_indices
                else:
                    action_delta_indices = np.asarray(
                        self.modality_configs["action"].delta_indices, dtype=np.int64
                    )
                    source_indices = anchor_indices[:, None] + action_delta_indices[None, :]

                for group, accumulator in groups.items():
                    original_key = accumulator["original_key"]
                    if original_key not in raw_cache:
                        raw_values = self.episode_loader.load_raw_array_feature(
                            episode_index, original_key
                        )
                        raw_cache[original_key] = (
                            raw_values[:, None] if raw_values.ndim == 1 else raw_values
                        )
                    values = raw_cache[original_key][source_indices]
                    values = np.asarray(values, dtype=np.float32).reshape(
                        -1, raw_cache[original_key].shape[-1]
                    )
                    values = values[:, accumulator["start"] : accumulator["end"]]
                    if values.size == 0:
                        continue
                    values64 = values.astype(np.float64, copy=False)
                    accumulator["count"] += values64.shape[0]
                    accumulator["sum"] += values64.sum(axis=0)
                    accumulator["sumsq"] += np.square(values64).sum(axis=0)
                    accumulator["min"] = np.minimum(accumulator["min"], values64.min(axis=0))
                    accumulator["max"] = np.maximum(accumulator["max"], values64.max(axis=0))
                    if accumulator["sample_count"] < sample_limit:
                        remaining = sample_limit - accumulator["sample_count"]
                        target_count = min(
                            len(values),
                            remaining,
                            max(
                                1,
                                int(round(len(values) * sample_limit / total_rows[modality])),
                            ),
                        )
                        sample_indices = np.linspace(
                            0, len(values) - 1, num=target_count, dtype=np.int64
                        )
                        sample = values[sample_indices]
                        accumulator["samples"].append(sample)
                        accumulator["sample_count"] += len(sample)

        selected_stats: dict[str, dict[str, dict]] = {"state": {}, "action": {}}
        for modality, groups in stats_accumulators.items():
            for group, accumulator in groups.items():
                count = accumulator["count"]
                if count <= 0:
                    raise ValueError(
                        f"Progress manifest contains no usable values for {modality}.{group}"
                    )
                mean = accumulator["sum"] / count
                variance = np.maximum(accumulator["sumsq"] / count - np.square(mean), 0.0)
                samples = np.concatenate(accumulator["samples"], axis=0)
                selected_stats[modality][group] = {
                    "mean": mean.tolist(),
                    "std": np.sqrt(variance).tolist(),
                    "min": accumulator["min"].tolist(),
                    "max": accumulator["max"].tolist(),
                    "q01": np.quantile(samples, 0.01, axis=0).tolist(),
                    "q99": np.quantile(samples, 0.99, axis=0).tolist(),
                }

        # Sonic uses absolute action groups. Preserve cached relative stats for
        # embodiments that need them until a manifest-aware relative-stat pass is
        # added; the selected absolute/state statistics remain exact.
        if "relative_action" in self.episode_loader.stats:
            logger.warning(
                "Progress manifest selected statistics do not recompute relative_action; "
                "using the dataset's cached relative stats"
            )
            selected_stats["relative_action"] = self.episode_loader.stats["relative_action"]
        return selected_stats

    def get_initial_actions(self):
        """Get initial actions from the underlying episode loader."""
        return self.episode_loader.get_initial_actions()

    def rebuild_for_path(
        self,
        dataset_path: str | Path,
        *,
        seed: int,
    ) -> "ShardedSingleStepDataset":
        """Build the same dataset contract against another immutable dataset root."""
        return type(self)(
            dataset_path=dataset_path,
            embodiment_tag=self.embodiment_tag,
            modality_configs=self.modality_configs,
            shard_size=self.shard_size,
            episode_sampling_rate=self.episode_sampling_rate,
            seed=seed,
            allow_padding=self.allow_padding,
            successful_episodes_only=self.successful_episodes_only,
            exclude_failed_episodes=self.exclude_failed_episodes,
            recap_enabled=self.recap_enabled,
            sample_group=self.sample_group,
            progress_anchor_manifest=(
                None if self.offline_rl_manifest is not None else self.progress_anchor_manifest
            ),
            offline_rl_manifest=self.offline_rl_manifest,
        )
