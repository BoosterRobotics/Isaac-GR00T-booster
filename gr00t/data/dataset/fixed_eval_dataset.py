# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, preprocessed evaluation subset for sharded robot datasets."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from torch.utils.data import Dataset

from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset


class FixedProcessedDataset(Dataset):
    def __init__(self, samples: list[dict]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def build_fixed_eval_subset(
    train_dataset: ShardedMixtureDataset,
    *,
    subset_size: int,
    seed: int,
    noise_beta_alpha: float,
    noise_beta_beta: float,
    noise_s: float,
) -> FixedProcessedDataset:
    """Select fixed anchors and freeze preprocessing plus flow randomness."""

    if len(train_dataset.datasets) != 1:
        raise ValueError("Fixed evaluation currently requires exactly one source dataset")
    source = train_dataset.datasets[0]
    segments = [
        (episode_index, np.asarray(step_indices, dtype=np.int64))
        for shard in source.sharded_episodes
        for episode_index, step_indices in shard
        if len(step_indices) > 0
    ]
    lengths = np.asarray([len(step_indices) for _, step_indices in segments], dtype=np.int64)
    total = int(lengths.sum())
    if subset_size < 1 or subset_size > total:
        raise ValueError(f"fixed_eval_subset_size must be in [1, {total}], got {subset_size}")

    rng = np.random.default_rng(seed)
    flat_indices = rng.choice(total, size=subset_size, replace=False)
    cumulative = np.cumsum(lengths)
    references = []
    for flat_index in flat_indices:
        segment_index = int(np.searchsorted(cumulative, flat_index, side="right"))
        segment_start = 0 if segment_index == 0 else int(cumulative[segment_index - 1])
        episode_index, step_indices = segments[segment_index]
        references.append((episode_index, int(step_indices[int(flat_index) - segment_start])))

    by_episode: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for output_index, (episode_index, step_index) in enumerate(references):
        by_episode[episode_index].append((output_index, step_index))

    samples: list[dict | None] = [None] * subset_size
    processor = train_dataset.processor
    was_training = processor.training
    processor.eval()
    try:
        for episode_index, output_steps in by_episode.items():
            episode_data = source.episode_loader[episode_index]
            for output_index, step_index in output_steps:
                samples[output_index] = source.get_datapoint(episode_data, step_index)
    finally:
        processor.train() if was_training else processor.eval()

    finalized = []
    for sample in samples:
        if sample is None:
            raise AssertionError("Fixed evaluation sample construction was incomplete")
        action = np.asarray(sample["action"], dtype=np.float32)
        sample["flow_noise"] = rng.standard_normal(action.shape).astype(np.float32)
        beta = rng.beta(noise_beta_alpha, noise_beta_beta)
        sample["flow_time"] = np.asarray((1.0 - beta) * noise_s, dtype=np.float32)
        sample["return_loss"] = np.asarray(True)
        finalized.append(sample)
    return FixedProcessedDataset(finalized)
