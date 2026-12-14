# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from gr00t.data.dataset.fixed_eval_dataset import build_fixed_eval_subset
import numpy as np


class _Processor:
    def __init__(self):
        self.training = True

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class _EpisodeLoader:
    def __getitem__(self, episode_index):
        return episode_index


class _Source:
    sharded_episodes = [[(0, np.arange(5)), (1, np.arange(5))]]
    episode_loader = _EpisodeLoader()

    def __init__(self, processor):
        self.processor = processor

    def get_datapoint(self, episode_data, step_index):
        assert not self.processor.training
        return {
            "sample_id": np.asarray((episode_data, step_index), dtype=np.int64),
            "action": np.zeros((4, 7), dtype=np.float32),
        }


class _Mixture:
    def __init__(self):
        self.processor = _Processor()
        self.datasets = [_Source(self.processor)]


def test_fixed_eval_subset_reuses_samples_and_flow_randomness():
    first_mixture = _Mixture()
    second_mixture = _Mixture()

    first = build_fixed_eval_subset(
        first_mixture,
        subset_size=6,
        seed=123,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
    )
    second = build_fixed_eval_subset(
        second_mixture,
        subset_size=6,
        seed=123,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
    )

    assert first_mixture.processor.training
    assert second_mixture.processor.training
    for first_sample, second_sample in zip(first.samples, second.samples):
        np.testing.assert_array_equal(first_sample["sample_id"], second_sample["sample_id"])
        np.testing.assert_array_equal(first_sample["flow_noise"], second_sample["flow_noise"])
        np.testing.assert_array_equal(first_sample["flow_time"], second_sample["flow_time"])
        assert bool(first_sample["return_loss"])
