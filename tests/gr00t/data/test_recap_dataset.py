from types import SimpleNamespace
from unittest.mock import Mock

from gr00t.data.dataset import sharded_single_step_dataset as dataset_module
from gr00t.data.types import EmbodimentTag, ModalityConfig
import numpy as np
import pytest


@pytest.mark.parametrize("enabled", [False, True])
def test_recap_shard_keeps_failures_and_uses_original_episode_lengths(monkeypatch, enabled):
    class Loader:
        episode_lengths = [8, 4]
        episodes_metadata = [{"outcome": "failure"}, {"outcome": "success"}]

        def __init__(self, **kwargs):
            pass

        def __getitem__(self, index):
            return SimpleNamespace(episode_index=index)

        def get_episode_length(self, index):
            return self.episode_lengths[index]

    monkeypatch.setattr(dataset_module, "LeRobotEpisodeLoader", Loader)
    dataset = dataset_module.ShardedSingleStepDataset(
        dataset_path="/unused",
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        modality_configs={"action": ModalityConfig(delta_indices=[0, 1], modality_keys=["token"])},
        episode_sampling_rate=1.0,
        recap_enabled=enabled,
    )
    assert sum(dataset.shard_lengths) == 10
    dataset.get_datapoint = Mock(
        side_effect=lambda episode, step, metadata=None: (
            episode.episode_index,
            int(step),
            metadata,
        )
    )
    rows = [row for index in range(len(dataset)) for row in dataset.get_shard(index)]
    assert {row[0] for row in rows} == {0, 1}
    for episode, step, metadata in rows:
        if not enabled:
            assert metadata is None
        else:
            expected = -1.0 if episode == 0 else -(4 - step - 1) / 8
            assert metadata == {"recap_return": expected}


def test_recap_metadata_is_attached_before_processor(monkeypatch):
    dataset = object.__new__(dataset_module.ShardedSingleStepDataset)
    content = SimpleNamespace(metadata={})
    monkeypatch.setattr(dataset_module, "extract_step_data", lambda *args: content)
    dataset.modality_configs = {}
    dataset.embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    dataset.allow_padding = False
    dataset.processor = lambda messages: messages[0]["content"].metadata
    result = dataset.get_datapoint(np.zeros(1), 0, {"recap_return": -1.0})
    assert result == {"recap_return": -1.0}
