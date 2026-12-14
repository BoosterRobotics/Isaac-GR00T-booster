from unittest.mock import patch

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import get_backbone_cls
from gr00t.utils.hf_model_name import hf_model_repo_id, normalize_hf_model_name
from huggingface_hub.errors import LocalEntryNotFoundError
import pytest


def test_relocate_huggingface_cache_snapshot_path_without_changing_revision() -> None:
    model_name = (
        "/workspace/cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/"
        "snapshots/9ce19a195e423419c349abfc86fd07178b230561"
    )

    with patch(
        "gr00t.utils.hf_model_name.snapshot_download", return_value="/local/snapshot"
    ) as load:
        assert normalize_hf_model_name(model_name) == "/local/snapshot"

    load.assert_called_once_with(
        "nvidia/Cosmos-Reason2-2B",
        revision="9ce19a195e423419c349abfc86fd07178b230561",
        local_files_only=True,
    )
    assert hf_model_repo_id(model_name) == "nvidia/Cosmos-Reason2-2B"
    assert get_backbone_cls(Gr00tN1d7Config(model_name=model_name)).__name__ == "Qwen3Backbone"


def test_missing_snapshot_does_not_fall_back_to_unpinned_hub_model() -> None:
    model_name = "/missing/cache/models--nvidia--Cosmos-Reason2-2B/snapshots/old-revision"

    with patch(
        "gr00t.utils.hf_model_name.snapshot_download",
        side_effect=LocalEntryNotFoundError("not cached"),
    ):
        with pytest.raises(FileNotFoundError, match="old-revision"):
            normalize_hf_model_name(model_name)


def test_preserve_existing_huggingface_cache_snapshot(tmp_path) -> None:
    snapshot = tmp_path / "hub" / "models--nvidia--Cosmos-Reason2-2B" / "snapshots" / "revision"
    snapshot.mkdir(parents=True)

    assert normalize_hf_model_name(str(snapshot)) == str(snapshot)


def test_preserve_repo_ids_and_non_huggingface_local_paths(tmp_path) -> None:
    local_model = tmp_path / "custom-model"
    local_model.mkdir()

    assert normalize_hf_model_name("nvidia/Cosmos-Reason2-2B") == "nvidia/Cosmos-Reason2-2B"
    assert normalize_hf_model_name(str(local_model)) == str(local_model)
