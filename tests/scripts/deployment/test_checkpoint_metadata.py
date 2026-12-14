# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys

import pytest


DEPLOYMENT_DIR = Path(__file__).resolve().parents[3] / "scripts" / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from _checkpoint_metadata import (  # noqa: E402
    resolve_checkpoint_embodiment,
    resolve_processor_config_path,
)
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402


def _write_processor_config(path: Path, embodiments: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "processor_kwargs": {
                    "modality_configs": {embodiment: {} for embodiment in embodiments}
                }
            }
        )
    )


def test_resolve_processor_config_at_checkpoint_root(tmp_path):
    config_path = tmp_path / "processor_config.json"
    _write_processor_config(config_path, ["libero_sim"])

    assert resolve_processor_config_path(tmp_path) == config_path
    assert resolve_checkpoint_embodiment(tmp_path, None) is EmbodimentTag.LIBERO_PANDA


def test_resolve_processor_config_in_finetuning_subdirectory(tmp_path):
    config_path = tmp_path / "processor" / "processor_config.json"
    _write_processor_config(config_path, ["new_embodiment"])

    assert resolve_processor_config_path(tmp_path) == config_path
    assert resolve_checkpoint_embodiment(tmp_path, None) is EmbodimentTag.NEW_EMBODIMENT


def test_explicit_embodiment_does_not_require_local_metadata(tmp_path):
    assert (
        resolve_checkpoint_embodiment(tmp_path / "remote-or-not-yet-present", "NEW_EMBODIMENT")
        is EmbodimentTag.NEW_EMBODIMENT
    )


def test_multiple_finetuning_embodiments_still_require_explicit_tag(tmp_path):
    _write_processor_config(
        tmp_path / "processor" / "processor_config.json",
        ["libero_sim", "new_embodiment"],
    )

    with pytest.raises(ValueError, match="Multiple embodiments"):
        resolve_checkpoint_embodiment(tmp_path, None)
