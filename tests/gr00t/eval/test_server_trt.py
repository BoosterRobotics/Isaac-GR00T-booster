# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from gr00t.deployment.modes import FULL_PIPELINE_COMPONENTS
from gr00t.eval.run_gr00t_server import _validate_complete_trt_bundle
import pytest


def _write_engine_bundle(path: Path, *, legacy_vit: bool = False) -> None:
    for component in FULL_PIPELINE_COMPONENTS:
        name = (
            "vit_bf16.engine"
            if legacy_vit and component.engine == "vit.engine"
            else component.engine
        )
        (path / name).touch()


@pytest.mark.parametrize("legacy_vit", [False, True])
def test_validate_complete_trt_bundle_accepts_complete_bundle(tmp_path, legacy_vit):
    _write_engine_bundle(tmp_path, legacy_vit=legacy_vit)
    _validate_complete_trt_bundle(str(tmp_path))


def test_validate_complete_trt_bundle_reports_missing_engines(tmp_path):
    _write_engine_bundle(tmp_path)
    (tmp_path / "llm_bf16.engine").unlink()

    with pytest.raises(FileNotFoundError, match="llm_bf16.engine"):
        _validate_complete_trt_bundle(str(tmp_path))
