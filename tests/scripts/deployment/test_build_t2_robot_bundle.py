# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from scripts.deployment.build_t2_robot_bundle import (
    _POLICY_TARGET_LIMIT_CLIP_BLOCK,
    BOOSTER_CONTROLLER_PATH,
    CONTROLLER_BUNDLE_PATH,
    _copy_controller_onnx,
    _disable_policy_target_limit_clip,
)


def test_bundle_removes_final_policy_target_limit_clip(tmp_path: Path) -> None:
    controller = tmp_path / BOOSTER_CONTROLLER_PATH
    controller.parent.mkdir(parents=True)
    controller.write_text(
        "def _write_policy_action(self, dof_targets):\n"
        + _POLICY_TARGET_LIMIT_CLIP_BLOCK
        + "        self.publish(dof_targets)\n",
        encoding="utf-8",
    )

    _disable_policy_target_limit_clip(tmp_path)

    source = controller.read_text(encoding="utf-8")
    assert "torch.clamp" not in source
    assert "torch.isfinite(dof_targets)" in source
    assert "joint_pos_limit_low" not in source
    assert "joint_pos_limit_high" not in source


def test_bundle_copies_validated_controller_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.onnx"
    source.write_bytes(b"metadata-bearing-onnx")

    class Contract:
        metadata_sha256 = "metadata-sha256"
        source_onnx_sha256 = "raw-source-sha256"

    monkeypatch.setattr(
        "scripts.deployment.build_t2_robot_bundle.load_t2_eqd_deploy_contract",
        lambda path: Contract(),
    )
    staging = tmp_path / "staging"

    metadata = _copy_controller_onnx(staging, source)

    bundled = staging / CONTROLLER_BUNDLE_PATH
    assert bundled.read_bytes() == source.read_bytes()
    assert metadata == {
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "contract_metadata_sha256": "metadata-sha256",
        "source_onnx_sha256": "raw-source-sha256",
    }
