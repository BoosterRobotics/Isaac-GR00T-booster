#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Build a reusable clean Booster T2 robot deployment bundle.

The booster source is exported from ``origin/sandbox/hjw/t2``; the current
checkout's uncommitted files are deliberately ignored. The resulting archive
contains the metadata-bearing controller ONNX, but no GR00T checkpoint or
TensorRT engine. Replace the controller ONNX input for later deployments.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


if __package__:
    from scripts.deployment.t2_eqd_deploy_contract import load_t2_eqd_deploy_contract
else:
    from t2_eqd_deploy_contract import load_t2_eqd_deploy_contract


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
DEFAULT_CONTROLLER_ONNX = REPO_ROOT / (
    "checkpoints/2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_"
    "exp13-5_s11_model_82400.t2-eqds-contract-v2.onnx"
)
CONTROLLER_BUNDLE_PATH = Path("models/controller.t2-eqds-contract-v2.onnx")
OVERLAY_FILES = (
    "scripts/deployment/t2_eqd_deploy_contract.py",
    "scripts/deployment/t2_eqd_native_trt.py",
    "scripts/deployment/t2_eqd_robot_launcher.py",
    "scripts/deployment/t2_gr00t_robot_bridge.py",
    "scripts/deployment/t2_policy_client.py",
    "scripts/deployment/t2_robot_requirements.txt",
    "scripts/t2_booster_contract.py",
    "scripts/t2_motion_command_adapter.py",
)
BOOSTER_CONTROLLER_PATH = "booster_deploy/controllers/booster_robot_controller.py"
_POLICY_TARGET_LIMIT_CLIP_BLOCK = """\
        dof_targets = torch.clamp(
            dof_targets,
            min=self.robot.joint_pos_limit_low.to(dof_targets.device),
            max=self.robot.joint_pos_limit_high.to(dof_targets.device),
        )
"""
_POLICY_TARGET_NO_CLIP_BLOCK = """\
        if tuple(dof_targets.shape) != (self.robot.num_joints,):
            raise ValueError(
                f"Expected {self.robot.num_joints} policy targets, got {tuple(dof_targets.shape)}"
            )
        if not bool(torch.isfinite(dof_targets).all().item()):
            raise ValueError("Policy target contains non-finite values")
"""


def _run_git(booster_root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(booster_root), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_overlay(staging_root: Path) -> None:
    for relative in OVERLAY_FILES:
        source = REPO_ROOT / relative
        target = staging_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _copy_controller_onnx(staging_root: Path, controller_onnx: Path) -> dict[str, str]:
    source = controller_onnx.expanduser().resolve()
    contract = load_t2_eqd_deploy_contract(source)
    target = staging_root / CONTROLLER_BUNDLE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return {
        "sha256": _sha256(target),
        "contract_metadata_sha256": contract.metadata_sha256,
        "source_onnx_sha256": contract.source_onnx_sha256,
    }


def _disable_policy_target_limit_clip(staging_root: Path) -> None:
    """Remove the real-robot q-target clamp while retaining finite checks."""

    target = staging_root / BOOSTER_CONTROLLER_PATH
    source = target.read_text(encoding="utf-8")
    occurrences = source.count(_POLICY_TARGET_LIMIT_CLIP_BLOCK)
    if occurrences != 1:
        raise RuntimeError(
            "Expected exactly one Booster policy target clamp, "
            f"found {occurrences} in {BOOSTER_CONTROLLER_PATH}"
        )
    target.write_text(
        source.replace(
            _POLICY_TARGET_LIMIT_CLIP_BLOCK,
            _POLICY_TARGET_NO_CLIP_BLOCK,
            1,
        ),
        encoding="utf-8",
    )


def _write_bundle_metadata(
    staging_root: Path,
    booster_root: Path,
    commit: str,
    controller_metadata: dict[str, str],
) -> None:
    models = staging_root / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "README.txt").write_text(
        "The metadata-bearing t2_eqds controller ONNX is included here.\n"
        "Replace controller.t2-eqds-contract-v2.onnx to deploy another controller.\n"
        "Do not copy a TensorRT .engine from another host.\n",
        encoding="utf-8",
    )
    deploy = staging_root / "T2_ROBOT_DEPLOYMENT.md"
    deploy.write_text(
        "# Packaged T2 deployment\n\n"
        f"Booster source: origin/sandbox/hjw/t2 @ {commit}\n\n"
        "This directory is self-contained on the robot. GR00T stays on the "
        "server; only the bridge and native TensorRT EQD task run here.\n\n"
        "Install robot-side Python dependencies:\n\n"
        "```bash\n"
        'cd "$BOOSTER_ROOT"\n'
        "python -m pip install -r scripts/deployment/t2_robot_requirements.txt\n"
        "```\n\n"
        "Preflight:\n\n"
        "```bash\n"
        'cd "$BOOSTER_ROOT"\n'
        "python scripts/deployment/t2_eqd_robot_launcher.py\n"
        "```\n\n"
        "Run preflight once to build and validate the device-local engine "
        "cache. Real run mode skips CUDA initialization in the parent because "
        "the Booster portal forks its inference process.\n\n"
        "Start the EQD task with `--run --allow-real-robot` only after the "
        "mechanical safety handoff:\n\n"
        "```bash\n"
        "python scripts/deployment/t2_eqd_robot_launcher.py \\\n"
        "  --run --allow-real-robot\n"
        "```\n\n"
        "In a second terminal, point the bridge at the server GR00T endpoint "
        "(`SERVER_IP`) and enable play only after the same handoff:\n\n"
        "```bash\n"
        "python scripts/deployment/t2_gr00t_robot_bridge.py \\\n"
        "  --policy-host SERVER_IP --allow-play\n"
        "```\n\n"
        "The included controller ONNX is "
        "`models/controller.t2-eqds-contract-v2.onnx`; replace that file for a "
        "new controller. The bridge publishes local "
        "50 Hz reference frames and never publishes `joint_ctrl`. It maintains "
        "a ten-frame look-ahead for the sandbox RT consumer and drops any chunk "
        "prefix that expired while the remote GR00T request was in flight.\n\n"
        "The packaged real-robot controller does not clamp final PD q targets "
        "to the MJCF joint limits. It still rejects malformed/non-finite target "
        "vectors. The EQD policy's normalized residual `[-10, 10]` clip remains "
        "unchanged.\n",
        encoding="utf-8",
    )
    files: dict[str, str] = {}
    for relative in (*OVERLAY_FILES, BOOSTER_CONTROLLER_PATH):
        files[relative] = _sha256(staging_root / relative)
    manifest = {
        "schema": "t2_booster_robot_bundle.v1",
        "booster_remote_ref": "origin/sandbox/hjw/t2",
        "booster_commit": commit,
        "source_checkout": "origin/sandbox/hjw/t2 (exported; checkout not included)",
        "controller_onnx": CONTROLLER_BUNDLE_PATH.as_posix(),
        "controller_onnx_sha256": controller_metadata["sha256"],
        "controller_contract_metadata_sha256": controller_metadata["contract_metadata_sha256"],
        "controller_source_onnx_sha256": controller_metadata["source_onnx_sha256"],
        "contains_controller_onnx": True,
        "contains_gr00t_checkpoint": False,
        "contains_tensorrt_engine": False,
        "policy_target_limit_clip": False,
        "raw_residual_action_clip": [-10.0, 10.0],
        "overlay_sha256": files,
    }
    (staging_root / "T2_ROBOT_BUNDLE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def build(
    booster_root: Path, output: Path, controller_onnx: Path = DEFAULT_CONTROLLER_ONNX
) -> Path:
    booster_root = booster_root.expanduser().resolve()
    if not booster_root.is_dir():
        raise FileNotFoundError(f"Booster checkout does not exist: {booster_root}")
    commit = _run_git(booster_root, "rev-parse", "origin/sandbox/hjw/t2").decode().strip()
    archive = _run_git(
        booster_root,
        "archive",
        "--format=tar",
        "--prefix=booster_deploy_t2/",
        "origin/sandbox/hjw/t2",
    )
    with tempfile.TemporaryDirectory(prefix="t2_robot_bundle_") as temporary:
        staging = Path(temporary) / "booster_deploy_t2"
        staging.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as source:
            source.extractall(staging, filter="data")
        extracted = staging / "booster_deploy_t2"
        _copy_overlay(extracted)
        controller_metadata = _copy_controller_onnx(extracted, controller_onnx)
        _disable_policy_target_limit_clip(extracted)
        _write_bundle_metadata(extracted, booster_root, commit, controller_metadata)
        output = output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, mode="w:gz") as bundle:
            bundle.add(extracted, arcname="booster_deploy_t2")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--booster-root", type=Path, default=DEFAULT_BOOSTER_ROOT)
    parser.add_argument(
        "--controller-onnx",
        type=Path,
        default=DEFAULT_CONTROLLER_ONNX,
        help="Metadata-bearing t2_eqds controller ONNX to include",
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "dist" / "t2_booster_robot_bundle.tar.gz"
    )
    args = parser.parse_args()
    output = build(args.booster_root, args.output, args.controller_onnx)
    print(output)


if __name__ == "__main__":
    main()
