# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
from pathlib import Path


SCRIPT = Path(__file__).parents[3] / "scripts" / "deployment" / "t2_eqd_robot_launcher.py"


def test_robot_launcher_is_syntax_valid() -> None:
    ast.parse(SCRIPT.read_text())


def test_robot_launcher_requires_explicit_real_run_acknowledgement() -> None:
    source = SCRIPT.read_text()
    assert "if args.run and not args.allow_real_robot:" in source
    assert 'task_cfg.policy.device = "cpu"' in source
    assert "_install_tensorrt_policy_patch()" in source


def test_robot_launcher_does_not_initialize_cuda_before_portal_fork() -> None:
    source = SCRIPT.read_text()
    run_guard = source.index("if not args.run:")
    preflight = source.index("_preflight(model_path, args.trt_benchmark_steps)", run_guard)
    early_return = source.index("return", preflight)
    portal = source.index("with BoosterRobotPortal", early_return)
    assert run_guard < preflight < early_return < portal
    assert source.count("_preflight(model_path, args.trt_benchmark_steps)") == 1


def test_robot_launcher_defaults_to_paths_inside_its_bundle() -> None:
    source = SCRIPT.read_text()
    assert "DEFAULT_BOOSTER_ROOT = BUNDLE_ROOT" in source
    assert 'BUNDLE_ROOT / "checkpoints" / (' in " ".join(source.split())
    assert "model_125800_motion_token.onnx" in source
