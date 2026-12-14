#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build per-timestep offline AWR rewards from progress and outcome labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gr00t.data.offline_rl import build_offline_awr_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--progress-path")
    parser.add_argument("--outcomes-path")
    parser.add_argument("--report-path")
    parser.add_argument("--action-horizon", type=int, default=40)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Anchor sampling stride in frames (default: every valid timestep).",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--takeover-reward", type=float, default=-250.0)
    args = parser.parse_args()

    report = build_offline_awr_manifest(
        args.dataset_path,
        args.output_path,
        progress_path=args.progress_path,
        outcomes_path=args.outcomes_path,
        report_path=args.report_path,
        action_horizon=args.action_horizon,
        stride=args.stride,
        gamma=args.gamma,
        takeover_reward=args.takeover_reward,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
