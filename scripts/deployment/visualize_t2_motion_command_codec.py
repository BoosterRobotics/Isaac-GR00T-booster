#!/usr/bin/env python3
"""Visualize one T2 motion-command -> token -> motion-command round trip."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOSTER_ROOT = Path("/home/ubuntu/projects/booster_deploy-hjw-t2-ufo")
sys.path.insert(0, str(BOOSTER_ROOT))
from booster_deploy.inference import NativeTensorRTSession  # noqa: E402


def _load_row(
    dataset_root: Path, episode_index: int, frame_index: int
) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    metadata_files = sorted((dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    for metadata_file in metadata_files:
        table = pq.read_table(
            metadata_file, columns=["episode_index", "data/chunk_index", "data/file_index"]
        )
        for row in table.to_pylist():
            if int(row["episode_index"]) != episode_index:
                continue
            path = (
                dataset_root
                / "data"
                / f"chunk-{int(row['data/chunk_index']):03d}"
                / f"file-{int(row['data/file_index']):03d}.parquet"
            )
            table = pq.read_table(
                path, columns=["telemetry.policy_motion_cmd", "telemetry.policy_robot_state"]
            )
            cmd = np.asarray(table["telemetry.policy_motion_cmd"].to_pylist(), dtype=np.float32)
            state = np.asarray(table["telemetry.policy_robot_state"].to_pylist(), dtype=np.float32)
            if not (0 <= frame_index < len(cmd)):
                raise IndexError(f"frame-index={frame_index} outside episode length {len(cmd)}")
            return cmd[frame_index], state[frame_index]
    raise ValueError(f"episode-index={episode_index} not found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, default=BOOSTER_ROOT / "data/t2_onboard_20260828_172308"
    )
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument(
        "--kin-decoder-onnx",
        type=Path,
        default=BOOSTER_ROOT
        / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_160000_kin_decoder.onnx",
    )
    parser.add_argument(
        "--controller-onnx",
        type=Path,
        default=BOOSTER_ROOT
        / "checkpoints/2026-08-19_21-35-53_t2_f10d1a1_seed-v1-v4-1hs_en-actuator_eqd-w-fsq_16kX8_exp13-8-2_model_125800_motion_token.onnx",
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/t2_motion_command_codec.png"))
    args = parser.parse_args()

    command, robot_state = _load_row(
        args.dataset_root.resolve(), args.episode_index, args.frame_index
    )
    controller = NativeTensorRTSession(
        str(args.controller_onnx.resolve()),
        input_shapes={"motion_cmd": (1, 680), "robot_state": (1, 990)},
        output_shapes={"output": (1, 31), "motion_token": (1, 64)},
    )
    kin = NativeTensorRTSession(
        str(args.kin_decoder_onnx.resolve()),
        input_shapes={"tokens_flat": (1, 64)},
        output_shapes={"output": (1, 680)},
    )
    try:
        _, token = controller.run(
            ["output", "motion_token"],
            {"motion_cmd": command[None], "robot_state": robot_state[None]},
        )
        (reconstructed,) = kin.run(["output"], {"tokens_flat": token})
    finally:
        controller.close()
        kin.close()

    reconstructed = np.asarray(reconstructed, dtype=np.float32).reshape(680)
    before = command.reshape(10, 68)
    after = reconstructed.reshape(10, 68)
    before_pos, after_pos = before[:, :31], after[:, :31]
    before_vel, after_vel = before[:, 31:62], after[:, 31:62]
    before_root, after_root = before[:, 62:68], after[:, 62:68]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(15, 11), constrained_layout=True)
    names = ["joint_pos", "joint_vel", "relative_root_6d"]
    for row, (name, lhs, rhs) in enumerate(
        (
            (names[0], before_pos, after_pos),
            (names[1], before_vel, after_vel),
            (names[2], before_root, after_root),
        )
    ):
        lo = min(float(lhs.min()), float(rhs.min()))
        hi = max(float(lhs.max()), float(rhs.max()))
        im0 = axes[row, 0].imshow(
            lhs.T, aspect="auto", origin="lower", vmin=lo, vmax=hi, cmap="coolwarm"
        )
        im1 = axes[row, 1].imshow(
            rhs.T, aspect="auto", origin="lower", vmin=lo, vmax=hi, cmap="coolwarm"
        )
        axes[row, 0].set_title(f"encoded input: {name}")
        axes[row, 1].set_title(f"decoded reconstruction: {name}")
        for col in range(2):
            axes[row, col].set_xlabel("future frame (10x)")
            axes[row, col].set_ylabel("dimension")
        fig.colorbar(im0, ax=axes[row, 0], fraction=0.046)
        fig.colorbar(im1, ax=axes[row, 1], fraction=0.046)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"T2 motion command codec | episode={args.episode_index} frame={args.frame_index}")
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    error = reconstructed - command
    print(
        {
            "output": str(args.output.resolve()),
            "token_l2": float(np.linalg.norm(token)),
            "motion_cmd_l2": float(np.linalg.norm(error)),
            "motion_cmd_max_abs": float(np.max(np.abs(error))),
        }
    )


if __name__ == "__main__":
    main()
