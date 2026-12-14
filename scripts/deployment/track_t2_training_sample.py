#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced GR00T tracking diagnostic for a T2 training parquet.

The parquet contains the exact state/action contract used for training, but
not the task text.  A fixed prompt is therefore used deliberately: this tool
measures the state-conditioned action contract and reports prompt-dependent
language sensitivity separately from controller/MJCF diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from t2_text_to_motion_web import _rotation_matrix_from_6d, _seed_everything  # noqa: E402


DEFAULT_MODEL = REPO_ROOT / "checkpoints/t2_t2m_400000/checkpoint-400000"
DEFAULT_PARQUET = REPO_ROOT / "demo_data/episode_000000.parquet"
GROUPS = {
    "motion_joint_pos": (0, 31),
    "motion_joint_vel": (31, 62),
    "motion_root_orientation_6d": (62, 68),
}


def _load_rows(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["observation.state", "action", "task_index"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    task_index = np.asarray(table["task_index"].to_numpy(), dtype=np.int64)
    if state.ndim != 2 or state.shape[1] != 105:
        raise ValueError(f"Expected observation.state [T,105], got {state.shape}")
    if action.ndim != 2 or action.shape[1] != 68:
        raise ValueError(f"Expected action [T,68], got {action.shape}")
    if len(state) != len(action) or len(task_index) != len(state):
        raise ValueError("state/action/task_index lengths differ")
    return state, action, task_index


def _observation(policy: Any, state_row: np.ndarray, prompt: str) -> dict[str, dict[str, Any]]:
    state_cfg = policy.modality_configs["state"]
    language_cfg = policy.modality_configs["language"]
    values = {
        "projected_gravity": state_row[0:3],
        "base_ang_vel": state_row[3:6],
        "joint_pos": state_row[6:37],
        "joint_vel": state_row[37:68],
        "last_action": state_row[68:99],
        "root_orientation_6d": state_row[99:105],
    }
    observation: dict[str, dict[str, Any]] = {"state": {}, "language": {}}
    state_horizon = len(state_cfg.delta_indices)
    for key in state_cfg.modality_keys:
        value = np.asarray(values[key], dtype=np.float32)
        observation["state"][key] = np.broadcast_to(value, (1, state_horizon, value.size)).copy()
    language_horizon = len(language_cfg.delta_indices)
    for key in language_cfg.modality_keys:
        observation["language"][key] = [[prompt] * language_horizon]
    policy.check_observation(observation)
    return observation


def _metrics(pred: dict[str, Any], reference: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, (start, end) in GROUPS.items():
        values = np.asarray(pred[key], dtype=np.float32)
        if values.ndim == 3:
            values = values[0]
        target = reference[:, start:end]
        error = values[: len(target)] - target
        abs_error = np.abs(error)
        result[key] = {
            "mae": float(abs_error.mean()),
            "p95_abs": float(np.percentile(abs_error, 95)),
            "max_abs": float(abs_error.max()),
            "first_frame_mae": float(abs_error[0].mean()),
        }
    predicted_root = _rotation_matrix_from_6d(
        np.asarray(pred["motion_root_orientation_6d"], dtype=np.float32)[0, : len(reference)]
    )
    reference_root = _rotation_matrix_from_6d(reference[:, 62:68])
    relative = np.matmul(predicted_root.swapaxes(-1, -2), reference_root)
    angle_deg = np.degrees(
        np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0))
    )
    result["motion_root_orientation_6d"].update(
        {
            "mean_angle_deg": float(angle_deg.mean()),
            "p95_angle_deg": float(np.percentile(angle_deg, 95)),
            "max_angle_deg": float(angle_deg.max()),
        }
    )
    return result


def run(
    model_path: Path,
    parquet_path: Path,
    prompt: str,
    starts: list[int],
    denoising_steps: int,
    clip: bool,
    seed: int,
) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import gr00t

    gr00t._patch_hf_local_first()
    gr00t._patch_mistral()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    state, action, task_index = _load_rows(parquet_path)
    policy = Gr00tPolicy(
        embodiment_tag="booster_t2_motion_command",
        model_path=str(model_path),
        device="cuda",
        strict=True,
    )
    policy.processor.state_action_processor.clip_action_decode = clip
    policy.model.action_head.num_inference_timesteps = int(denoising_steps)
    rows: list[dict[str, Any]] = []
    for start in starts:
        if start < 0 or start >= len(state):
            raise ValueError(f"start {start} outside parquet with {len(state)} rows")
        horizon = min(40, len(action) - start)
        _seed_everything(seed)
        prediction, _ = policy.get_action(_observation(policy, state[start], prompt))
        prediction = {key: np.asarray(value, dtype=np.float32) for key, value in prediction.items()}
        reference = action[start : start + horizon]
        metrics = _metrics(prediction, reference)
        physical_action = np.concatenate(
            [prediction[key][0, :horizon].reshape(horizon, -1) for key in GROUPS], axis=1
        )
        rows.append(
            {
                "start": int(start),
                "task_index": int(task_index[start]),
                "reference_horizon": int(horizon),
                "metrics": metrics,
                "physical_action_min": float(physical_action.min()),
                "physical_action_max": float(physical_action.max()),
            }
        )
    return {
        "model": str(model_path.resolve()),
        "parquet": str(parquet_path.resolve()),
        "prompt": prompt,
        "clip_action_decode": bool(clip),
        "denoising_steps": int(denoising_steps),
        "seed": int(seed),
        "frames": int(len(state)),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--prompt", default="walk forward")
    parser.add_argument("--starts", default="0,100,300,500")
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    starts = [int(value) for value in args.starts.split(",") if value.strip()]
    result = run(
        args.model,
        args.parquet,
        args.prompt,
        starts,
        args.denoising_steps,
        clip=not args.no_clip,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
