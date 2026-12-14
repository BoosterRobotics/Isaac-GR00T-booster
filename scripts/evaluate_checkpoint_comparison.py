#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Compare GR00T checkpoints with deterministic open-loop action metrics."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from dataclasses import dataclass
import gc
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


DEPLOYMENT_DIR = Path(__file__).resolve().parent / "deployment"
sys.path.insert(0, str(DEPLOYMENT_DIR))

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader  # noqa: E402
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402
from standalone_inference_script import (  # noqa: E402
    prepare_observation_data,
    run_single_trajectory,
    set_seed,
)


@dataclass
class ErrorTotals:
    squared_error: float = 0.0
    absolute_error: float = 0.0
    count: int = 0

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        error = prediction.astype(np.float64) - target.astype(np.float64)
        self.squared_error += float(np.square(error).sum())
        self.absolute_error += float(np.abs(error).sum())
        self.count += int(error.size)

    def metrics(self) -> dict[str, float | int]:
        if self.count == 0:
            raise ValueError("Cannot compute metrics without samples")
        mse = self.squared_error / self.count
        return {
            "count": self.count,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": self.absolute_error / self.count,
        }


def parse_named_path(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError(f"Expected LABEL=PATH, got: {value}")
    return label, Path(raw_path).expanduser().resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        type=parse_named_path,
        metavar="LABEL=PATH",
        help="Checkpoint to evaluate. Repeat for multiple checkpoints.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        type=parse_named_path,
        metavar="LABEL=PATH",
        help="LeRobot dataset to evaluate. Repeat for multiple datasets.",
    )
    parser.add_argument("--traj-ids", nargs="+", type=int, default=[0, 1, 2])
    trajectory_selection = parser.add_mutually_exclusive_group()
    trajectory_selection.add_argument(
        "--all-trajectories",
        action="store_true",
        help="Evaluate every episode in each dataset and ignore --traj-ids.",
    )
    trajectory_selection.add_argument(
        "--trajectory-sample-size",
        type=int,
        help="Randomly select this many episodes from each dataset using --seed.",
    )
    parser.add_argument(
        "--trajectory-shard-count",
        type=int,
        default=1,
        help="Split the selected episodes into this many deterministic disjoint shards.",
    )
    parser.add_argument(
        "--trajectory-shard-index",
        type=int,
        default=0,
        help="Evaluate this zero-based trajectory shard.",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--all-steps",
        action="store_true",
        help="Evaluate every frame in each selected episode and ignore --steps.",
    )
    parser.add_argument("--execution-horizon", type=int, default=16)
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=1,
        help="Batch independent episode observations; CUDA OOM automatically halves this value.",
    )
    parser.add_argument(
        "--data-prep-workers",
        type=int,
        default=8,
        help="CPU threads used to prepare observations for each inference process.",
    )
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--embodiment-tag", default="UNITREE_G1_SONIC")
    parser.add_argument("--plot-dataset", help="Dataset label used for the comparison plot.")
    parser.add_argument("--plot-traj-id", type=int, help="Episode used for the comparison plot.")
    parser.add_argument("--plot-action-key", default="motion_token")
    parser.add_argument(
        "--plot-dim",
        type=int,
        help="Dimension within --plot-action-key. Defaults to the highest-variance dimension.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Log progress every N evaluated episodes. Set to 0 to disable progress logs.",
    )
    parser.add_argument(
        "--verbose-inference",
        action="store_true",
        help="Keep per-inference INFO logs from the trajectory runner.",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Write machine-readable progress updates for an external task monitor.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def validate_named_paths(entries: list[tuple[str, Path]], kind: str) -> None:
    labels = [label for label, _ in entries]
    if len(labels) != len(set(labels)):
        raise ValueError(f"Duplicate {kind} labels are not allowed: {labels}")
    for label, path in entries:
        if not path.is_dir():
            raise FileNotFoundError(f"{kind.capitalize()} '{label}' does not exist: {path}")


def select_trajectory_ids(
    total_trajectories: int,
    *,
    all_trajectories: bool,
    sample_size: int | None,
    traj_ids: list[int],
    seed: int,
) -> list[int]:
    if all_trajectories:
        return list(range(total_trajectories))
    if sample_size is None:
        return list(traj_ids)
    if sample_size <= 0:
        raise ValueError("--trajectory-sample-size must be positive")
    if sample_size > total_trajectories:
        raise ValueError(
            f"Cannot sample {sample_size} episodes from a dataset with "
            f"{total_trajectories} episodes"
        )
    generator = np.random.default_rng(seed)
    selected = generator.choice(total_trajectories, size=sample_size, replace=False)
    return sorted(int(trajectory_id) for trajectory_id in selected)


def shard_trajectory_ids(
    trajectory_ids: list[int], *, shard_count: int, shard_index: int
) -> list[int]:
    if shard_count <= 0:
        raise ValueError("--trajectory-shard-count must be positive")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"--trajectory-shard-index must be in [0, {shard_count}), got {shard_index}"
        )
    return trajectory_ids[shard_index::shard_count]


def modality_signature(modality_configs) -> dict[str, dict[str, list]]:
    signature = {}
    for modality, config in modality_configs.items():
        signature[modality] = {
            "keys": list(config.modality_keys),
            "delta_indices": list(config.delta_indices),
        }
    return signature


def extract_ground_truth(traj, action_keys: list[str], steps: int):
    arrays = {}
    slices = {}
    offset = 0
    for key in action_keys:
        values = np.vstack([np.atleast_1d(value) for value in traj[f"action.{key}"]])[:steps]
        arrays[key] = values
        slices[key] = slice(offset, offset + values.shape[1])
        offset += values.shape[1]
    return np.concatenate([arrays[key] for key in action_keys], axis=1), arrays, slices


def resolve_action_dimension_names(
    dataset_path: Path,
    action_keys: list[str],
    action_widths: dict[str, int],
) -> dict[str, list[str]]:
    fallback = {
        key: [f"{key}.{dimension}" for dimension in range(action_widths[key])]
        for key in action_keys
    }
    info_path = dataset_path / "meta" / "info.json"
    modality_path = dataset_path / "meta" / "modality.json"
    try:
        info = json.loads(info_path.read_text())
        modality = json.loads(modality_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError) as error:
        logging.warning("Could not load action dimension names from %s: %s", dataset_path, error)
        return fallback

    resolved = {}
    for key in action_keys:
        width = action_widths[key]
        specification = modality.get("action", {}).get(key, {})
        original_key = specification.get("original_key")
        feature = info.get("features", {}).get(original_key, {})
        raw_names = feature.get("names")
        start = specification.get("start", 0)
        end = specification.get("end", start + width)
        if not isinstance(raw_names, list) or end - start != width or end > len(raw_names):
            resolved[key] = fallback[key]
            continue

        names = []
        for dimension, raw_name in enumerate(raw_names[start:end]):
            raw_name = str(raw_name)
            if raw_name.startswith(f"{key}."):
                names.append(raw_name)
            elif raw_name:
                names.append(f"{key}.{raw_name}")
            else:
                names.append(f"{key}.{dimension}")
        resolved[key] = names
    return resolved


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_progress(
    path: Path | None,
    *,
    model: str,
    dataset: str,
    completed: int,
    total: int,
) -> None:
    if path is None:
        return
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "model": model,
                "dataset": dataset,
                "completed": completed,
                "total": total,
            }
        )
    )
    temporary_path.replace(path)


def concatenate_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    if not observations:
        raise ValueError("Cannot concatenate an empty observation batch")

    combined = {}
    for modality, modality_values in observations[0].items():
        combined[modality] = {}
        for key, first_value in modality_values.items():
            values = [observation[modality][key] for observation in observations]
            if isinstance(first_value, np.ndarray):
                combined[modality][key] = np.concatenate(values, axis=0)
            elif isinstance(first_value, list):
                combined[modality][key] = [item for value in values for item in value]
            else:
                raise TypeError(
                    f"Unsupported observation value for {modality}.{key}: {type(first_value)}"
                )
    return combined


def infer_observation_batch(
    policy,
    observations: list[dict[str, Any]],
    action_keys: list[str],
    preferred_batch_size: int,
) -> tuple[list[dict[str, np.ndarray]], list[float], int]:
    actions_by_observation = []
    inference_times = []
    cursor = 0
    effective_batch_size = preferred_batch_size

    while cursor < len(observations):
        batch_size = min(effective_batch_size, len(observations) - cursor)
        batch_observation = concatenate_observations(observations[cursor : cursor + batch_size])
        try:
            inference_start = time.perf_counter()
            action_batch, _ = policy.get_action(batch_observation)
            inference_seconds = time.perf_counter() - inference_start
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or batch_size == 1:
                raise
            effective_batch_size = max(1, batch_size // 2)
            logging.warning(
                "CUDA OOM at inference batch %d; retrying with batch %d",
                batch_size,
                effective_batch_size,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        for batch_index in range(batch_size):
            actions_by_observation.append(
                {key: action_batch[key][batch_index] for key in action_keys}
            )
            inference_times.append(inference_seconds)
        cursor += batch_size

    return actions_by_observation, inference_times, effective_batch_size


def run_trajectory_batch(
    policy,
    loader: LeRobotEpisodeLoader,
    trajectory_ids: list[int],
    embodiment_tag: EmbodimentTag,
    *,
    steps: int,
    execution_horizon: int,
    preferred_batch_size: int,
    data_prep_workers: int,
) -> tuple[list[tuple], int]:
    state_keys = loader.modality_configs["state"].modality_keys
    action_keys = loader.modality_configs["action"].modality_keys
    modality_configs = deepcopy(loader.modality_configs)
    modality_configs.pop("action")

    def load_episode(trajectory_id: int) -> dict:
        load_start = time.perf_counter()
        trajectory = loader[trajectory_id]
        load_seconds = time.perf_counter() - load_start
        actual_steps = min(steps, len(trajectory))
        if actual_steps <= 0:
            raise ValueError(f"Episode {trajectory_id} has no evaluable frames")
        return {
            "trajectory_id": trajectory_id,
            "trajectory": trajectory,
            "actual_steps": actual_steps,
            "step_counts": list(range(0, actual_steps, execution_horizon)),
            "predictions": [],
            "inference_times": [],
            "load_seconds": load_seconds,
        }

    effective_batch_size = preferred_batch_size
    with ThreadPoolExecutor(max_workers=min(len(trajectory_ids), data_prep_workers)) as executor:
        language_keys = loader.modality_configs["language"].modality_keys
        if any(key in {"task", "sub_task"} for key in language_keys):
            episodes = [load_episode(trajectory_id) for trajectory_id in trajectory_ids]
        else:
            episodes = list(executor.map(load_episode, trajectory_ids))
        max_inference_steps = max(len(episode["step_counts"]) for episode in episodes)
        for inference_step in range(max_inference_steps):
            active_episodes = [
                episode for episode in episodes if inference_step < len(episode["step_counts"])
            ]
            futures = [
                executor.submit(
                    prepare_observation_data,
                    episode["trajectory"],
                    episode["step_counts"][inference_step],
                    modality_configs,
                    embodiment_tag,
                    loader,
                    allow_padding=True,
                )
                for episode in active_episodes
            ]
            observations = [future.result() for future in futures]
            actions, inference_times, effective_batch_size = infer_observation_batch(
                policy,
                observations,
                action_keys,
                effective_batch_size,
            )

            for episode, action, inference_seconds in zip(
                active_episodes, actions, inference_times, strict=True
            ):
                for horizon_step in range(execution_horizon):
                    episode["predictions"].append(
                        np.concatenate(
                            [np.atleast_1d(action[key][horizon_step]) for key in action_keys]
                        )
                    )
                if inference_step >= 1:
                    episode["inference_times"].append(inference_seconds)

    results = []
    for episode in episodes:
        prediction = np.asarray(episode["predictions"], dtype=np.float32)[: episode["actual_steps"]]
        timing = {
            "episode_load_time": episode["load_seconds"],
            "data_prep_times": [],
            "inference_times": episode["inference_times"],
        }
        results.append(
            (
                state_keys,
                action_keys,
                prediction,
                episode["trajectory"],
                episode["actual_steps"],
                timing,
                np.empty(0, dtype=np.float32),
            )
        )
    return results, effective_batch_size


def iter_trajectory_results(
    policy,
    loader: LeRobotEpisodeLoader,
    trajectory_ids: range | list[int],
    embodiment_tag: EmbodimentTag,
    *,
    steps: int,
    execution_horizon: int,
    inference_batch_size: int,
    data_prep_workers: int,
    verbose_inference: bool,
) -> Iterator[tuple[int, tuple, int]]:
    effective_batch_size = inference_batch_size
    root_logger = logging.getLogger()
    for batch_start in range(0, len(trajectory_ids), inference_batch_size):
        batch_ids = list(trajectory_ids[batch_start : batch_start + inference_batch_size])
        previous_log_level = root_logger.level
        if not verbose_inference:
            root_logger.setLevel(logging.WARNING)
        try:
            if inference_batch_size == 1:
                results = [
                    run_single_trajectory(
                        policy,
                        loader,
                        batch_ids[0],
                        embodiment_tag,
                        steps=steps,
                        execution_horizon=execution_horizon,
                        skip_timing_steps=1,
                        allow_padding=True,
                    )
                ]
            else:
                results, effective_batch_size = run_trajectory_batch(
                    policy,
                    loader,
                    batch_ids,
                    embodiment_tag,
                    steps=steps,
                    execution_horizon=execution_horizon,
                    preferred_batch_size=effective_batch_size,
                    data_prep_workers=data_prep_workers,
                )
        finally:
            root_logger.setLevel(previous_log_level)
        for batch_offset, result in enumerate(results):
            yield batch_start + batch_offset + 1, result, effective_batch_size


def make_comparison_plot(
    output_dir: Path,
    dataset_label: str,
    traj_id: int,
    action_key: str,
    requested_dim: int | None,
    fps: float,
    execution_horizon: int,
    ground_truth: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict[str, str | int]:
    if requested_dim is None:
        plot_dim = int(np.argmax(np.std(ground_truth, axis=0)))
    else:
        plot_dim = requested_dim
    if plot_dim < 0 or plot_dim >= ground_truth.shape[1]:
        raise IndexError(
            f"Plot dimension {plot_dim} is outside action.{action_key} "
            f"with width {ground_truth.shape[1]}"
        )

    steps = np.arange(len(ground_truth))
    seconds = steps / fps
    gt_values = ground_truth[:, plot_dim]

    figure, (axis_value, axis_error) = plt.subplots(
        2,
        1,
        figsize=(12, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    axis_value.plot(seconds, gt_values, color="#171717", linewidth=2.2, label="Ground truth")

    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    csv_rows = []
    for model_index, (model_label, prediction) in enumerate(predictions.items()):
        pred_values = prediction[:, plot_dim]
        color = colors[model_index % len(colors)]
        axis_value.plot(seconds, pred_values, color=color, linewidth=1.5, label=model_label)
        axis_error.plot(
            seconds,
            np.abs(pred_values - gt_values),
            color=color,
            linewidth=1.3,
            label=model_label,
        )

    for step in range(0, len(ground_truth), execution_horizon):
        x_value = step / fps
        axis_value.axvline(x_value, color="#B8B8B8", linewidth=0.6, alpha=0.5)
        axis_error.axvline(x_value, color="#B8B8B8", linewidth=0.6, alpha=0.5)

    axis_value.set_title(
        f"{dataset_label}, episode {traj_id}: action.{action_key}[{plot_dim}]",
        fontsize=13,
    )
    axis_value.set_ylabel("Action value")
    axis_value.grid(True, alpha=0.2)
    axis_value.legend(ncol=3)
    axis_error.set_xlabel("Time (s)")
    axis_error.set_ylabel("Absolute error")
    axis_error.grid(True, alpha=0.2)
    axis_error.legend(ncol=2)
    figure.tight_layout()

    plot_path = output_dir / "trajectory_comparison.png"
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)

    for index, second in enumerate(seconds):
        row = {
            "step": index,
            "time_seconds": float(second),
            "ground_truth": float(gt_values[index]),
        }
        for model_label, prediction in predictions.items():
            pred_value = float(prediction[index, plot_dim])
            row[f"prediction_{model_label}"] = pred_value
            row[f"absolute_error_{model_label}"] = abs(pred_value - float(gt_values[index]))
        csv_rows.append(row)

    plot_csv_path = output_dir / "trajectory_comparison.csv"
    write_csv(plot_csv_path, csv_rows, list(csv_rows[0]))
    return {
        "dataset": dataset_label,
        "episode": traj_id,
        "action_key": action_key,
        "action_dimension": plot_dim,
        "plot": str(plot_path),
        "csv": str(plot_csv_path),
    }


def main() -> None:
    args = parse_args()
    validate_named_paths(args.model, "model")
    validate_named_paths(args.dataset, "dataset")
    if (
        (not args.all_steps and args.steps <= 0)
        or args.execution_horizon <= 0
        or args.denoising_steps <= 0
        or args.inference_batch_size <= 0
        or args.data_prep_workers <= 0
    ):
        raise ValueError(
            "Steps, execution horizon, denoising steps, inference batch size, and data prep "
            "workers must be positive"
        )
    if args.trajectory_shard_count <= 0:
        raise ValueError("--trajectory-shard-count must be positive")
    if (
        args.trajectory_shard_index < 0
        or args.trajectory_shard_index >= args.trajectory_shard_count
    ):
        raise ValueError(
            "--trajectory-shard-index must be in "
            f"[0, {args.trajectory_shard_count}), got {args.trajectory_shard_index}"
        )

    dataset_labels = [label for label, _ in args.dataset]
    plot_dataset = args.plot_dataset or dataset_labels[0]
    if plot_dataset not in dataset_labels:
        raise ValueError(f"Unknown --plot-dataset '{plot_dataset}'; choose from {dataset_labels}")
    plot_traj_id = args.plot_traj_id
    if plot_traj_id is None and not args.all_trajectories and args.trajectory_sample_size is None:
        plot_traj_id = args.traj_ids[0]
    if (
        not args.all_trajectories
        and args.trajectory_sample_size is None
        and plot_traj_id is not None
        and plot_traj_id not in args.traj_ids
    ):
        raise ValueError("--plot-traj-id must also be included in --traj-ids")
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    if args.trajectory_sample_size is not None and args.trajectory_sample_size <= 0:
        raise ValueError("--trajectory-sample-size must be positive")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(output_dir / "evaluation.log"),
            logging.StreamHandler(),
        ],
    )

    embodiment_tag = EmbodimentTag.resolve(args.embodiment_tag)
    overall_totals = {label: ErrorTotals() for label, _ in args.model}
    dataset_totals = {}
    key_totals = {}
    dimension_totals = {}
    horizon_totals = {}
    episode_rows = []
    episode_field_rows = []
    model_runtime = {}
    reference_signature = None
    dataset_dimension_names = {}
    dataset_fps = {}
    plot_ground_truth = None
    plot_predictions = {}
    plot_fps = None
    trajectory_selection = {}

    for model_label, model_path in args.model:
        logging.info("Loading model '%s' from %s", model_label, model_path)
        set_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        policy = Gr00tPolicy(
            embodiment_tag=embodiment_tag,
            model_path=str(model_path),
            device=args.device,
        )
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
        model_load_seconds = time.perf_counter() - load_start
        model_effective_batch_size = args.inference_batch_size
        logging.info("Requested inference batch size: %d", args.inference_batch_size)

        signature = modality_signature(policy.get_modality_config())
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            raise ValueError(
                f"Checkpoint '{model_label}' has a different modality contract; "
                "the checkpoints cannot be compared on identical inputs."
            )

        model_inference_times = []
        for dataset_label, dataset_path in args.dataset:
            logging.info("Evaluating '%s' on dataset '%s'", model_label, dataset_label)
            loader = LeRobotEpisodeLoader(
                dataset_path=dataset_path,
                modality_configs=policy.get_modality_config(),
            )
            selected_trajectory_ids = select_trajectory_ids(
                len(loader),
                all_trajectories=args.all_trajectories,
                sample_size=args.trajectory_sample_size,
                traj_ids=args.traj_ids,
                seed=args.seed,
            )
            trajectory_ids = shard_trajectory_ids(
                selected_trajectory_ids,
                shard_count=args.trajectory_shard_count,
                shard_index=args.trajectory_shard_index,
            )
            trajectory_count = len(trajectory_ids)
            if trajectory_count == 0:
                raise ValueError(f"No episodes selected for dataset '{dataset_label}'")
            selection_record = {
                "mode": (
                    "all"
                    if args.all_trajectories
                    else "random_sample"
                    if args.trajectory_sample_size is not None
                    else "explicit"
                ),
                "count": trajectory_count,
                "selected_count": len(selected_trajectory_ids),
                "seed": args.seed if args.trajectory_sample_size is not None else None,
                "shard_count": args.trajectory_shard_count,
                "shard_index": args.trajectory_shard_index,
                "ids": trajectory_ids,
            }
            previous_selection = trajectory_selection.setdefault(dataset_label, selection_record)
            if previous_selection != selection_record:
                raise ValueError(f"Trajectory selection changed for dataset '{dataset_label}'")
            logging.info(
                "Selected shard %d/%d with %d/%d episodes for '%s' (%s, seed=%s)",
                args.trajectory_shard_index,
                args.trajectory_shard_count,
                trajectory_count,
                len(loader),
                dataset_label,
                selection_record["mode"],
                selection_record["seed"],
            )
            if dataset_label == plot_dataset:
                if plot_traj_id is None:
                    plot_traj_id = trajectory_ids[0]
                elif plot_traj_id not in trajectory_ids:
                    raise ValueError(
                        f"--plot-traj-id {plot_traj_id} is not in the selected episodes "
                        f"for dataset '{dataset_label}'"
                    )
            requested_steps = sys.maxsize if args.all_steps else args.steps
            write_progress(
                args.progress_file,
                model=model_label,
                dataset=dataset_label,
                completed=0,
                total=trajectory_count,
            )
            for trajectory_index, result, effective_batch_size in iter_trajectory_results(
                policy,
                loader,
                trajectory_ids,
                embodiment_tag,
                steps=requested_steps,
                execution_horizon=args.execution_horizon,
                inference_batch_size=args.inference_batch_size,
                data_prep_workers=args.data_prep_workers,
                verbose_inference=args.verbose_inference,
            ):
                model_effective_batch_size = min(model_effective_batch_size, effective_batch_size)
                traj_id = trajectory_ids[trajectory_index - 1]
                if traj_id < 0 or traj_id >= len(loader):
                    raise IndexError(
                        f"Episode {traj_id} is invalid for '{dataset_label}' "
                        f"with {len(loader)} episodes"
                    )
                (
                    _state_keys,
                    action_keys,
                    prediction,
                    traj,
                    actual_steps,
                    timing,
                    _obs,
                ) = result
                prediction = prediction[:actual_steps]
                ground_truth, ground_truth_by_key, action_slices = extract_ground_truth(
                    traj, action_keys, actual_steps
                )
                if prediction.shape != ground_truth.shape:
                    raise ValueError(
                        f"Shape mismatch for {model_label}/{dataset_label}/episode {traj_id}: "
                        f"prediction={prediction.shape}, ground_truth={ground_truth.shape}"
                    )

                episode_total = ErrorTotals()
                episode_total.update(prediction, ground_truth)
                overall_totals[model_label].update(prediction, ground_truth)
                dataset_totals.setdefault((model_label, dataset_label), ErrorTotals()).update(
                    prediction, ground_truth
                )
                action_widths = {
                    action_key: ground_truth_by_key[action_key].shape[1]
                    for action_key in action_keys
                }
                if dataset_label not in dataset_dimension_names:
                    dataset_dimension_names[dataset_label] = resolve_action_dimension_names(
                        dataset_path, action_keys, action_widths
                    )
                for action_key, width in action_widths.items():
                    if len(dataset_dimension_names[dataset_label][action_key]) != width:
                        raise ValueError(
                            f"Action width changed for '{dataset_label}/action.{action_key}'"
                        )
                candidate_fps = float(loader.fps)
                if dataset_label not in dataset_fps:
                    dataset_fps[dataset_label] = candidate_fps
                elif dataset_fps[dataset_label] != candidate_fps:
                    raise ValueError(f"FPS changed while evaluating dataset '{dataset_label}'")

                for action_key, action_slice in action_slices.items():
                    predicted_field = prediction[:, action_slice]
                    target_field = ground_truth_by_key[action_key]
                    key_totals.setdefault(
                        (model_label, dataset_label, action_key), ErrorTotals()
                    ).update(predicted_field, target_field)
                    episode_field_total = ErrorTotals()
                    episode_field_total.update(predicted_field, target_field)
                    episode_field_rows.append(
                        {
                            "model": model_label,
                            "dataset": dataset_label,
                            "episode": traj_id,
                            "action_key": action_key,
                            "frames": actual_steps,
                            "dimensions": target_field.shape[1],
                            **episode_field_total.metrics(),
                        }
                    )
                    for dimension in range(target_field.shape[1]):
                        dimension_totals.setdefault(
                            (model_label, dataset_label, action_key, dimension), ErrorTotals()
                        ).update(predicted_field[:, dimension], target_field[:, dimension])
                    for horizon_step in range(min(args.execution_horizon, actual_steps)):
                        horizon_totals.setdefault(
                            (model_label, dataset_label, action_key, horizon_step), ErrorTotals()
                        ).update(
                            predicted_field[horizon_step :: args.execution_horizon],
                            target_field[horizon_step :: args.execution_horizon],
                        )

                inference_times = timing["inference_times"]
                model_inference_times.extend(inference_times)
                episode_rows.append(
                    {
                        "model": model_label,
                        "dataset": dataset_label,
                        "episode": traj_id,
                        "frames": actual_steps,
                        "action_dimensions": ground_truth.shape[1],
                        **episode_total.metrics(),
                        "mean_inference_seconds": float(np.mean(inference_times))
                        if inference_times
                        else "",
                    }
                )

                if dataset_label == plot_dataset and traj_id == plot_traj_id:
                    if args.plot_action_key not in action_slices:
                        raise KeyError(
                            f"action.{args.plot_action_key} is unavailable; choose from {action_keys}"
                        )
                    action_slice = action_slices[args.plot_action_key]
                    candidate_gt = ground_truth_by_key[args.plot_action_key]
                    if plot_ground_truth is None:
                        plot_ground_truth = candidate_gt
                        plot_fps = float(loader.fps)
                    elif not np.array_equal(plot_ground_truth, candidate_gt):
                        raise ValueError("Ground truth changed between checkpoint evaluations")
                    plot_predictions[model_label] = prediction[:, action_slice]

                if args.progress_every and (
                    trajectory_index % args.progress_every == 0
                    or trajectory_index == trajectory_count
                ):
                    write_progress(
                        args.progress_file,
                        model=model_label,
                        dataset=dataset_label,
                        completed=trajectory_index,
                        total=trajectory_count,
                    )
                    logging.info(
                        "%s/%s: evaluated %d/%d episodes",
                        model_label,
                        dataset_label,
                        trajectory_index,
                        trajectory_count,
                    )

        peak_memory_gib = (
            torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        )
        model_runtime[model_label] = {
            "load_seconds": model_load_seconds,
            "mean_inference_seconds": float(np.mean(model_inference_times)),
            "p90_inference_seconds": float(np.percentile(model_inference_times, 90)),
            "peak_process_cuda_memory_gib": peak_memory_gib,
            "requested_inference_batch_size": args.inference_batch_size,
            "effective_inference_batch_size": model_effective_batch_size,
        }
        del policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate_rows = []
    for model_label, totals in overall_totals.items():
        aggregate_rows.append(
            {"model": model_label, "dataset": "ALL", "action_key": "ALL", **totals.metrics()}
        )
    for (model_label, dataset_label), totals in dataset_totals.items():
        aggregate_rows.append(
            {
                "model": model_label,
                "dataset": dataset_label,
                "action_key": "ALL",
                **totals.metrics(),
            }
        )
    for (model_label, dataset_label, action_key), totals in key_totals.items():
        aggregate_rows.append(
            {
                "model": model_label,
                "dataset": dataset_label,
                "action_key": action_key,
                **totals.metrics(),
            }
        )

    dimension_rows = []
    for (model_label, dataset_label, action_key, dimension), totals in dimension_totals.items():
        dimension_rows.append(
            {
                "model": model_label,
                "dataset": dataset_label,
                "action_key": action_key,
                "dimension": dimension,
                "dimension_name": dataset_dimension_names[dataset_label][action_key][dimension],
                **totals.metrics(),
            }
        )

    horizon_rows = []
    for (model_label, dataset_label, action_key, horizon_step), totals in horizon_totals.items():
        horizon_rows.append(
            {
                "model": model_label,
                "dataset": dataset_label,
                "action_key": action_key,
                "horizon_step": horizon_step,
                "time_offset_seconds": horizon_step / dataset_fps[dataset_label],
                **totals.metrics(),
            }
        )

    aggregate_csv = output_dir / "aggregate_metrics.csv"
    episode_csv = output_dir / "episode_metrics.csv"
    episode_field_csv = output_dir / "episode_field_metrics.csv"
    dimension_csv = output_dir / "dimension_metrics.csv"
    horizon_csv = output_dir / "horizon_metrics.csv"
    write_csv(
        aggregate_csv,
        aggregate_rows,
        ["model", "dataset", "action_key", "count", "mse", "rmse", "mae"],
    )
    write_csv(
        episode_csv,
        episode_rows,
        [
            "model",
            "dataset",
            "episode",
            "frames",
            "action_dimensions",
            "count",
            "mse",
            "rmse",
            "mae",
            "mean_inference_seconds",
        ],
    )
    write_csv(
        episode_field_csv,
        episode_field_rows,
        [
            "model",
            "dataset",
            "episode",
            "action_key",
            "frames",
            "dimensions",
            "count",
            "mse",
            "rmse",
            "mae",
        ],
    )
    write_csv(
        dimension_csv,
        dimension_rows,
        [
            "model",
            "dataset",
            "action_key",
            "dimension",
            "dimension_name",
            "count",
            "mse",
            "rmse",
            "mae",
        ],
    )
    write_csv(
        horizon_csv,
        horizon_rows,
        [
            "model",
            "dataset",
            "action_key",
            "horizon_step",
            "time_offset_seconds",
            "count",
            "mse",
            "rmse",
            "mae",
        ],
    )

    if plot_ground_truth is None or plot_fps is None or len(plot_predictions) != len(args.model):
        raise RuntimeError("Plot episode was not evaluated for every checkpoint")
    plot_info = make_comparison_plot(
        output_dir=output_dir,
        dataset_label=plot_dataset,
        traj_id=plot_traj_id,
        action_key=args.plot_action_key,
        requested_dim=args.plot_dim,
        fps=plot_fps,
        execution_horizon=args.execution_horizon,
        ground_truth=plot_ground_truth,
        predictions=plot_predictions,
    )

    trajectory_selection_path = output_dir / "trajectory_selection.json"
    with trajectory_selection_path.open("w") as handle:
        json.dump(trajectory_selection, handle, indent=2)

    summary = {
        "protocol": {
            "embodiment_tag": embodiment_tag.name,
            "trajectory_ids": (
                "ALL"
                if args.all_trajectories
                else "RANDOM_SAMPLE"
                if args.trajectory_sample_size is not None
                else args.traj_ids
            ),
            "trajectory_sample_size": args.trajectory_sample_size,
            "trajectory_sample_seed": (
                args.seed if args.trajectory_sample_size is not None else None
            ),
            "steps_per_episode": "ALL" if args.all_steps else args.steps,
            "execution_horizon": args.execution_horizon,
            "denoising_steps": args.denoising_steps,
            "inference_batch_size": args.inference_batch_size,
            "data_prep_workers": args.data_prep_workers,
            "trajectory_shard_count": args.trajectory_shard_count,
            "trajectory_shard_index": args.trajectory_shard_index,
            "seed": args.seed,
            "device": args.device,
            "metric_space": "unnormalized action space",
        },
        "models": {label: str(path) for label, path in args.model},
        "datasets": {label: str(path) for label, path in args.dataset},
        "overall_metrics": {label: overall_totals[label].metrics() for label, _ in args.model},
        "runtime": model_runtime,
        "plot": plot_info,
        "artifacts": {
            "aggregate_metrics_csv": str(aggregate_csv),
            "episode_metrics_csv": str(episode_csv),
            "episode_field_metrics_csv": str(episode_field_csv),
            "dimension_metrics_csv": str(dimension_csv),
            "horizon_metrics_csv": str(horizon_csv),
            "trajectory_selection_json": str(trajectory_selection_path),
        },
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)

    logging.info("Evaluation complete: %s", summary_path)
    for model_label, metrics in summary["overall_metrics"].items():
        logging.info(
            "%s: MSE=%.6f RMSE=%.6f MAE=%.6f",
            model_label,
            metrics["mse"],
            metrics["rmse"],
            metrics["mae"],
        )


if __name__ == "__main__":
    main()
