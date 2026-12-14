#!/usr/bin/env python3

"""Generate and serve a browser-based G1 AWR value-function visualizer."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import suppress
import json
import logging
import mimetypes
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints/g1_box_move_expert_b64_r2_awr"
DEFAULT_DATASET = Path(
    "/home/ubuntu/projects/gr00t--full-body-control/outputs/2026-08-07-progress-merged-v2"
)
DEFAULT_OUTPUT = REPO_ROOT / "outputs/g1_value_visualizer"
ASSET_DIR = Path(__file__).with_suffix("")
VALUE_DATA_FILE = "value_data.json"
VIDEO_RE = re.compile(r"^/media/episode_(\d{6})\.mp4$")
BATCH_RANGES = {"D1": (0, 100), "D2": (101, 159), "D3": (160, 209)}
FPS = 50.0
ACTION_HORIZON = 40
DEFAULT_REPLAN_INTERVAL_FRAMES = 10


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def resolve_checkpoint(path: Path) -> Path:
    """Resolve either a checkpoint directory or a parent containing checkpoint-N dirs."""
    path = path.expanduser().resolve()
    if (path / "config.json").is_file():
        return path
    candidates = []
    for candidate in path.glob("checkpoint-*"):
        with suppress(ValueError):
            candidates.append((int(candidate.name.rsplit("-", 1)[1]), candidate))
    if not candidates:
        raise FileNotFoundError(f"No model checkpoint found under {path}")
    checkpoint = max(candidates)[1]
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint is missing config.json: {checkpoint}")
    return checkpoint


def _batch_id(episode_index: int) -> str:
    for batch_id, (start, end) in BATCH_RANGES.items():
        if start <= episode_index <= end:
            return batch_id
    raise ValueError(f"Episode {episode_index} is outside D1-D3")


def _intervention_segments(values: np.ndarray, fps: float = FPS) -> list[dict[str, float]]:
    active = np.asarray(values).reshape(-1) != 0
    changes = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [
        {
            "start_seconds": round(float(start / fps), 6),
            "end_seconds": round(float(end / fps), 6),
        }
        for start, end in zip(starts, ends, strict=True)
    ]


def _spread_pick(candidates: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Pick deterministic, range-spanning examples instead of only early episodes."""
    if len(candidates) <= limit:
        return candidates
    positions = np.linspace(0, len(candidates) - 1, num=limit).round().astype(int)
    return [candidates[position] for position in positions]


def select_episodes(
    episodes: list[dict[str, Any]], intervention_by_episode: dict[int, bool], limit: int = 3
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select up to three examples from each requested batch/outcome/intervention cell."""
    grouped: dict[tuple[str, str, bool | None], list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        batch_id = _batch_id(episode_index)
        intervention = intervention_by_episode.get(episode_index) if batch_id != "D1" else None
        grouped[(batch_id, str(episode["outcome"]), intervention)].append(episode)

    selected: list[dict[str, Any]] = []
    availability: list[dict[str, Any]] = []
    for batch_id in BATCH_RANGES:
        interventions = (None,) if batch_id == "D1" else (False, True)
        for outcome in ("success", "failure"):
            for intervention in interventions:
                candidates = grouped.get((batch_id, outcome, intervention), [])
                picked = _spread_pick(candidates, limit)
                selected.extend(picked)
                availability.append(
                    {
                        "batch_id": batch_id,
                        "outcome": outcome,
                        "intervention": intervention,
                        "available": len(candidates),
                        "selected": len(picked),
                        "requested": limit,
                    }
                )
    return selected, availability


def _anchor_indices(length: int) -> list[int]:
    effective_length = length - ACTION_HORIZON + 1
    if effective_length <= 0:
        return []
    anchors = list(range(0, effective_length, ACTION_HORIZON))
    final_anchor = effective_length - 1
    if anchors[-1] != final_anchor:
        anchors.append(final_anchor)
    return anchors


def _value_indices(length: int, replan_interval_frames: int) -> list[int]:
    """Return critic samples at realtime replanning cadence plus training anchors."""
    if not 1 <= replan_interval_frames <= ACTION_HORIZON:
        raise ValueError(
            f"replan_interval_frames must be between 1 and {ACTION_HORIZON}, "
            f"got {replan_interval_frames}"
        )
    training_anchors = _anchor_indices(length)
    if not training_anchors:
        return []
    effective_length = length - ACTION_HORIZON + 1
    dense_indices = list(range(0, effective_length, replan_interval_frames))
    final_index = effective_length - 1
    if dense_indices[-1] != final_index:
        dense_indices.append(final_index)
    return sorted(set(dense_indices).union(training_anchors))


def _video_path(dataset_path: Path, episode_index: int) -> Path:
    return (
        dataset_path
        / "videos"
        / f"chunk-{episode_index // 1000:03d}"
        / "observation.images.ego_view"
        / f"episode_{episode_index:06d}.mp4"
    )


def _parquet_path(dataset_path: Path, episode_index: int) -> Path:
    return (
        dataset_path
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _load_interventions(dataset_path: Path, episodes: list[dict[str, Any]]) -> dict[int, bool]:
    result = {}
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        if episode.get("control_source") != "vla_intervention":
            continue
        values = pq.read_table(
            _parquet_path(dataset_path, episode_index), columns=["intervention.active"]
        ).column(0)
        result[episode_index] = bool(np.any(values.to_numpy() != 0))
    return result


def _dense_chunk_returns(
    frame_rewards: list[float] | np.ndarray,
    takeover_frames: list[int],
    *,
    outcome: str,
    action_horizon: int,
    gamma: float,
    terminal_rewards: dict[str, float],
    takeover_reward: float,
) -> np.ndarray:
    """Compute a fixed-chunk MC return from every valid frame start."""
    frame_rewards = np.asarray(frame_rewards, dtype=np.float64)
    effective_length = len(frame_rewards) - action_horizon + 1
    if effective_length <= 0:
        return np.empty(0, dtype=np.float64)

    reward_prefix = np.concatenate(([0.0], np.cumsum(frame_rewards)))
    takeover_events = np.zeros(len(frame_rewards), dtype=np.int64)
    takeover_events[np.asarray(takeover_frames, dtype=np.int64)] = 1
    takeover_prefix = np.concatenate(([0], np.cumsum(takeover_events)))
    final_start = effective_length - 1
    returns = np.empty(effective_length, dtype=np.float64)
    for step_index in range(final_start, -1, -1):
        end_index = step_index + action_horizon
        takeover_count = int(takeover_prefix[end_index] - takeover_prefix[step_index])
        takeover_reward_raw = takeover_reward * takeover_count
        frame_reward_sum = reward_prefix[end_index] - reward_prefix[step_index]
        progress_reward = (frame_reward_sum - takeover_reward_raw) / action_horizon
        reward = progress_reward + takeover_reward_raw
        if step_index == final_start:
            reward += terminal_rewards[outcome]
            returns[step_index] = reward
        else:
            next_step_index = min(step_index + action_horizon, final_start)
            returns[step_index] = reward + gamma * returns[next_step_index]
    return returns


def _load_awr_targets(
    dataset_path: Path, episodes: list[dict[str, Any]]
) -> tuple[dict[int, np.ndarray], dict[int, set[int]], dict[str, Any]]:
    from gr00t.data.offline_rl import (
        _label_episode_frames,
        _load_takeover_frames,
        build_offline_awr_manifest,
    )

    with NamedTemporaryFile(prefix="g1-value-awr-", suffix=".jsonl", delete=False) as handle:
        manifest_path = Path(handle.name)
    try:
        build_offline_awr_manifest(dataset_path, manifest_path)
        rows = _read_jsonl(manifest_path)
        header = next(row for row in rows if row.get("record_type") == "header")
        anchor_rows = [row for row in rows if row.get("record_type") == "anchor"]
        anchors_by_episode: dict[int, set[int]] = defaultdict(set)
        manifest_returns: dict[tuple[int, int], float] = {}
        for row in anchor_rows:
            episode_index = int(row["episode_index"])
            step_index = int(row["step_index"])
            anchors_by_episode[episode_index].add(step_index)
            manifest_returns[(episode_index, step_index)] = float(row["awr_return_raw"])

        info = json.loads((dataset_path / "meta" / "info.json").read_text())
        progress_by_episode = {
            int(row["episode_index"]): row
            for row in _read_jsonl(dataset_path / "meta" / "episode_progress.jsonl")
        }
        outcomes_by_episode = {
            int(row["episode_index"]): str(row["outcome"]).lower()
            for row in _read_jsonl(dataset_path / "meta" / "episode_outcomes.jsonl")
        }
        dense_returns: dict[int, np.ndarray] = {}
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            length = int(episode["length"])
            takeover_frames = _load_takeover_frames(
                dataset_path,
                info,
                episode_index=episode_index,
                expected_length=length,
            )
            frame_rewards, _, _ = _label_episode_frames(
                episode_index=episode_index,
                length=length,
                fps=float(header["fps"]),
                progress_row=progress_by_episode[episode_index],
                progress_rewards={
                    key: float(value) for key, value in header["progress_rewards"].items()
                },
                takeover_frames=takeover_frames,
                takeover_reward=float(header["takeover_reward"]),
            )
            episode_returns = _dense_chunk_returns(
                frame_rewards,
                takeover_frames,
                outcome=outcomes_by_episode[episode_index],
                action_horizon=int(header["action_horizon"]),
                gamma=float(header["gamma"]),
                terminal_rewards={
                    key: float(value) for key, value in header["terminal_rewards"].items()
                },
                takeover_reward=float(header["takeover_reward"]),
            )
            for step_index in anchors_by_episode[episode_index]:
                expected = manifest_returns[(episode_index, step_index)]
                if not np.isclose(episode_returns[step_index], expected, rtol=1e-7, atol=1e-7):
                    raise RuntimeError(
                        f"Dense return mismatch at episode {episode_index}, frame {step_index}: "
                        f"dense={episode_returns[step_index]}, manifest={expected}"
                    )
            dense_returns[episode_index] = episode_returns
        return dense_returns, anchors_by_episode, header
    finally:
        manifest_path.unlink(missing_ok=True)


def _load_value_policy(checkpoint_path: Path, device: str) -> SimpleNamespace:
    """Load the checkpoint while resolving its Cosmos dependency to a local snapshot."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    import gr00t.model  # noqa: F401
    from huggingface_hub import try_to_load_from_cache
    import torch
    from transformers import AutoModel, AutoProcessor

    backbone_config = try_to_load_from_cache("nvidia/Cosmos-Reason2-2B", "config.json")
    if not isinstance(backbone_config, str):
        raise FileNotFoundError(
            "The cached nvidia/Cosmos-Reason2-2B snapshot is required for offline inference"
        )
    backbone_path = Path(backbone_config).parent
    loading_kwargs = {"local_files_only": True}
    with TemporaryDirectory(prefix="g1-value-hf-") as temporary_directory:
        local_model_path = Path(temporary_directory) / "nvidia" / "Cosmos-Reason2-2B"
        local_model_path.parent.mkdir()
        local_model_path.symlink_to(backbone_path, target_is_directory=True)
        model = AutoModel.from_pretrained(
            checkpoint_path,
            model_name=str(local_model_path),
            transformers_loading_kwargs=loading_kwargs,
            dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(
            checkpoint_path,
            model_name=str(local_model_path),
            transformers_loading_kwargs=loading_kwargs,
        )
    model.eval().to(device=device)
    processor.eval()
    embodiment_tag = EmbodimentTag.resolve("unitree_g1_sonic")
    return SimpleNamespace(
        model=model,
        processor=processor,
        collate_fn=processor.collator,
        embodiment_tag=embodiment_tag,
    )


def _load_episode_inputs(
    dataset_path: Path, episode: dict[str, Any], replan_interval_frames: int
) -> tuple[list[int], list[np.ndarray], dict[str, np.ndarray], list[dict[str, float]]]:
    from gr00t.utils.video_utils import get_frames_by_indices

    episode_index = int(episode["episode_index"])
    value_indices = _value_indices(int(episode["length"]), replan_interval_frames)
    if not value_indices:
        return [], [], {}, []

    table = pq.read_table(
        _parquet_path(dataset_path, episode_index),
        columns=["observation.state", "observation.projected_gravity", "intervention.active"],
    )
    joint_state = np.stack(table.column("observation.state").to_pylist()).astype(np.float32)
    gravity = np.stack(table.column("observation.projected_gravity").to_pylist()).astype(np.float32)
    active = table.column("intervention.active").to_numpy()
    states = {
        "left_leg": joint_state[value_indices, 0:6],
        "right_leg": joint_state[value_indices, 6:12],
        "waist": joint_state[value_indices, 12:15],
        "left_arm": joint_state[value_indices, 15:22],
        "right_arm": joint_state[value_indices, 29:36],
        "left_hand": joint_state[value_indices, 22:29],
        "right_hand": joint_state[value_indices, 36:43],
        "projected_gravity": gravity[value_indices],
    }
    frames = get_frames_by_indices(str(_video_path(dataset_path, episode_index)), value_indices)
    return value_indices, list(frames), states, _intervention_segments(active)


def _predict_episode_values(
    policy: Any,
    frames: list[np.ndarray],
    states: dict[str, np.ndarray],
    task: str,
    batch_size: int,
) -> list[float]:
    from gr00t.data.types import MessageType, VLAStepData
    from gr00t.policy.gr00t_policy import _rec_to_dtype
    import torch

    values: list[float] = []
    for start in range(0, len(frames), batch_size):
        end = min(start + batch_size, len(frames))
        processed = []
        for position in range(start, end):
            sample_states = {key: value[position : position + 1] for key, value in states.items()}
            content = VLAStepData(
                images={"ego_view": [frames[position]]},
                states=sample_states,
                actions={},
                text=task,
                embodiment=policy.embodiment_tag,
            )
            processed.append(
                policy.processor([{"type": MessageType.EPISODE_STEP.value, "content": content}])
            )

        collated = policy.collate_fn(processed)
        collated = _rec_to_dtype(collated, dtype=torch.bfloat16)
        with torch.inference_mode():
            backbone_inputs, action_inputs = policy.model.prepare_input(collated["inputs"])
            backbone_output = policy.model.backbone(backbone_inputs)
            features = policy.model.action_head._encode_features(backbone_output, action_inputs)
            vl_embeds = features.backbone_features
            mask = backbone_output.get("backbone_attention_mask")
            if mask is None:
                pooled_vl = vl_embeds.mean(dim=1)
            else:
                mask = mask.to(device=vl_embeds.device, dtype=vl_embeds.dtype)
                pooled_vl = (vl_embeds * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
            value_features = torch.cat((pooled_vl, features.state_features[:, -1, :]), dim=-1)
            predictions = policy.model.action_head.value_head(value_features).squeeze(-1)
        values.extend(float(value) for value in predictions.float().cpu())
    return values


def generate(
    checkpoint_path: Path,
    dataset_path: Path,
    output_path: Path,
    *,
    device: str,
    batch_size: int,
    replan_interval_frames: int = DEFAULT_REPLAN_INTERVAL_FRAMES,
) -> dict[str, Any]:
    """Run the learned critic over selected episodes and write static web data."""
    import torch

    checkpoint_path = resolve_checkpoint(checkpoint_path)
    dataset_path = dataset_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    episodes = _read_jsonl(dataset_path / "meta" / "episodes.jsonl")
    interventions = _load_interventions(dataset_path, episodes)
    selected, availability = select_episodes(episodes, interventions)
    awr_targets, training_anchors, awr_header = _load_awr_targets(dataset_path, selected)
    reward_scale = float(awr_header["recommended_reward_scale"])

    logging.info("Loading AWR checkpoint %s on %s", checkpoint_path, device)
    policy = _load_value_policy(checkpoint_path, device)
    if policy.model.action_head.value_head is None:
        raise RuntimeError(f"Checkpoint has no AWR value head: {checkpoint_path}")

    progress_by_episode = {
        int(row["episode_index"]): row.get("segments", [])
        for row in _read_jsonl(dataset_path / "meta" / "episode_progress.jsonl")
    }
    output_episodes = []
    for ordinal, episode in enumerate(selected, start=1):
        episode_index = int(episode["episode_index"])
        logging.info("[%d/%d] Episode %d", ordinal, len(selected), episode_index)
        value_indices, frames, states, intervention_segments = _load_episode_inputs(
            dataset_path, episode, replan_interval_frames
        )
        predictions = _predict_episode_values(
            policy, frames, states, episode["tasks"][0], batch_size
        )
        if len(predictions) != len(value_indices):
            raise RuntimeError(
                f"Episode {episode_index}: {len(predictions)} values for "
                f"{len(value_indices)} value points"
            )
        points = [
            {
                "frame_index": frame_index,
                "time_seconds": round(frame_index / FPS, 6),
                "value": round(value, 7),
                "target_return": round(
                    float(awr_targets[episode_index][frame_index]) / reward_scale, 7
                ),
                "is_training_anchor": frame_index in training_anchors[episode_index],
            }
            for frame_index, value in zip(value_indices, predictions, strict=True)
        ]
        target_points = [
            {
                "frame_index": frame_index,
                "time_seconds": round(frame_index / FPS, 6),
                "target_return": round(float(target_return) / reward_scale, 7),
                "is_training_anchor": frame_index in training_anchors[episode_index],
            }
            for frame_index, target_return in enumerate(awr_targets[episode_index])
        ]
        output_episodes.append(
            {
                "episode_index": episode_index,
                "batch_id": _batch_id(episode_index),
                "outcome": episode["outcome"],
                "control_source": episode["control_source"],
                "has_intervention": interventions.get(episode_index),
                "task": episode["tasks"][0],
                "length": int(episode["length"]),
                "duration_seconds": round(int(episode["length"]) / FPS, 6),
                "video_url": f"/media/episode_{episode_index:06d}.mp4",
                "value_points": points,
                "target_points": target_points,
                "progress_segments": progress_by_episode.get(episode_index, []),
                "intervention_segments": intervention_segments,
                "summary": {
                    "value_min": round(min(predictions), 7),
                    "value_max": round(max(predictions), 7),
                    "value_start": round(predictions[0], 7),
                    "value_end": round(predictions[-1], 7),
                    "target_end": target_points[-1]["target_return"],
                },
            }
        )

    payload = {
        "schema_version": 2,
        "title": "G1 AWR 价值函数",
        "checkpoint": str(checkpoint_path),
        "dataset": str(dataset_path),
        "value_scale": f"normalized return (G / {reward_scale:g})",
        "fps": FPS,
        "action_horizon": ACTION_HORIZON,
        "replan_interval_frames": replan_interval_frames,
        "replan_interval_seconds": replan_interval_frames / FPS,
        "target_interval_frames": 1,
        "target_interval_seconds": 1 / FPS,
        "training_anchor_interval_frames": ACTION_HORIZON,
        "training_anchor_interval_seconds": ACTION_HORIZON / FPS,
        "awr_gamma": float(awr_header["gamma"]),
        "anchor_interval_seconds": ACTION_HORIZON / FPS,
        "batch_ranges": {key: list(value) for key, value in BATCH_RANGES.items()},
        "availability": availability,
        "episodes": output_episodes,
    }
    output_path.mkdir(parents=True, exist_ok=True)
    for asset_name in ("index.html", "styles.css", "app.js"):
        shutil.copy2(ASSET_DIR / asset_name, output_path / asset_name)
    temporary = output_path / f".{VALUE_DATA_FILE}.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(output_path / VALUE_DATA_FILE)
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def _serve_range(handler: Any, path: Path) -> None:
    size = path.stat().st_size
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    range_header = handler.headers.get("Range")
    if not range_header:
        handler.send_response(200)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(size))
        handler.send_header("Accept-Ranges", "bytes")
        handler.end_headers()
        with path.open("rb") as stream:
            shutil.copyfileobj(stream, handler.wfile)
        return

    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match:
        handler.send_error(416, "Invalid Range")
        return
    start_text, end_text = match.groups()
    if not start_text:
        count = min(int(end_text), size)
        start, end = size - count, size - 1
    else:
        start = int(start_text)
        end = min(int(end_text), size - 1) if end_text else size - 1
    if start < 0 or start >= size or end < start:
        handler.send_error(416, "Range Not Satisfiable")
        return
    handler.send_response(206)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(end - start + 1))
    handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.send_header("Accept-Ranges", "bytes")
    handler.end_headers()
    with path.open("rb") as stream:
        stream.seek(start)
        remaining = end - start + 1
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            handler.wfile.write(chunk)
            remaining -= len(chunk)


def serve(output_path: Path, dataset_path: Path, host: str, port: int) -> None:
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    output_path = output_path.expanduser().resolve()
    dataset_path = dataset_path.expanduser().resolve()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(output_path), **kwargs)

        def do_GET(self) -> None:
            match = VIDEO_RE.fullmatch(self.path.split("?", 1)[0])
            if match:
                video_path = _video_path(dataset_path, int(match.group(1)))
                if not video_path.is_file():
                    self.send_error(404, "Video not found")
                    return
                _serve_range(self, video_path)
                return
            super().do_GET()

        def log_message(self, format: str, *args: Any) -> None:
            logging.info("HTTP %s", format % args)

    server = ThreadingHTTPServer((host, port), Handler)
    logging.info("Serving G1 value visualizer at http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--replan-interval-frames",
        type=int,
        default=DEFAULT_REPLAN_INTERVAL_FRAMES,
        help=f"Critic sampling interval in frames (1-{ACTION_HORIZON}); MC labels stay at training anchors",
    )
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-serve", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if not 1 <= args.replan_interval_frames <= ACTION_HORIZON:
        parser.error(f"--replan-interval-frames must be between 1 and {ACTION_HORIZON}")
    return args


def main() -> None:
    args = parse_args()
    # The checkpoint is self-contained apart from the cached Cosmos tokenizer/config.
    # Avoid long Hub retries on deployment hosts without outbound network access.
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.generate:
        payload = generate(
            args.checkpoint_path,
            args.dataset_path,
            args.output_path,
            device=args.device,
            batch_size=args.batch_size,
            replan_interval_frames=args.replan_interval_frames,
        )
        logging.info("Generated %d selected episodes", len(payload["episodes"]))
    elif not (args.output_path / VALUE_DATA_FILE).is_file():
        raise FileNotFoundError(
            f"Missing {args.output_path / VALUE_DATA_FILE}; run once with --generate"
        )
    if not args.no_serve:
        serve(args.output_path, args.dataset_path, args.host, args.port)


if __name__ == "__main__":
    main()
