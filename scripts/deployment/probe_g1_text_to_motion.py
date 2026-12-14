# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe the public GR00T checkpoint as an open-loop G1 text-to-motion model."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from _synthetic_observation import prepare_synthetic_observation
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np
from PIL import Image
import torch


DEFAULT_PROMPT = "Wave your right hand."
DEFAULT_MODEL_PATH = "checkpoints/GR00T-N1.7-3B"
DEFAULT_OUTPUT_PATH = "/tmp/groot_g1_text_to_motion.npz"


@dataclass(frozen=True)
class ActionSummary:
    shape: list[int]
    minimum: float
    maximum: float
    mean: float
    mean_step_l2: float
    start_to_end_l2: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic open-loop G1 action chunks from text using the public "
            "GR00T N1.7 checkpoint. This is a VLA probe: RGB and robot state are fixed inputs, "
            "not omitted."
        )
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt to evaluate. Repeat this flag to compare prompts with the same seed.",
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--embodiment-tag",
        default="REAL_G1",
        help="The public base checkpoint supports REAL_G1; UNITREE_G1 requires post-training.",
    )
    parser.add_argument(
        "--image-path",
        type=Path,
        help="Optional RGB image. The same frame is repeated across the required video horizon.",
    )
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--denoising-steps",
        type=int,
        help="Override the checkpoint's diffusion denoising step count.",
    )
    parser.add_argument("--output-path", type=Path, default=Path(DEFAULT_OUTPUT_PATH))
    return parser.parse_args()


def load_rgb_image(path: Path, *, height: int, width: int) -> np.ndarray:
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    if not path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {path}")
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((width, height), resample=Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def set_observation_image(observation: dict[str, dict[str, Any]], image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected an HWC uint8 RGB image, got {image.shape} {image.dtype}")
    for key, video in observation["video"].items():
        observation["video"][key] = np.broadcast_to(
            image, (video.shape[0], video.shape[1], *image.shape)
        ).copy()


def seed_inference(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_action(action: np.ndarray) -> ActionSummary:
    action = np.asarray(action)
    if action.ndim != 3 or action.shape[0] != 1:
        raise ValueError(f"Expected action shape [1, T, D], got {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError("Action contains non-finite values")

    trajectory = action[0]
    step_delta = np.diff(trajectory, axis=0)
    mean_step_l2 = float(np.linalg.norm(step_delta, axis=-1).mean()) if len(step_delta) else 0.0
    start_to_end_l2 = float(np.linalg.norm(trajectory[-1] - trajectory[0]))
    return ActionSummary(
        shape=list(action.shape),
        minimum=float(action.min()),
        maximum=float(action.max()),
        mean=float(action.mean()),
        mean_step_l2=mean_step_l2,
        start_to_end_l2=start_to_end_l2,
    )


def validate_and_summarize_actions(
    actions: dict[str, np.ndarray], required_keys: list[str]
) -> dict[str, ActionSummary]:
    missing = [key for key in required_keys if key not in actions]
    if missing:
        raise ValueError(f"Policy output is missing action keys: {missing}")

    summaries = {key: summarize_action(actions[key]) for key in required_keys}
    horizons = {summary.shape[1] for summary in summaries.values()}
    if len(horizons) != 1:
        raise ValueError(f"Action keys have inconsistent horizons: {sorted(horizons)}")
    return summaries


def prompt_slug(prompt: str, index: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:48]
    return f"{index:03d}_{slug or 'prompt'}"


def save_motion_bundle(
    output_path: Path,
    *,
    model_path: str,
    embodiment_tag: str,
    prompts: list[str],
    seed: int,
    observation: dict[str, dict[str, Any]],
    actions_by_prompt: list[dict[str, np.ndarray]],
    summaries_by_prompt: list[dict[str, ActionSummary]],
) -> tuple[Path, Path]:
    output_path = output_path.expanduser().resolve()
    if output_path.suffix != ".npz":
        raise ValueError(f"Output path must end in .npz: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for key, value in observation["state"].items():
        arrays[f"input.state.{key}"] = np.asarray(value)
    for key, value in observation["video"].items():
        arrays[f"input.video.{key}"] = np.asarray(value)
    for index, (prompt, actions) in enumerate(zip(prompts, actions_by_prompt, strict=True)):
        prefix = f"prompt.{prompt_slug(prompt, index)}"
        for key, value in actions.items():
            arrays[f"{prefix}.action.{key}"] = np.asarray(value)
    np.savez_compressed(output_path, **arrays)

    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "model_path": model_path,
        "embodiment_tag": embodiment_tag,
        "seed": seed,
        "prompts": prompts,
        "action_summaries": [
            {key: asdict(summary) for key, summary in summaries.items()}
            for summaries in summaries_by_prompt
        ],
        "notes": (
            "Open-loop VLA output from a fixed RGB/state observation. Arm actions are decoded "
            "to absolute joint targets by Gr00tPolicy. Navigation commands require a locomotion "
            "controller such as decoupled WBC to become leg motion."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output_path, metadata_path


def print_prompt_summary(
    index: int, prompt: str, summaries: dict[str, ActionSummary], actions: dict[str, np.ndarray]
) -> None:
    print(f"\n[{index}] {prompt}")
    for key, summary in summaries.items():
        print(
            f"  {key:24s} shape={summary.shape} range=[{summary.minimum:+.4f}, "
            f"{summary.maximum:+.4f}] step_l2={summary.mean_step_l2:.4f} "
            f"end_l2={summary.start_to_end_l2:.4f}"
        )
    if "navigate_command" in actions:
        nav = actions["navigate_command"][0]
        print(f"  navigate first={nav[0].tolist()} mean={nav.mean(axis=0).tolist()}")


def main() -> None:
    args = parse_args()
    prompts = args.prompts or [DEFAULT_PROMPT]
    if not prompts or any(not prompt.strip() for prompt in prompts):
        raise ValueError("Prompts must be non-empty")

    print(f"Loading {args.model_path} with embodiment {args.embodiment_tag} on {args.device}")
    policy = Gr00tPolicy(
        embodiment_tag=args.embodiment_tag,
        model_path=args.model_path,
        device=args.device,
    )
    if args.denoising_steps is not None:
        if args.denoising_steps <= 0:
            raise ValueError("--denoising-steps must be positive")
        policy.model.action_head.num_inference_timesteps = args.denoising_steps

    observation = prepare_synthetic_observation(
        policy,
        image_height=args.image_height,
        image_width=args.image_width,
        prompt=prompts[0],
    )
    if args.image_path is not None:
        image = load_rgb_image(
            args.image_path,
            height=args.image_height,
            width=args.image_width,
        )
        set_observation_image(observation, image)

    action_keys = list(policy.get_modality_config()["action"].modality_keys)
    actions_by_prompt: list[dict[str, np.ndarray]] = []
    summaries_by_prompt: list[dict[str, ActionSummary]] = []
    for index, prompt in enumerate(prompts):
        observation["language"][policy.language_key] = [[prompt]]
        policy.check_observation(observation)
        seed_inference(args.seed)
        actions, _ = policy.get_action(observation)
        summaries = validate_and_summarize_actions(actions, action_keys)
        actions_by_prompt.append(actions)
        summaries_by_prompt.append(summaries)
        print_prompt_summary(index, prompt, summaries, actions)

    output_path, metadata_path = save_motion_bundle(
        args.output_path,
        model_path=args.model_path,
        embodiment_tag=policy.embodiment_tag.name,
        prompts=prompts,
        seed=args.seed,
        observation=observation,
        actions_by_prompt=actions_by_prompt,
        summaries_by_prompt=summaries_by_prompt,
    )
    print(f"\nSaved trajectories: {output_path}")
    print(f"Saved metadata:     {metadata_path}")


if __name__ == "__main__":
    main()
