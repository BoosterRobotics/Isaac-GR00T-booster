#!/usr/bin/env python3
"""Initialize a direct-joint G1 projector row from a G1 SONIC checkpoint."""

import argparse
import json
import os
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch


STATE_DONOR_TAG = "unitree_g1_sonic"
JOINT_DONOR_TAG = "unitree_g1_full_body_with_waist_height_nav_cmd"
TARGET_TAG = "new_embodiment"
TARGET_STATE_DIM = 43

# The joint donor shares projector id 25 with the pretrained REAL_G1 layout:
# [left_eef(9), right_eef(9), left_hand(7), right_hand(7),
#  left_arm(7), right_arm(7), waist(3), height(1), navigate(...)].
# The target layout is [left_leg(6), right_leg(6), waist(3), left_arm(7),
# right_arm(7), left_hand(7), right_hand(7)]. Legs have no matching donor.
ACTION_SEGMENTS = (
    (46, 49, 12, 15, "waist"),
    (32, 39, 15, 22, "left_arm"),
    (39, 46, 22, 29, "right_arm"),
    (18, 25, 29, 36, "left_hand"),
    (25, 32, 36, 43, "right_hand"),
)

STATE_KEYS = (
    "action_head.state_encoder.layer1.W",
    "action_head.state_encoder.layer1.b",
    "action_head.state_encoder.layer2.W",
    "action_head.state_encoder.layer2.b",
)
ACTION_HIDDEN_KEYS = (
    "action_head.action_encoder.W1.b",
    "action_head.action_encoder.W2.W",
    "action_head.action_encoder.W2.b",
    "action_head.action_encoder.W3.W",
    "action_head.action_encoder.W3.b",
    "action_head.action_decoder.layer1.W",
    "action_head.action_decoder.layer1.b",
)
ACTION_INPUT_KEY = "action_head.action_encoder.W1.W"
ACTION_OUTPUT_WEIGHT_KEY = "action_head.action_decoder.layer2.W"
ACTION_OUTPUT_BIAS_KEY = "action_head.action_decoder.layer2.b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260728)
    return parser.parse_args()


def random_row_like(row: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return (0.02 * torch.randn(row.shape, generator=generator, dtype=torch.float32)).to(
        dtype=row.dtype
    )


def load_shard(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str] | None]:
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    return tensors, metadata


def initialize_projector_row(
    tensors: dict[str, torch.Tensor], state_donor: int, joint_donor: int, target: int, seed: int
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    required = (
        set(STATE_KEYS)
        | set(ACTION_HIDDEN_KEYS)
        | {
            ACTION_INPUT_KEY,
            ACTION_OUTPUT_WEIGHT_KEY,
            ACTION_OUTPUT_BIAS_KEY,
        }
    )
    missing = sorted(required - tensors.keys())
    if missing:
        raise KeyError(f"Projector tensors are missing from patch shard: {missing}")

    state_input = tensors[STATE_KEYS[0]]
    state_input[target] = random_row_like(state_input[target], generator)
    state_input[target, :TARGET_STATE_DIM] = state_input[state_donor, :TARGET_STATE_DIM]
    for key in STATE_KEYS[1:]:
        tensors[key][target] = tensors[key][state_donor]

    action_input = tensors[ACTION_INPUT_KEY]
    action_input[target] = random_row_like(action_input[target], generator)
    action_output = tensors[ACTION_OUTPUT_WEIGHT_KEY]
    action_output[target] = random_row_like(action_output[target], generator)
    action_bias = tensors[ACTION_OUTPUT_BIAS_KEY]
    action_bias[target].zero_()

    for source_start, source_end, target_start, target_end, _ in ACTION_SEGMENTS:
        action_input[target, target_start:target_end] = action_input[
            joint_donor, source_start:source_end
        ]
        action_output[target, :, target_start:target_end] = action_output[
            joint_donor, :, source_start:source_end
        ]
        action_bias[target, target_start:target_end] = action_bias[
            joint_donor, source_start:source_end
        ]

    for key in ACTION_HIDDEN_KEYS:
        tensors[key][target] = tensors[key][joint_donor]


def hardlink_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    index_path = source / "model.safetensors.index.json"
    mapping_path = source / "embodiment_id.json"
    if not index_path.is_file() or not mapping_path.is_file():
        raise FileNotFoundError(f"Incomplete sharded checkpoint: {source}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    index = json.loads(index_path.read_text())
    embodiment_ids = json.loads(mapping_path.read_text())
    for tag in (STATE_DONOR_TAG, JOINT_DONOR_TAG, TARGET_TAG):
        if tag not in embodiment_ids:
            raise KeyError(f"Checkpoint has no projector id for {tag!r}")
    state_donor = embodiment_ids[STATE_DONOR_TAG]
    joint_donor = embodiment_ids[JOINT_DONOR_TAG]
    target = embodiment_ids[TARGET_TAG]

    projector_keys = (
        set(STATE_KEYS)
        | set(ACTION_HIDDEN_KEYS)
        | {
            ACTION_INPUT_KEY,
            ACTION_OUTPUT_WEIGHT_KEY,
            ACTION_OUTPUT_BIAS_KEY,
        }
    )
    patch_shards = {index["weight_map"][key] for key in projector_keys}
    if len(patch_shards) != 1:
        raise ValueError(f"Expected projector tensors in one shard, found {sorted(patch_shards)}")
    patch_shard = patch_shards.pop()

    output.mkdir(parents=True)
    try:
        for name in (
            "config.json",
            "processor_config.json",
            "statistics.json",
            "model.safetensors.index.json",
        ):
            shutil.copy2(source / name, output / name)
        (output / "embodiment_id.json").write_text(json.dumps(embodiment_ids, indent=2) + "\n")

        for shard_name in sorted(set(index["weight_map"].values())):
            source_shard = source / shard_name
            output_shard = output / shard_name
            if shard_name != patch_shard:
                hardlink_or_copy(source_shard, output_shard)
                continue
            tensors, metadata = load_shard(source_shard)
            initialize_projector_row(tensors, state_donor, joint_donor, target, args.seed)
            save_file(tensors, output_shard, metadata=metadata)
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise

    print(f"Created G1 joint initialization checkpoint: {output}")
    print(f"State donor: {STATE_DONOR_TAG} (projector {state_donor})")
    print(f"Joint donor: {JOINT_DONOR_TAG} (projector {joint_donor})")
    print(f"Target: {TARGET_TAG} (projector {target}); leg outputs are randomly initialized")


if __name__ == "__main__":
    main()
