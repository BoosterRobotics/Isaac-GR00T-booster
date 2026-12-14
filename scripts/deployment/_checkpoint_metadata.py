# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read deployment metadata from base and finetuning checkpoint layouts."""

from __future__ import annotations

import json
from pathlib import Path

from gr00t.data.embodiment_tags import EmbodimentTag


def resolve_processor_config_path(model_path: str | Path) -> Path:
    """Locate processor_config.json at a checkpoint root or processor/ child."""
    model_dir = Path(model_path)
    candidates = (
        model_dir / "processor_config.json",
        model_dir / "processor/processor_config.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise ValueError(
        f"Cannot auto-detect embodiment_tag: no processor_config.json found. Checked: {checked}. "
        "Please provide --embodiment-tag explicitly."
    )


def resolve_checkpoint_embodiment(
    model_path: str | Path, embodiment_tag: str | EmbodimentTag | None
) -> EmbodimentTag:
    """Resolve an explicit tag or auto-detect a single checkpoint embodiment."""
    if embodiment_tag is not None:
        return EmbodimentTag.resolve(embodiment_tag)

    config_path = resolve_processor_config_path(model_path)
    with open(config_path) as f:
        processor_config = json.load(f)
    modality_configs = processor_config.get("processor_kwargs", {}).get("modality_configs", {})
    if not modality_configs:
        raise ValueError(
            f"Cannot auto-detect embodiment_tag: no modality_configs found in {config_path}. "
            "Please provide --embodiment-tag explicitly."
        )
    if len(modality_configs) == 1:
        embodiment_key = next(iter(modality_configs))
        tag = EmbodimentTag.resolve(embodiment_key)
        print(f"  Auto-detected embodiment: {tag} (from {embodiment_key})")
        return tag

    available = sorted(modality_configs)
    raise ValueError(
        f"Multiple embodiments found in {config_path}: {available}. "
        "Please provide --embodiment-tag explicitly."
    )
