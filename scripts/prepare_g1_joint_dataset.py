#!/usr/bin/env python3
"""Create a metadata-only G1 joint-control view of a GMR LeRobot dataset."""

import argparse
import json
from pathlib import Path
import shutil


ACTION_GROUPS = {
    "left_leg": (0, 6),
    "right_leg": (6, 12),
    "waist": (12, 15),
    "left_arm": (15, 22),
    "left_hand": (22, 29),
    "right_arm": (29, 36),
    "right_hand": (36, 43),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def link_once(source: Path, destination: Path) -> None:
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise FileExistsError(f"{destination} points to {destination.resolve()}, not {source}")
        return
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing path: {destination}")
    destination.symlink_to(source.resolve(), target_is_directory=True)


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        raise ValueError("--output must differ from --source")
    if not (source / "meta" / "modality.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source}")

    output.mkdir(parents=True, exist_ok=True)
    meta_output = output / "meta"
    meta_output.mkdir(exist_ok=True)

    for name in ("data", "videos", "masks"):
        source_path = source / name
        if source_path.exists():
            link_once(source_path, output / name)

    for source_file in (source / "meta").iterdir():
        if source_file.is_file():
            shutil.copy2(source_file, meta_output / source_file.name)

    modality_path = meta_output / "modality.json"
    modality = json.loads(modality_path.read_text())
    action = modality.setdefault("action", {})
    for name, (start, end) in ACTION_GROUPS.items():
        action[name] = {
            "start": start,
            "end": end,
            "original_key": "action.wbc",
        }
    modality_path.write_text(json.dumps(modality, indent=4) + "\n")

    print(f"Created G1 joint dataset view: {output}")
    print("Parquet and video files remain shared with the source dataset.")


if __name__ == "__main__":
    main()
