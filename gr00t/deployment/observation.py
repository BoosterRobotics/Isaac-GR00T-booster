"""Checkpoint-shaped observations for deployment smoke tests, never robot commands."""

import json

import numpy as np


def parse_camera_image_sizes(payload: str | None) -> dict[str, tuple[int, int]] | None:
    """Validate a JSON mapping from camera keys to raw RGB height/width pairs."""
    if payload is None:
        return None
    sizes = json.loads(payload)
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("Camera image sizes must be a non-empty JSON object")
    for key, size in sizes.items():
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(size, list)
            or len(size) != 2
            or any(type(dimension) is not int or dimension <= 0 for dimension in size)
        ):
            raise ValueError(
                f"Camera {key!r} requires positive integer [height, width], got {size}"
            )
    return {key: tuple(size) for key, size in sizes.items()}


def make_synthetic_observation(
    policy,
    image_size: tuple[int, int] = (480, 640),
    image_sizes_json: str | None = None,
) -> dict:
    """Use checkpoint state statistics and deterministic RGB, without a training dataset."""
    if len(image_size) != 2 or any(size <= 0 for size in image_size):
        raise ValueError("Synthetic image size must be positive (height, width)")
    modalities = policy.get_modality_config()
    statistics = policy.processor.state_action_processor.statistics[policy.embodiment_tag.value]
    state_config = modalities["state"]
    state = {}
    for key in state_config.modality_keys:
        values = statistics["state"][key]
        mean = np.asarray(values.get("mean", values.get("min", [])), dtype=np.float32)
        if mean.ndim != 1 or not mean.size or not np.isfinite(mean).all():
            raise ValueError(f"Cannot infer synthetic state dimensions for {key!r}")
        state[key] = np.broadcast_to(mean, (1, len(state_config.delta_indices), mean.size)).copy()

    video_config = modalities["video"]
    if not video_config.modality_keys:
        raise ValueError("Full-pipeline TRT requires a video checkpoint")
    camera_sizes = parse_camera_image_sizes(image_sizes_json)
    if camera_sizes is not None and set(camera_sizes) != set(video_config.modality_keys):
        raise ValueError(
            f"Camera image size keys {sorted(camera_sizes)} must match checkpoint video keys "
            f"{sorted(video_config.modality_keys)}"
        )
    generator = np.random.default_rng(42)
    video = {
        key: generator.integers(
            0,
            256,
            (
                1,
                len(video_config.delta_indices),
                *(camera_sizes[key] if camera_sizes else image_size),
                3,
            ),
            dtype=np.uint8,
        )
        for key in video_config.modality_keys
    }
    language_config = modalities["language"]
    return {
        "video": video,
        "state": state,
        "language": {
            key: [["Move the object to the target."] * len(language_config.delta_indices)]
            for key in language_config.modality_keys
        },
    }
