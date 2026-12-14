"""Deferred TensorRT policy activation using the first real observation."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from gr00t.data.types import ModalityConfig
from gr00t.policy.policy import BasePolicy


def _processor_config_path(model_path: str | Path) -> Path:
    model_dir = Path(model_path)
    root_config = model_dir / "processor_config.json"
    nested_config = model_dir / "processor" / "processor_config.json"
    if root_config.is_file():
        return root_config
    if nested_config.is_file():
        return nested_config
    raise FileNotFoundError(
        f"Deferred TRT startup requires processor_config.json at {root_config} or {nested_config}"
    )


def load_checkpoint_contract(
    model_path: str | Path, embodiment_tag: str
) -> tuple[dict[str, ModalityConfig], dict[str, Any]]:
    """Read the policy contract without loading model weights or a processor."""
    processor_path = _processor_config_path(model_path)
    processor_payload = json.loads(processor_path.read_text())
    processor_kwargs = processor_payload.get("processor_kwargs", {})
    raw_configs = processor_kwargs.get("modality_configs", {})
    if embodiment_tag not in raw_configs:
        raise ValueError(
            f"Embodiment tag {embodiment_tag!r} is not present in {processor_path}; "
            f"available tags: {sorted(raw_configs)}"
        )
    modality_configs = {
        key: ModalityConfig(**value)
        for key, value in raw_configs[embodiment_tag].items()
        if key != "rl_info"
    }

    model_config_path = Path(model_path) / "config.json"
    model_payload = json.loads(model_config_path.read_text()) if model_config_path.is_file() else {}
    nested_model_config = model_payload.get("model_config", {})
    metadata = {
        key: model_payload.get(key, nested_model_config.get(key))
        for key in (
            "recap_enabled",
            "use_training_time_rtc",
            "rtc_max_delay",
            "rtc_mask_loss",
            "action_horizon",
            "max_action_dim",
        )
    }
    metadata.update(
        {
            "recap_enabled": bool(metadata["recap_enabled"] or False),
            "use_training_time_rtc": bool(metadata["use_training_time_rtc"] or False),
            "rtc_max_delay": int(metadata["rtc_max_delay"] or 0),
            "rtc_mask_loss": bool(
                True if metadata["rtc_mask_loss"] is None else metadata["rtc_mask_loss"]
            ),
            "action_horizon": int(metadata["action_horizon"] or 0),
            "max_action_dim": int(metadata["max_action_dim"] or 0),
        }
    )
    return modality_configs, metadata


def infer_observation_image_sizes(observation: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """Return each camera's raw RGB height and width without resizing frames."""
    video = observation.get("video")
    if not isinstance(video, dict) or not video:
        raise ValueError("First-observation TRT build requires at least one video stream")
    shapes = {}
    for key, frames in video.items():
        shape = tuple(getattr(frames, "shape", ()))
        if len(shape) != 5 or shape[-1] != 3:
            raise ValueError(
                f"First-observation TRT build requires video '{key}' with shape "
                f"(B,T,H,W,3), got {shape}"
            )
        if shape[0] != 1 or any(dimension <= 0 for dimension in shape):
            raise ValueError(
                f"First-observation TRT build requires batch 1 and positive video dimensions "
                f"for '{key}', got {shape}"
            )
        shapes[key] = (int(shape[-3]), int(shape[-2]))
    return shapes


class DeferredTensorRTPolicy(BasePolicy):
    """Expose checkpoint metadata, then load GPU policy/TRT on first action."""

    def __init__(
        self,
        modality_configs: dict[str, ModalityConfig],
        metadata: dict[str, Any],
        *,
        strict: bool,
        load: Callable[[dict[str, tuple[int, int]]], BasePolicy],
    ):
        super().__init__(strict=strict)
        self._modality_configs = modality_configs
        self._metadata = metadata
        self._load = load
        self._lock = Lock()
        self._policy: BasePolicy | None = None

    @property
    def loaded_policy(self) -> BasePolicy | None:
        return self._policy

    def _ensure_loaded(self, observation: dict[str, Any]) -> BasePolicy:
        if self._policy is not None:
            return self._policy
        with self._lock:
            if self._policy is None:
                image_sizes = infer_observation_image_sizes(observation)
                print(
                    "First real observation received; checking the TensorRT engine cache "
                    f"for raw RGB camera sizes {image_sizes}. "
                    "Compatible engines will be reused; only a cache miss triggers a build.",
                    flush=True,
                )
                self._policy = self._load(image_sizes)
                print(
                    "Online inference backend ready: TensorRT (first-observation initialization)",
                    flush=True,
                )
            return self._policy

    def _get_action(self, observation, options=None):
        return self._ensure_loaded(observation).get_action(observation, options=options)

    def check_observation(self, observation):
        if self._policy is not None:
            return self._policy.check_observation(observation)

    def check_action(self, action):
        if self._policy is not None:
            return self._policy.check_action(action)

    def reset(self, options=None):
        if self._policy is None:
            return {}
        return self._policy.reset(options)

    def get_modality_config(self):
        return self._modality_configs

    def get_policy_metadata(self):
        return self._metadata
