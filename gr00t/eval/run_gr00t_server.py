# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
from typing import Literal

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
from gr00t.deployment.modes import FULL_PIPELINE_COMPONENTS, InferenceMode
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.replay_policy import ReplayPolicy
from gr00t.policy.server_client import PolicyServer
import tyro


DEFAULT_MODEL_SERVER_PORT = 5555


def _load_json_modality_configs(config_path: Path) -> dict[str, ModalityConfig]:
    """Load a JSON file whose values are ModalityConfig field dicts.

    A dataset's ``meta/modality.json`` is a different (data-layout) schema and is
    not accepted here — point such users at a .py config instead of letting the
    ``ModalityConfig(**v)`` unpack raise a bare ``TypeError``.
    """
    with open(config_path, "r") as f:
        raw = json.load(f)
    try:
        return {k: ModalityConfig(**v) for k, v in raw.items()}
    except TypeError as exc:
        raise ValueError(
            f"{config_path} is not a ModalityConfig JSON: each value must hold ModalityConfig "
            f"fields (delta_indices, modality_keys, ...). A dataset's meta/modality.json uses a "
            f"different schema; pass a .py modality config (e.g. examples/SO100/so100_config.py) instead."
        ) from exc


@dataclass
class ServerConfig:
    """Configuration for running the GR00T inference server."""

    # Gr00t policy configs
    model_path: str | None = None
    """Path to the model checkpoint directory"""

    embodiment_tag: str = "new_embodiment"
    """Embodiment tag (name or value, case-insensitive). Run with --help to see known tags."""

    device: str = "cuda"
    """Device to run the model on"""

    inference_mode: Literal["tensorrt", "pytorch"] = "tensorrt"
    """Online model backend. TensorRT builds and verifies missing/stale engines before serving."""

    recap_condition: Literal["positive", "negative", "unconditional"] = "positive"
    """Default inference condition for RECAP checkpoints; ignored by ordinary checkpoints."""

    trt_engine_path: str | None = None
    """Managed engine directory (default: <checkpoint>/trt_online/<embodiment>/engines)."""

    trt_workspace: int = 8192
    """TensorRT builder workspace in MB; used on cache misses."""

    trt_execution_profile: Literal["auto", "baseline", "optimized"] = "auto"
    """Auto enables optimized BF16 execution with RTC; RECAP checkpoints retain baseline."""

    trt_vit_precision: Literal["bf16", "fp32"] = "bf16"
    """Unquantized ViT precision. FP32 retains the previous conservative export."""

    trt_image_size: tuple[int, int] = (480, 640)
    """Raw RGB height and width for synthetic export/verify. Match the online camera layout."""

    trt_build_on_first_observation: bool = False
    """TRT-only: build from the first real observation instead of synthetic inputs."""

    # Replay policy configs
    dataset_path: str | None = None
    """Path to the dataset for replay trajectory"""

    modality_config_path: str | None = None
    """Path to the modality configuration file"""

    execution_horizon: int | None = None
    """Policy execution horizon during inference. Required when --dataset-path is set (ReplayPolicy)."""

    # Server configs
    host: str = "0.0.0.0"
    """Host address for the server"""

    port: int = DEFAULT_MODEL_SERVER_PORT
    """Port number for the server"""

    strict: bool = True
    """Whether to enforce strict input and output validation"""

    shared_camera_crop: bool = False
    """Reuse the first camera's deterministic eval crop across all camera views."""

    opencv_threads: int = 1
    """OpenCV CPU threads for image preprocessing; 0 disables its parallel workers."""

    inference_cache: bool = True
    """Reuse deterministic image plans and static prompt/token metadata at inference."""

    use_sim_policy_wrapper: bool = False
    """Whether to use the sim policy wrapper"""


def _configure_offline_loading() -> None:
    """Enable the repository's cache-first and no-network Hugging Face path."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    import gr00t

    gr00t._patch_hf_local_first()
    gr00t._patch_mistral()


def _validate_complete_trt_bundle(engine_dir: str) -> None:
    """Require every full-pipeline engine, accepting the legacy ViT filename."""
    engine_path = Path(engine_dir)
    if not engine_path.is_dir():
        raise FileNotFoundError(f"TensorRT engine directory does not exist: {engine_path}")

    missing = []
    for component in FULL_PIPELINE_COMPONENTS:
        if component.engine == "vit.engine":
            present = (engine_path / "vit.engine").is_file() or (
                engine_path / "vit_bf16.engine"
            ).is_file()
        else:
            present = (engine_path / component.engine).is_file()
        if not present:
            missing.append(component.engine)

    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(
            f"Incomplete full-pipeline TensorRT bundle in {engine_path}: missing {names}. "
            "Rebuild it with scripts/deployment/build_trt_pipeline.py "
            "--export-mode full_pipeline."
        )


def _enable_tensorrt(policy: Gr00tPolicy, config: ServerConfig):
    """Attach TensorRT engines and return their cleanup function."""
    if config.trt_engine_path is None:
        return None
    if not str(config.device).startswith("cuda"):
        raise ValueError("TensorRT inference requires --device cuda or cuda:<index>")
    mode = InferenceMode(config.trt_mode)
    if mode is InferenceMode.n17_full_pipeline:
        _validate_complete_trt_bundle(config.trt_engine_path)

    deployment_dir = Path(__file__).resolve().parents[2] / "scripts" / "deployment"
    if str(deployment_dir) not in sys.path:
        sys.path.insert(0, str(deployment_dir))
    from trt_model_forward import close_tensorrt_engines, setup_tensorrt_engines

    setup_tensorrt_engines(policy, config.trt_engine_path, mode=mode)
    return close_tensorrt_engines


def main(config: ServerConfig):
    import cv2

    if config.opencv_threads < 0:
        raise ValueError("opencv_threads must be non-negative")
    cv2.setNumThreads(config.opencv_threads)
    config.embodiment_tag = EmbodimentTag.resolve(config.embodiment_tag)
    print("Starting GR00T inference server...")
    print(f"  Embodiment tag: {config.embodiment_tag}")
    print(f"  Model path: {config.model_path}")
    print(f"  Device: {config.device}")
    print(f"  Host: {config.host}")
    print(f"  Port: {config.port}")
    trt_engine_path = None
    trt_policy = None

    # Create and start the server
    if config.model_path is not None:
        # check if the model path exists
        if config.model_path.startswith("/") and not os.path.exists(config.model_path):
            raise FileNotFoundError(f"Model path {config.model_path} does not exist")
        print(f"  Inference mode: {config.inference_mode}")
        if config.inference_mode == "tensorrt":
            from gr00t.deployment.online_trt import prepare_trt_engines

            if not config.trt_build_on_first_observation:
                trt_engine_path = prepare_trt_engines(
                    config.model_path,
                    config.embodiment_tag.value,
                    config.device,
                    engine_dir=config.trt_engine_path,
                    workspace=config.trt_workspace,
                    image_size=config.trt_image_size,
                    shared_camera_crop=config.shared_camera_crop,
                    execution_profile=config.trt_execution_profile,
                    vit_precision=config.trt_vit_precision,
                )
        if config.inference_mode == "tensorrt":
            if config.trt_build_on_first_observation:
                from gr00t.deployment.lazy_trt import (
                    DeferredTensorRTPolicy,
                    load_checkpoint_contract,
                )

                modality_configs, metadata = load_checkpoint_contract(
                    config.model_path, config.embodiment_tag.value
                )

                def load_gpu_policy(image_sizes):
                    nonlocal trt_engine_path, trt_policy
                    trt_engine_path = prepare_trt_engines(
                        config.model_path,
                        config.embodiment_tag.value,
                        config.device,
                        engine_dir=config.trt_engine_path,
                        workspace=config.trt_workspace,
                        image_sizes=image_sizes,
                        shared_camera_crop=config.shared_camera_crop,
                        execution_profile=config.trt_execution_profile,
                        vit_precision=config.trt_vit_precision,
                    )
                    loaded_policy = Gr00tPolicy(
                        embodiment_tag=config.embodiment_tag,
                        model_path=config.model_path,
                        device=config.device,
                        strict=config.strict,
                        shared_camera_crop=config.shared_camera_crop,
                        inference_cache=config.inference_cache,
                    )
                    loaded_policy.recap_condition = config.recap_condition
                    trt_policy = loaded_policy
                    from scripts.deployment.trt.trt_model_forward import setup_tensorrt_engines

                    setup_tensorrt_engines(loaded_policy, str(trt_engine_path))
                    return loaded_policy

                policy = DeferredTensorRTPolicy(
                    modality_configs,
                    metadata,
                    strict=config.strict,
                    load=load_gpu_policy,
                )
                trt_policy = policy
            else:
                policy = Gr00tPolicy(
                    embodiment_tag=config.embodiment_tag,
                    model_path=config.model_path,
                    device=config.device,
                    strict=config.strict,
                    shared_camera_crop=config.shared_camera_crop,
                    inference_cache=config.inference_cache,
                )
                policy.recap_condition = config.recap_condition
                trt_policy = policy
        else:
            policy = Gr00tPolicy(
                embodiment_tag=config.embodiment_tag,
                model_path=config.model_path,
                device=config.device,
                strict=config.strict,
                shared_camera_crop=config.shared_camera_crop,
                inference_cache=config.inference_cache,
            )
            policy.recap_condition = config.recap_condition
    elif config.dataset_path is not None:
        if config.execution_horizon is None:
            raise ValueError(
                "--execution-horizon is required when --dataset-path is set "
                "(ReplayPolicy needs a positive integer to advance episodes)."
            )
        if config.execution_horizon <= 0:
            raise ValueError(
                f"--execution-horizon must be positive; got {config.execution_horizon}."
            )

        modality_configs: dict[str, ModalityConfig] | None = None
        if config.modality_config_path is not None:
            config_path = Path(config.modality_config_path)
            if config_path.suffix == ".py":
                # The .py file is expected to call register_modality_config()
                # as an import side-effect; resolution falls through to
                # MODALITY_CONFIGS below.
                sys.path.append(str(config_path.parent))
                importlib.import_module(config_path.stem)
                print(f"Loaded modality config: {config_path}")
            elif config_path.suffix == ".json":
                modality_configs = _load_json_modality_configs(config_path)
            else:
                raise ValueError(
                    f"Unsupported modality config format: {config_path.suffix}. Use .py or .json"
                )

        # For .py configs (or no config path), look up from the registry
        if modality_configs is None:
            from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

            modality_configs = MODALITY_CONFIGS.get(config.embodiment_tag.value)
            if modality_configs is None:
                raise ValueError(
                    f"No built-in modality config for embodiment tag "
                    f"'{config.embodiment_tag.name}' (value='{config.embodiment_tag.value}'). "
                    f"Available tags: {sorted(MODALITY_CONFIGS.keys())}. "
                    f"Please provide --modality-config-path (JSON or .py) "
                    f"when using this tag with ReplayPolicy."
                )
        policy = ReplayPolicy(
            dataset_path=config.dataset_path,
            modality_configs=modality_configs,
            execution_horizon=config.execution_horizon,
            strict=config.strict,
        )
    else:
        raise ValueError("Either model_path or dataset_path must be provided")

    try:
        if trt_policy is not None and not config.trt_build_on_first_observation:
            from scripts.deployment.trt.trt_model_forward import setup_tensorrt_engines

            setup_tensorrt_engines(trt_policy, str(trt_engine_path))
            print("Online inference backend ready: TensorRT (baseline full pipeline)", flush=True)

        if config.use_sim_policy_wrapper:
            from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper

            policy = Gr00tSimPolicyWrapper(policy)

        with PolicyServer(
            policy=policy,
            host=config.host,
            port=config.port,
        ) as server:
            try:
                server.run()
            except KeyboardInterrupt:
                print("\nShutting down server...")
    finally:
        loaded_trt_policy = (
            getattr(trt_policy, "loaded_policy", trt_policy) if trt_policy is not None else None
        )
        if loaded_trt_policy is not None:
            from scripts.deployment.trt.trt_model_forward import close_tensorrt_engines

            close_tensorrt_engines(loaded_trt_policy)


if __name__ == "__main__":
    config = tyro.cli(ServerConfig)
    main(config)
