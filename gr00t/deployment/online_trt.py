"""Build and reuse a verified, checkpoint-local TensorRT bundle before serving requests."""

import fcntl
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Literal

from gr00t.deployment.modes import FULL_PIPELINE_COMPONENTS
from gr00t.deployment.observation import parse_camera_image_sizes


_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = "online_build.json"
_MIN_COSINE = 0.99
_REQUIRED_FILES = tuple(component.engine for component in FULL_PIPELINE_COMPONENTS) + (
    "export_metadata.json",
    "verification.json",
)
_OPTIMIZED_FILES = ("dit_cross_kv_bf16.engine", "action_head_constants.pt")


def _required_files(execution_profile: str) -> tuple[str, ...]:
    return _REQUIRED_FILES + (_OPTIMIZED_FILES if execution_profile == "optimized" else ())


def _resolve_execution_profile(model_dir: Path, requested: str) -> str:
    if requested not in {"auto", "baseline", "optimized"}:
        raise ValueError("TRT execution profile must be auto, baseline, or optimized")
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("recap_enabled", False):
        if requested == "optimized":
            raise ValueError("RECAP checkpoints require --trt-execution-profile baseline")
        return "baseline"
    return "optimized" if requested == "auto" else requested


def _file_records(paths, root: Path) -> list[dict]:
    records = []
    for path in sorted(paths):
        stat = path.stat()
        records.append(
            {
                "path": str(path.relative_to(root)),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return records


def _runtime_info(device: str) -> dict:
    import torch

    if torch.device(device).type != "cuda":
        raise ValueError("TensorRT requires a CUDA device; use --inference-mode pytorch for CPU")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; TensorRT cannot start")
    try:
        import tensorrt
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT is not installed in this Python environment. Activate the platform's "
            "deployment environment, or explicitly pass --inference-mode pytorch."
        ) from exc
    torch.cuda.set_device(torch.device(device).index or 0)
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "gpu": properties.name,
        "compute_capability": [properties.major, properties.minor],
        "platform": [sys.platform, platform.machine()],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "tensorrt": tensorrt.__version__,
    }


def _build_identity(
    model_dir,
    embodiment,
    runtime,
    image_size,
    shared_camera_crop,
    image_sizes=None,
    execution_profile="optimized",
    vit_precision="bf16",
) -> dict:
    checkpoint_files = {
        path
        for pattern in ("*.json", "*.safetensors", "*.bin", "processor/*.json")
        for path in model_dir.glob(pattern)
        if path.is_file()
    }
    source_files = {
        *(_ROOT / "gr00t").rglob("*.py"),
        *(_ROOT / "scripts" / "deployment" / "trt").glob("*.py"),
        _ROOT / "scripts" / "deployment" / "build_trt_pipeline.py",
    }
    return {
        "schema_version": 2,
        "model_path": str(model_dir),
        "checkpoint_files": _file_records(checkpoint_files, model_dir),
        "source_files": _file_records(source_files, _ROOT),
        "embodiment_tag": embodiment,
        "runtime": runtime,
        "image_size": list(image_size),
        "camera_image_sizes": (
            {key: list(size) for key, size in image_sizes.items()}
            if image_sizes is not None
            else None
        ),
        "shared_camera_crop": shared_camera_crop,
        "export_mode": "full_pipeline",
        "execution_profile": execution_profile,
        "vit_precision": vit_precision,
        "verify_rtc": execution_profile == "optimized",
        "quantization": "none",
        "batch_size": 1,
    }


def _bundle_records(engine_dir: Path, execution_profile: str, vit_precision: str) -> list[dict]:
    paths = [engine_dir / name for name in _required_files(execution_profile)]
    if any(not path.is_file() or path.stat().st_size == 0 for path in paths):
        raise ValueError(f"Incomplete TensorRT bundle: {engine_dir}")
    metadata = json.loads((engine_dir / "export_metadata.json").read_text())
    expected = {
        "batch_size": 1,
        "export_mode": "full_pipeline",
        "execution_profile": execution_profile,
        "precision": "bf16",
        "vit_precision": vit_precision,
        "quantization": "none",
        "optimized_action_head": execution_profile == "optimized",
    }
    if execution_profile == "optimized":
        expected["action_head_format_version"] = 1
    if not isinstance(metadata, dict) or any(
        metadata.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(
            f"Online TRT requires a batch-1 BF16 {execution_profile} full-pipeline bundle"
        )
    verification = json.loads((engine_dir / "verification.json").read_text())
    cosine = verification.get("cosine") if isinstance(verification, dict) else None
    if (
        isinstance(cosine, bool)
        or not isinstance(cosine, (int, float))
        or not math.isfinite(cosine)
        or cosine <= _MIN_COSINE
    ):
        raise ValueError(f"TRT bundle did not pass accuracy verification: cosine={cosine}")
    if execution_profile == "optimized" and verification.get("rtc_verified") is not True:
        raise ValueError("Optimized TRT bundle did not pass RTC verification")
    return _file_records(paths, engine_dir)


def _cache_miss_reason(engine_dir: Path, identity: dict) -> str | None:
    try:
        manifest = json.loads((engine_dir / _MANIFEST).read_text())
        cached_identity = manifest["identity"]
        if not isinstance(cached_identity, dict):
            return "invalid cached build identity"
        if cached_identity != identity:
            changed = sorted(
                key
                for key in cached_identity.keys() | identity.keys()
                if cached_identity.get(key) != identity.get(key)
            )
            return f"build identity changed: {', '.join(changed)}"
        if manifest["files"] != _bundle_records(
            engine_dir, identity["execution_profile"], identity["vit_precision"]
        ):
            return "engine bundle file sizes or modification times changed"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"missing or invalid cache: {exc}"
    return None


def prepare_trt_engines(
    model_path: str,
    embodiment_tag: str,
    device: str,
    *,
    engine_dir: str | None = None,
    workspace: int = 8192,
    image_size: tuple[int, int] = (480, 640),
    image_sizes: dict[str, tuple[int, int]] | None = None,
    shared_camera_crop: bool = False,
    execution_profile: Literal["auto", "baseline", "optimized"] = "auto",
    vit_precision: Literal["bf16", "fp32"] = "bf16",
) -> Path:
    """Compile on cache miss in a child process, before the server allocates its model."""
    model_dir = Path(model_path).expanduser().resolve()
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Online TRT requires a local checkpoint: {model_dir}/config.json")
    execution_profile = _resolve_execution_profile(model_dir, execution_profile)
    if vit_precision not in {"bf16", "fp32"}:
        raise ValueError("TRT ViT precision must be bf16 or fp32")
    print(
        f"Online TRT execution profile: {execution_profile} "
        f"(quantization: none, ViT: {vit_precision})",
        flush=True,
    )
    if workspace <= 0 or len(image_size) != 2 or any(size <= 0 for size in image_size):
        raise ValueError("TRT workspace and raw image dimensions must be positive")
    if image_sizes is not None:
        image_sizes = parse_camera_image_sizes(json.dumps(image_sizes))
    runtime = _runtime_info(device)
    destination = (
        Path(engine_dir).expanduser().resolve()
        if engine_dir is not None
        else model_dir / "trt_online" / embodiment_tag / "engines"
    )
    if destination == model_dir or model_dir.is_relative_to(destination):
        raise ValueError("TRT engine directory must not contain or replace the checkpoint")
    if destination.exists() and not destination.is_dir():
        raise ValueError("TRT engine path must be a dedicated directory, not a file")
    if destination.exists() and any(
        path.name not in {*_REQUIRED_FILES, *_OPTIMIZED_FILES, _MANIFEST}
        for path in destination.iterdir()
    ):
        raise ValueError(
            "TRT engine directory contains unmanaged files; choose a dedicated directory"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.lock").open("a") as lock_file:
        print(f"Checking online TRT cache: {destination}", flush=True)
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        identity = _build_identity(
            model_dir,
            embodiment_tag,
            runtime,
            image_size,
            shared_camera_crop,
            image_sizes,
            execution_profile,
            vit_precision,
        )
        miss_reason = _cache_miss_reason(destination, identity)
        if miss_reason is None:
            print("Reusing verified TensorRT engines; no export or compilation needed.", flush=True)
            return destination
        print(
            f"TRT cache miss: {miss_reason}. Exporting, compiling, and verifying before serving.",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix=".trt-build-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            log_path = destination.parent / f"{destination.name}-build.log"
            command = [
                sys.executable,
                "-m",
                "scripts.deployment.build_trt_pipeline",
                "--model-path",
                str(model_dir),
                "--embodiment-tag",
                embodiment_tag,
                "--output-dir",
                str(staging),
                "--log-file",
                str(log_path),
                "--device",
                device,
                "--export-mode",
                "full_pipeline",
                "--execution-profile",
                execution_profile,
                "--quantization",
                "none",
                "--vit-precision",
                vit_precision,
                "--batch-size",
                "1",
                "--workspace",
                str(workspace),
                "--synthetic-observation",
                "--synthetic-image-size",
                *(str(size) for size in image_size),
                "--steps",
                "export,build,verify",
                "--verify-min-cosine",
                str(_MIN_COSINE),
            ]
            if shared_camera_crop:
                command.append("--shared-camera-crop")
            if execution_profile == "optimized":
                command.append("--verify-rtc")
            if image_sizes is not None:
                command.extend(
                    ["--synthetic-image-sizes-json", json.dumps(image_sizes, sort_keys=True)]
                )
            try:
                subprocess.run(command, cwd=_ROOT, check=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    f"Automatic TRT build failed; server will not start. See {log_path}. "
                    "Use --inference-mode pytorch only if you explicitly want PyTorch."
                ) from exc
            built = staging / "engines"
            files = _bundle_records(built, execution_profile, vit_precision)
            if (
                _build_identity(
                    model_dir,
                    embodiment_tag,
                    runtime,
                    image_size,
                    shared_camera_crop,
                    image_sizes,
                    execution_profile,
                    vit_precision,
                )
                != identity
            ):
                raise RuntimeError(
                    "Checkpoint or source changed during TRT build; restart the server"
                )
            (built / _MANIFEST).write_text(
                json.dumps({"identity": identity, "files": files}, indent=2)
            )
            previous = staging / "previous-engines"
            if destination.exists():
                destination.rename(previous)
            try:
                built.rename(destination)
            except BaseException:
                if previous.exists():
                    previous.rename(destination)
                raise
        print(f"TensorRT engines ready: {destination}", flush=True)
        return destination
