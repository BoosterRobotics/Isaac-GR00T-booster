from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from gr00t.deployment import online_trt
import pytest


@pytest.fixture
def build_environment(tmp_path, monkeypatch):
    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"weights")
    runtime = {"gpu": "test GPU", "tensorrt": "test"}
    monkeypatch.setattr(online_trt, "_runtime_info", lambda device: runtime.copy())
    calls = []

    def build(command, *, cwd, check):
        calls.append(command)
        assert check is True
        assert cwd == online_trt._ROOT
        engines = Path(command[command.index("--output-dir") + 1]) / "engines"
        engines.mkdir()
        profile = command[command.index("--execution-profile") + 1]
        for name in online_trt._required_files(profile):
            (engines / name).write_bytes(b"engine")
        (engines / "export_metadata.json").write_text(
            json.dumps(
                {
                    "batch_size": 1,
                    "export_mode": "full_pipeline",
                    "execution_profile": profile,
                    "precision": "bf16",
                    "vit_precision": command[command.index("--vit-precision") + 1],
                    "quantization": "none",
                    "optimized_action_head": profile == "optimized",
                    "action_head_format_version": 1,
                }
            )
        )
        (engines / "verification.json").write_text(
            json.dumps({"cosine": 0.9995, "rtc_verified": "--verify-rtc" in command})
        )

    monkeypatch.setattr(online_trt.subprocess, "run", build)
    return SimpleNamespace(model=model, calls=calls, build=build, runtime=runtime)


def prepare(environment, **kwargs):
    return online_trt.prepare_trt_engines(
        str(environment.model), "new_embodiment", "cuda:0", **kwargs
    )


def test_missing_engines_build_once_then_reuse(build_environment, capsys):
    environment = build_environment
    engines = prepare(environment, shared_camera_crop=True)
    assert engines == environment.model / "trt_online/new_embodiment/engines"
    assert (engines / "online_build.json").is_file()
    assert "TRT cache miss:" in capsys.readouterr().out
    assert prepare(environment, shared_camera_crop=True) == engines
    output = capsys.readouterr().out
    assert "Reusing verified TensorRT engines; no export or compilation needed." in output
    assert "TRT cache miss:" not in output
    assert len(environment.calls) == 1
    command = environment.calls[0]
    assert command[:3] == [sys.executable, "-m", "scripts.deployment.build_trt_pipeline"]
    assert "--synthetic-observation" in command
    assert "--shared-camera-crop" in command
    assert command[command.index("--steps") + 1] == "export,build,verify"
    assert command[command.index("--execution-profile") + 1] == "optimized"
    assert "--verify-rtc" in command
    assert command[command.index("--vit-precision") + 1] == "bf16"
    assert command[command.index("--device") + 1] == "cuda:0"
    assert "--dataset-path" not in command


def test_vit_precision_switch_rebuilds_then_reuses_verified_bundle(build_environment):
    engines = prepare(build_environment)
    manifest = json.loads((engines / "online_build.json").read_text())
    assert manifest["identity"]["vit_precision"] == "bf16"
    prepare(build_environment, vit_precision="fp32")
    assert len(build_environment.calls) == 2
    command = build_environment.calls[-1]
    assert command[command.index("--vit-precision") + 1] == "fp32"
    prepare(build_environment, vit_precision="fp32")
    assert len(build_environment.calls) == 2
    prepare(build_environment)
    assert len(build_environment.calls) == 3


def test_mismatched_vit_precision_is_never_published(build_environment, monkeypatch):
    def build(command, **kwargs):
        build_environment.build(command, **kwargs)
        root = Path(command[command.index("--output-dir") + 1])
        metadata_path = root / "engines/export_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["vit_precision"] = "fp32"
        metadata_path.write_text(json.dumps(metadata))

    monkeypatch.setattr(online_trt.subprocess, "run", build)
    with pytest.raises(ValueError, match="full-pipeline bundle"):
        prepare(build_environment)
    assert not list(build_environment.model.rglob("online_build.json"))


def test_invalid_vit_precision_fails_before_build(build_environment):
    with pytest.raises(ValueError, match="ViT precision"):
        prepare(build_environment, vit_precision="fp8")
    assert not build_environment.calls


@pytest.mark.parametrize("field", ["checkpoint_files", "source_files", "runtime"])
def test_cache_reports_changed_identity_field(build_environment, capsys, field):
    engines = prepare(build_environment)
    manifest_path = engines / "online_build.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["identity"][field] = None
    manifest_path.write_text(json.dumps(manifest))
    capsys.readouterr()
    prepare(build_environment)
    assert f"build identity changed: {field}." in capsys.readouterr().out
    assert len(build_environment.calls) == 2


def test_checkpoint_timestamp_change_reports_rebuild_reason(build_environment, capsys):
    prepare(build_environment)
    weights = build_environment.model / "model.safetensors"
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    capsys.readouterr()
    prepare(build_environment)
    assert "build identity changed: checkpoint_files." in capsys.readouterr().out
    assert len(build_environment.calls) == 2


def test_engine_timestamp_change_reports_rebuild_reason(build_environment, capsys):
    engines = prepare(build_environment)
    engine = engines / "llm_bf16.engine"
    stat = engine.stat()
    os.utime(engine, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    capsys.readouterr()
    prepare(build_environment)
    assert "engine bundle file sizes or modification times changed" in capsys.readouterr().out
    assert len(build_environment.calls) == 2


def test_mixed_camera_sizes_reach_build_and_invalidate_cache(build_environment):
    sizes = {"ego_view": (448, 544), "wrist_left": (508, 676), "wrist_right": (508, 676)}
    engines = prepare(build_environment, image_sizes=sizes)
    command = build_environment.calls[0]
    payload = command[command.index("--synthetic-image-sizes-json") + 1]
    expected = {key: list(size) for key, size in sizes.items()}
    assert json.loads(payload) == expected
    manifest = json.loads((engines / "online_build.json").read_text())
    assert manifest["identity"]["camera_image_sizes"] == expected
    prepare(build_environment, image_sizes=dict(reversed(list(sizes.items()))))
    assert len(build_environment.calls) == 1
    prepare(build_environment, image_sizes={**sizes, "wrist_left": (480, 640)})
    assert len(build_environment.calls) == 2
    prepare(build_environment)
    assert len(build_environment.calls) == 3


@pytest.mark.parametrize(
    "change", ["weight", "gpu", "crop", "image", "missing", "partial", "manifest"]
)
def test_cache_invalidated_when_contract_changes(build_environment, change):
    environment = build_environment
    engines = prepare(environment)
    kwargs = {}
    if change == "weight":
        (environment.model / "model.safetensors").write_bytes(b"new weights")
    elif change == "gpu":
        environment.runtime["gpu"] = "different GPU"
    elif change == "crop":
        kwargs["shared_camera_crop"] = True
    elif change == "image":
        kwargs["image_size"] = (720, 1280)
    elif change == "missing":
        (engines / "dit_bf16.engine").unlink()
    elif change == "partial":
        (engines / "dit_bf16.engine").write_bytes(b"")
    else:
        (engines / "online_build.json").write_text("invalid JSON")
    prepare(environment, **kwargs)
    assert len(environment.calls) == 2


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("export_metadata.json", []),
        ("export_metadata.json", None),
        ("verification.json", []),
        ("verification.json", {}),
        ("verification.json", {"cosine": True}),
    ],
)
def test_malformed_cache_metadata_rebuilds(build_environment, filename, payload):
    environment = build_environment
    engines = prepare(environment)
    (engines / filename).write_text(json.dumps(payload))
    prepare(environment)
    assert len(environment.calls) == 2


@pytest.mark.parametrize(
    ("key", "value"),
    [("precision", "fp16"), ("quantization", "fp8"), ("optimized_action_head", False)],
)
def test_incompatible_bundle_metadata_rebuilds(build_environment, key, value):
    environment = build_environment
    engines = prepare(environment)
    metadata_path = engines / "export_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[key] = value
    metadata_path.write_text(json.dumps(metadata))
    prepare(environment)
    assert len(environment.calls) == 2


def test_build_failure_keeps_previous_bundle_and_does_not_publish(build_environment, monkeypatch):
    environment = build_environment
    engines = prepare(environment)
    old_manifest = (engines / "online_build.json").read_text()
    environment.runtime["gpu"] = "new GPU"

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(online_trt.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="server will not start"):
        prepare(environment)
    assert (engines / "online_build.json").read_text() == old_manifest
    assert not list(engines.parent.glob(".trt-build-*"))


@pytest.mark.parametrize("cosine", [0.99, 0.5, float("nan"), float("inf"), True])
def test_unverified_build_is_never_cached(build_environment, monkeypatch, cosine):
    environment = build_environment

    def build(command, **kwargs):
        environment.build(command, **kwargs)
        root = Path(command[command.index("--output-dir") + 1])
        (root / "engines/verification.json").write_text(json.dumps({"cosine": cosine}))

    monkeypatch.setattr(online_trt.subprocess, "run", build)
    with pytest.raises(ValueError, match="accuracy verification"):
        prepare(environment)
    assert not list(environment.model.rglob("online_build.json"))


def test_changed_checkpoint_during_build_is_not_published(build_environment, monkeypatch):
    environment = build_environment

    def build(command, **kwargs):
        environment.build(command, **kwargs)
        (environment.model / "model.safetensors").write_bytes(b"changed during build")

    monkeypatch.setattr(online_trt.subprocess, "run", build)
    with pytest.raises(RuntimeError, match="changed during TRT build"):
        prepare(environment)
    assert not list(environment.model.rglob("online_build.json"))


def test_concurrent_startup_only_builds_once(build_environment, monkeypatch):
    environment = build_environment

    def build(command, **kwargs):
        time.sleep(0.05)
        environment.build(command, **kwargs)

    monkeypatch.setattr(online_trt.subprocess, "run", build)
    with ThreadPoolExecutor(max_workers=2) as executor:
        paths = list(executor.map(lambda _: prepare(environment), range(2)))
    assert paths[0] == paths[1]
    assert len(environment.calls) == 1


def test_custom_directory_and_checkpoint_protection(build_environment, tmp_path):
    environment = build_environment
    custom = tmp_path / "dedicated-engines"
    assert prepare(environment, engine_dir=str(custom)) == custom
    with pytest.raises(ValueError, match="replace the checkpoint"):
        prepare(environment, engine_dir=str(environment.model))
    processor = environment.model / "processor"
    processor.mkdir()
    (processor / "processor_config.json").write_text("{}")
    with pytest.raises(ValueError, match="unmanaged files"):
        prepare(environment, engine_dir=str(processor))
    assert (processor / "processor_config.json").is_file()
    regular_file = tmp_path / "not-a-directory"
    regular_file.write_text("keep")
    with pytest.raises(ValueError, match="not a file"):
        prepare(environment, engine_dir=str(regular_file))
    assert regular_file.read_text() == "keep"


def test_cpu_requires_explicit_pytorch():
    with pytest.raises(ValueError, match="--inference-mode pytorch"):
        online_trt._runtime_info("cpu")


def test_explicit_baseline_remains_available_and_invalidates_optimized_cache(build_environment):
    engines = prepare(build_environment)
    assert (engines / "dit_cross_kv_bf16.engine").is_file()
    prepare(build_environment, execution_profile="baseline")
    command = build_environment.calls[-1]
    assert command[command.index("--execution-profile") + 1] == "baseline"
    assert "--verify-rtc" not in command
    assert not (engines / "dit_cross_kv_bf16.engine").exists()
    prepare(build_environment)
    assert len(build_environment.calls) == 3


def test_auto_keeps_recap_on_baseline_and_rejects_forced_optimized(build_environment):
    (build_environment.model / "config.json").write_text('{"recap_enabled": true}')
    prepare(build_environment)
    command = build_environment.calls[0]
    assert command[command.index("--execution-profile") + 1] == "baseline"
    with pytest.raises(ValueError, match="RECAP.*baseline"):
        prepare(build_environment, execution_profile="optimized")
    assert len(build_environment.calls) == 1


@pytest.mark.parametrize("filename", [*online_trt._OPTIMIZED_FILES, "verification.json"])
def test_incomplete_optimized_or_missing_rtc_verification_rebuilds(build_environment, filename):
    engines = prepare(build_environment)
    if filename == "verification.json":
        (engines / filename).write_text('{"cosine": 0.9995, "rtc_verified": false}')
    else:
        (engines / filename).unlink()
    prepare(build_environment)
    assert len(build_environment.calls) == 2


def test_invalid_online_profile_fails_before_build(build_environment):
    with pytest.raises(ValueError, match="execution profile"):
        prepare(build_environment, execution_profile="typo")
    assert not build_environment.calls
