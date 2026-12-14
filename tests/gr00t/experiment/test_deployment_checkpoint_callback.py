import json
from pathlib import Path
from types import SimpleNamespace

from gr00t.experiment.utils import DeploymentCheckpointCallback
from transformers.trainer_callback import TrainerControl


def _make_resumable_checkpoint(path: Path) -> None:
    path.mkdir(parents=True)
    for filename in (
        "config.json",
        "embodiment_id.json",
        "processor_config.json",
        "statistics.json",
    ):
        (path / filename).write_text("{}\n", encoding="utf-8")
    shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    for index, filename in enumerate(shards):
        (path / filename).write_bytes(f"weights-{index}".encode())
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": shards[0], "b": shards[1]}}),
        encoding="utf-8",
    )
    (path / "optimizer.pt").write_bytes(b"resume-only")
    (path / "trainer_state.json").write_text("{}\n", encoding="utf-8")


def test_deployment_callback_publishes_only_inference_files(tmp_path):
    source = tmp_path / "checkpoint-100000"
    _make_resumable_checkpoint(source)
    callback = DeploymentCheckpointCallback(interval_steps=100_000)

    callback.on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(global_step=100_000),
        TrainerControl(),
    )

    destination = tmp_path / "deploy" / "checkpoint-100000"
    assert (destination / "DEPLOY_READY").is_file()
    assert "resumable=false" in (destination / "DEPLOY_READY").read_text(encoding="utf-8")
    assert not (destination / "optimizer.pt").exists()
    assert not (destination / "trainer_state.json").exists()
    assert (destination / "model.safetensors.index.json").is_file()
    assert (destination / "model-00001-of-00002.safetensors").stat().st_ino == (
        source / "model-00001-of-00002.safetensors"
    ).stat().st_ino

    # Publishing is idempotent once the atomic ready marker exists.
    callback.on_save(
        SimpleNamespace(output_dir=str(tmp_path)),
        SimpleNamespace(global_step=100_000),
        TrainerControl(),
    )
