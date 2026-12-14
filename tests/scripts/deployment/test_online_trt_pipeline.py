import io
import json
import sys
from types import SimpleNamespace

import pytest
from scripts.deployment import build_trt_pipeline as pipeline
import torch


@pytest.mark.parametrize("cosine", [0.5, 0.99, float("nan"), float("inf"), None, 0.9995])
def test_online_verification_threshold_is_a_startup_gate(tmp_path, monkeypatch, cosine):
    output = tmp_path / "deployment"
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    def export(config, onnx_dir, embodiment, log):
        target = output / "onnx"
        target.mkdir()
        (target / "model.onnx").write_bytes(b"onnx")

    def build(config, onnx_dir, engine_dir, log):
        target = output / "engines"
        target.mkdir()
        (target / "dit_bf16.engine").write_bytes(b"engine")

    monkeypatch.setattr(pipeline, "_run_export", export)
    monkeypatch.setattr(pipeline, "_run_build", build)
    monkeypatch.setattr(pipeline, "_run_verify", lambda *args: cosine)
    config = pipeline.PipelineConfig(
        model_path="test-checkpoint",
        embodiment_tag="NEW_EMBODIMENT",
        output_dir=str(output),
        steps="export,build,verify",
        synthetic_observation=True,
        verify_min_cosine=0.99,
    )
    if cosine == 0.9995:
        pipeline.main(config)
        assert json.loads((output / "engines/verification.json").read_text()) == {
            "cosine": cosine,
            "rtc_verified": False,
        }
    else:
        with pytest.raises(SystemExit) as error:
            pipeline.main(config)
        assert error.value.code == 1
        assert not (output / "engines/verification.json").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantization": "fp8", "steps": "export,build,verify"},
        {"steps": "all"},
        {"steps": "benchmark"},
    ],
)
def test_synthetic_pipeline_cannot_calibrate_or_benchmark(kwargs):
    with pytest.raises(ValueError, match="Synthetic"):
        pipeline.main(
            pipeline.PipelineConfig(model_path="test", synthetic_observation=True, **kwargs)
        )


def test_vit_precision_override_rejects_quantization_before_model_loading():
    with pytest.raises(ValueError, match="--quantization none"):
        pipeline.main(
            pipeline.PipelineConfig(model_path="test", quantization="fp8", vit_precision="bf16")
        )


@pytest.mark.parametrize("vit_precision", [None, "bf16", "fp32"])
def test_pipeline_forwards_identical_camera_sizes_to_export_and_verification(
    monkeypatch, vit_precision
):
    sizes = json.dumps(
        {"ego_view": [448, 544], "wrist_left": [508, 676], "wrist_right": [508, 676]}
    )
    captured = []

    def run(config):
        captured.append(config)
        return 0.9995

    monkeypatch.setitem(
        sys.modules,
        "trt.export_onnx_n1d7",
        SimpleNamespace(ExportConfig=SimpleNamespace, main=run),
    )
    monkeypatch.setitem(
        sys.modules,
        "trt.verify_n1d7_trt",
        SimpleNamespace(VerifyConfig=SimpleNamespace, main=run),
    )
    config = pipeline.PipelineConfig(
        model_path="test",
        synthetic_observation=True,
        synthetic_image_sizes_json=sizes,
        shared_camera_crop=True,
        verify_rtc=True,
        vit_precision=vit_precision,
    )
    pipeline._run_export(config, "onnx", "new_embodiment", io.StringIO())
    assert pipeline._run_verify(config, "engines", "new_embodiment", io.StringIO()) == 0.9995
    assert len(captured) == 2
    for stage in captured:
        assert stage.synthetic_image_sizes_json == sizes
        assert stage.synthetic_observation
        assert stage.shared_camera_crop
    assert captured[1].verify_rtc is True
    assert captured[0].vit_precision == vit_precision


@pytest.mark.parametrize("profile", ["baseline", "optimized"])
def test_online_profile_is_forwarded_to_export_and_rtc_only_to_verifier(monkeypatch, profile):
    captured = []

    def capture(config):
        captured.append(config)
        return 0.9995

    monkeypatch.setitem(
        sys.modules,
        "trt.export_onnx_n1d7",
        SimpleNamespace(ExportConfig=SimpleNamespace, main=capture),
    )
    monkeypatch.setitem(
        sys.modules,
        "trt.verify_n1d7_trt",
        SimpleNamespace(VerifyConfig=SimpleNamespace, main=capture),
    )
    config = pipeline.PipelineConfig(
        model_path="test", execution_profile=profile, verify_rtc=profile == "optimized"
    )
    pipeline._run_export(config, "onnx", "new_embodiment", io.StringIO())
    pipeline._run_verify(config, "engines", "new_embodiment", io.StringIO())
    assert captured[0].execution_profile == profile
    assert not hasattr(captured[0], "verify_rtc")
    assert captured[1].verify_rtc is (profile == "optimized")
