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

"""CPU-only oracle tests for the ViT ONNX export rotary path.

Covers two silent-failure risks in ``scripts/deployment/trt/export_onnx_n1d7.py``
whose only existing coverage is a backend-vs-backend cosine fingerprint (blind to
common-mode error):

- ``_apply_rotary_real`` re-implements the vision rotary application with
  real-valued ops. An independent closed-form (complex-arithmetic) oracle pins it,
  so a rotate-half / sign / precision drift is caught.
- The exporter freezes ``rot_pos_emb``-derived cos/sin built from a non-persistent
  ``inv_freq`` buffer. ``_assert_vision_rotary_matches_analytic`` must abort the
  export when that buffer drifts from the analytic value.

No checkpoint download or GPU is required.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch


DEPLOY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../scripts/deployment"))
if DEPLOY_DIR not in sys.path:
    sys.path.insert(0, DEPLOY_DIR)

export = pytest.importorskip("trt.export_onnx_n1d7")
qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
qwen3_vl_config = pytest.importorskip("transformers.models.qwen3_vl.configuration_qwen3_vl")


Qwen3VLVisionConfig = qwen3_vl_config.Qwen3VLVisionConfig
Qwen3VLVisionRotaryEmbedding = qwen3_vl.Qwen3VLVisionRotaryEmbedding


def test_optional_ort_check_skips_unsupported_bf16_numpy_interface(caplog):
    result = export.verify_onnx_with_ort(
        "unused.onnx",
        torch.nn.Identity(),
        {"pixel_values": torch.zeros(2, 4, dtype=torch.bfloat16)},
        ["output"],
    )
    assert result == {}
    assert "NumPy interface cannot carry BF16" in caplog.text
    assert "TensorRT verification stage" in caplog.text


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_vit_export_preserves_fp32_rotary_with_selected_weight_dtype(
    monkeypatch, tmp_path, precision
):
    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=32,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    vision = qwen3_vl.Qwen3VLVisionModel(config).to(torch.bfloat16)
    policy = SimpleNamespace(
        model=SimpleNamespace(
            backbone=SimpleNamespace(
                model=SimpleNamespace(
                    model=SimpleNamespace(visual=vision),
                    config=SimpleNamespace(vision_config=config),
                )
            )
        )
    )
    tensor_to = torch.Tensor.to
    randn = torch.randn

    def cpu_to(tensor, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor_to(tensor, *args, **kwargs)

    def cpu_randn(*args, **kwargs):
        kwargs["device"] = "cpu"
        return randn(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda module: module)
    monkeypatch.setattr(torch, "randn", cpu_randn)
    captured = []

    def capture(wrapper, inputs, path, **kwargs):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        assert next(wrapper.parameters()).dtype == dtype
        assert inputs[0].dtype == dtype
        assert wrapper._pos_embeds.dtype == dtype
        assert wrapper._rot_cos.dtype == torch.float32
        assert wrapper._rot_sin.dtype == torch.float32
        assert vision.rotary_pos_emb.inv_freq.dtype == torch.float32
        export._assert_vision_rotary_matches_analytic(vision, config)
        outputs = wrapper(*inputs)
        assert all(output.dtype == dtype and torch.isfinite(output).all() for output in outputs)
        captured.append(path)

    monkeypatch.setattr(torch.onnx, "export", capture)
    monkeypatch.setattr(export, "_consolidate_external_data", lambda path: None)
    monkeypatch.setattr(export, "verify_onnx_export", lambda path: None)
    monkeypatch.setattr(export, "verify_onnx_with_ort", lambda **kwargs: None)
    path = export.export_vit_to_onnx(
        policy,
        str(tmp_path),
        SimpleNamespace(grid_thw=torch.tensor([[1, 4, 4]]), pixel_values_shape=(16, 24)),
        precision_tag=precision,
    )
    assert captured == [str(tmp_path / f"vit_{precision}.onnx")]
    assert path == captured[0]


@pytest.mark.gpu
def test_bf16_vit_real_onnx_build_and_inference(tmp_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA unavailable")
    trt = pytest.importorskip("tensorrt")
    from scripts.deployment.trt.trt_torch import Engine

    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=32,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
    )
    vision = qwen3_vl.Qwen3VLVisionModel(config).to(device="cuda", dtype=torch.bfloat16)
    policy = SimpleNamespace(
        model=SimpleNamespace(
            backbone=SimpleNamespace(
                model=SimpleNamespace(
                    model=SimpleNamespace(visual=vision),
                    config=SimpleNamespace(vision_config=config),
                )
            )
        )
    )
    references = []
    pixels = torch.randn(16, 24, device="cuda", dtype=torch.bfloat16)

    def reference(wrapper):
        with torch.inference_mode():
            references.extend(output.clone() for output in wrapper(pixels))

    onnx_path = export.export_vit_to_onnx(
        policy,
        str(tmp_path),
        SimpleNamespace(grid_thw=torch.tensor([[1, 4, 4]]), pixel_values_shape=(16, 24)),
        precision_tag="bf16",
        pre_export_fn=reference,
    )
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    assert parser.parse_from_file(onnx_path), [
        str(parser.get_error(index)) for index in range(parser.num_errors)
    ]
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 0
    build_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024 * 1024)
    serialized = builder.build_serialized_network(network, build_config)
    assert serialized is not None
    engine_path = tmp_path / "vit.engine"
    engine_path.write_bytes(bytes(serialized))
    engine = Engine(str(engine_path))
    try:
        assert engine.dtype_of("pixel_values") == torch.bfloat16
        outputs = engine(pixels)
        for name, expected in zip(("image_embeds", "deepstack_features"), references):
            actual = outputs[name]
            assert actual.dtype == torch.bfloat16
            assert torch.isfinite(actual).all()
            cosine = torch.nn.functional.cosine_similarity(
                actual.float().flatten(), expected.float().flatten(), dim=0
            )
            assert cosine.item() > 0.99
    finally:
        engine.close()


# --- _apply_rotary_real closed-form parity --------------------------------


def _complex_oracle_apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Independent rotary application via complex multiplication (float64).

    The production path is ``out = x * cos + rotate_half(x) * sin`` with
    ``rotate_half(x) = [-x2, x1]``. For the vision embeddings (``emb =
    cat(freqs, freqs)``, so the two cos/sin halves are equal) that is exactly the
    complex product ``(x1 + i x2) * (cos + i sin)`` re-split into ``[real, imag]``
    -- a genuinely different implementation, so a shared bug cannot hide.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half].double()
    x2 = x[..., half:].double()
    c = cos[..., :half].double().unsqueeze(1)
    s = sin[..., :half].double().unsqueeze(1)
    z = torch.complex(x1, x2) * torch.complex(c, s)
    return torch.cat([z.real, z.imag], dim=-1)


def test_apply_rotary_real_matches_complex_oracle():
    torch.manual_seed(0)
    seq, heads, half = 7, 3, 4
    x = torch.randn(seq, heads, 2 * half)
    freqs = torch.randn(seq, half)
    emb = torch.cat([freqs, freqs], dim=-1)  # how the exporter builds cos/sin
    cos, sin = emb.cos(), emb.sin()

    got = export._apply_rotary_real(x, cos, sin).double()
    expected = _complex_oracle_apply_rotary(x, cos, sin)

    assert got.shape == x.shape
    # _apply_rotary_real computes in float32 (to match the exported path), while the
    # oracle is float64, so tolerate float32-level rounding rather than exact equality.
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_apply_rotary_real_identity_at_zero_angle():
    # cos=1, sin=0 (freqs=0) must be a no-op, whatever the rotate_half layout is.
    x = torch.randn(5, 2, 8)
    cos = torch.ones(5, 8)
    sin = torch.zeros(5, 8)
    assert torch.allclose(export._apply_rotary_real(x, cos, sin), x, atol=1e-6)


# --- export-time rotary analytic oracle -----------------------------------


def _vision_config() -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(hidden_size=32, num_heads=4)  # head_dim = 8


def _fake_vision(dim: int) -> torch.nn.Module:
    vision = torch.nn.Module()
    vision.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(dim)
    return vision


def test_rotary_oracle_passes_for_correct_inv_freq():
    cfg = _vision_config()
    dim = (cfg.hidden_size // cfg.num_heads) // 2
    vision = _fake_vision(dim)  # fresh module -> analytic inv_freq
    export._assert_vision_rotary_matches_analytic(vision, cfg)  # must not raise


def test_rotary_oracle_raises_on_corrupt_inv_freq():
    cfg = _vision_config()
    dim = (cfg.hidden_size // cfg.num_heads) // 2
    vision = _fake_vision(dim)
    rotary = vision.rotary_pos_emb
    rotary.inv_freq = rotary.inv_freq + 1.0  # drift from the analytic value
    with pytest.raises(RuntimeError, match="diverges from the analytic oracle"):
        export._assert_vision_rotary_matches_analytic(vision, cfg)


def test_rotary_oracle_raises_when_layout_missing():
    vision = torch.nn.Module()  # no rotary_pos_emb attribute at all
    with pytest.raises(RuntimeError, match="not found"):
        export._assert_vision_rotary_matches_analytic(vision, _vision_config())
