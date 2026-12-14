# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
import torch
from transformers.feature_extraction_utils import BatchFeature


class _FakeQwenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_token_id=99)
        self.last_kwargs = None

    @property
    def model(self):
        return self

    def forward(self, **kwargs):
        self.last_kwargs = kwargs
        input_ids = kwargs["input_ids"]
        features = torch.zeros((*input_ids.shape, 8), dtype=torch.float32)
        return SimpleNamespace(last_hidden_state=features)


def test_qwen3_backbone_accepts_text_only_batch():
    backbone = Qwen3Backbone.__new__(Qwen3Backbone)
    torch.nn.Module.__init__(backbone)
    backbone.model = _FakeQwenModel()
    backbone.eval()
    vl_input = BatchFeature(
        data={
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        }
    )

    output = backbone(vl_input)

    assert "pixel_values" not in backbone.model.last_kwargs
    assert "image_grid_thw" not in backbone.model.last_kwargs
    assert not output.image_mask.any()
    assert output.backbone_attention_mask.all()
