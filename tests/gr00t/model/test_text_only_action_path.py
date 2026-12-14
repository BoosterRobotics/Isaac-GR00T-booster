# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gr00t.model.modules.dit import AlternateVLDiT
import torch


def test_alternate_vl_dit_is_finite_without_image_tokens():
    model = AlternateVLDiT(
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        num_layers=4,
        dropout=0.0,
        num_embeds_ada_norm=1000,
        max_num_positional_embeddings=16,
        final_dropout=False,
        positional_embeddings=None,
        interleave_self_attention=True,
        cross_attention_dim=8,
        attend_text_every_n_blocks=2,
    ).eval()
    batch_size = 2
    text_length = 7

    output = model(
        hidden_states=torch.randn(batch_size, 5, 8),
        encoder_hidden_states=torch.randn(batch_size, text_length, 8),
        timestep=torch.tensor([1, 2]),
        encoder_attention_mask=torch.ones(batch_size, text_length, dtype=torch.bool),
        image_mask=torch.zeros(batch_size, text_length, dtype=torch.bool),
        backbone_attention_mask=torch.ones(batch_size, text_length, dtype=torch.bool),
    )

    assert output.shape == (batch_size, 5, 8)
    assert torch.isfinite(output).all()
