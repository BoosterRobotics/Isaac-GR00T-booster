# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
from gr00t.model.gr00t_n1d7.t2_motion_auxiliary import T2MotionAuxiliaryLoss
import torch


def _consistent_targets(batch_size: int = 2, horizon: int = 8):
    target = torch.zeros(batch_size, horizon, 132)
    velocity = torch.linspace(-0.5, 0.5, 31).expand(batch_size, horizon, 31).clone()
    time = torch.arange(horizon, dtype=torch.float32)[None, :, None]
    target[..., :31] = velocity[:, :1] * time / 50.0
    target[..., 62] = 1.0
    target[..., 65] = 1.0
    target[..., 68] = torch.arange(horizon, dtype=torch.float32) * 0.01
    target[..., 70] = torch.arange(horizon, dtype=torch.float32) * 0.002
    mask = torch.zeros_like(target)
    mask[..., :31] = 1.0
    mask[..., 62:71] = 1.0
    return target, velocity, mask


def test_t2_motion_auxiliary_losses_are_zero_for_exact_reconstruction():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=2)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    target, velocity, mask = _consistent_targets()

    metrics = module(target, target, velocity, mask)

    for key in (
        "motion_velocity_loss",
        "motion_root_height_loss",
        "motion_root_trajectory_loss",
        "motion_root_orientation_loss",
        "motion_root_angular_velocity_loss",
        "motion_fk_loss",
    ):
        torch.testing.assert_close(metrics[key], torch.zeros(()), atol=1.0e-7, rtol=0.0)


def test_t2_motion_auxiliary_uses_smooth_l1_for_outliers():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=2)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    target, velocity, mask = _consistent_targets(batch_size=1)
    reconstructed = target.clone()
    reconstructed[..., 70] += 2.0
    reconstructed.requires_grad_()

    metrics = module(reconstructed, target, velocity, mask)
    metrics["motion_root_height_loss"].backward()

    torch.testing.assert_close(metrics["motion_root_height_loss"], torch.tensor(1.5))
    assert reconstructed.grad is not None
    assert reconstructed.grad[..., 70].abs().max() <= 1.0


def test_t2_motion_auxiliary_losses_backpropagate_through_reconstruction():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=2)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    target, velocity, mask = _consistent_targets(batch_size=1)
    reconstructed = target.clone()
    reconstructed[..., 5] += 0.1
    reconstructed[..., 68] += 0.05
    reconstructed.requires_grad_()

    metrics = module(reconstructed, target, velocity, mask)
    loss = sum(
        metrics[key]
        for key in (
            "motion_velocity_loss",
            "motion_root_height_loss",
            "motion_root_trajectory_loss",
            "motion_root_orientation_loss",
            "motion_root_angular_velocity_loss",
            "motion_fk_loss",
        )
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert reconstructed.grad is not None
    assert torch.count_nonzero(reconstructed.grad) > 0


def test_t2_motion_auxiliary_root_orientation_losses_and_gradients():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=1)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    target, velocity, mask = _consistent_targets(batch_size=1)
    reconstructed = target.clone()
    yaw = torch.linspace(0.0, 0.2, reconstructed.shape[1])
    reconstructed[..., 62] = torch.cos(yaw)
    reconstructed[..., 63] = -torch.sin(yaw)
    reconstructed[..., 64] = torch.sin(yaw)
    reconstructed[..., 65] = torch.cos(yaw)
    reconstructed.requires_grad_()

    metrics = module(reconstructed, target, velocity, mask)
    orientation_loss = metrics["motion_root_orientation_loss"]
    angular_velocity_loss = metrics["motion_root_angular_velocity_loss"]
    root_aware_fk_loss = metrics["motion_fk_loss"]
    loss = orientation_loss + angular_velocity_loss + root_aware_fk_loss
    loss.backward()

    assert orientation_loss > 0
    assert angular_velocity_loss > 0
    assert root_aware_fk_loss > 0
    assert metrics["motion_root_orientation_rmse_deg"] > 0
    assert metrics["motion_root_angular_velocity_rmse_deg_s"] > 0
    assert reconstructed.grad is not None
    assert torch.count_nonzero(reconstructed.grad[..., 62:68]) > 0


def test_t2_motion_auxiliary_integrates_one_step_inside_loss_kernel():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=2)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    target, velocity, mask = _consistent_targets(batch_size=1)
    noisy = torch.randn_like(target)
    flow = torch.randn_like(target)
    integration_scale = torch.full((1, 1, 1), 0.25)

    explicit = module(noisy + integration_scale * flow, target, velocity, mask)
    integrated = module(
        noisy,
        target,
        velocity,
        mask,
        predicted_flow=flow,
        integration_scale=integration_scale,
    )

    for key in explicit:
        torch.testing.assert_close(integrated[key], explicit[key])


def test_t2_motion_auxiliary_handles_bfloat16_parent_buffers():
    module = T2MotionAuxiliaryLoss(fk_frame_stride=2)
    module.configure_normalization(torch.ones(132), torch.zeros(132))
    module = module.to(dtype=torch.bfloat16)
    target, velocity, mask = _consistent_targets(batch_size=1)
    noisy = (target + 0.01 * torch.randn_like(target)).to(torch.bfloat16)
    flow = (0.01 * torch.randn_like(target)).to(torch.bfloat16)
    metrics = module(
        noisy,
        target,
        velocity,
        mask,
        predicted_flow=flow,
        integration_scale=torch.full((1, 1, 1), 0.25),
    )

    assert all(torch.isfinite(value) for value in metrics.values())


def test_t2_motion_auxiliary_compile_is_enabled_by_default(monkeypatch):
    compile_kwargs = []

    def record_compile(_module, **kwargs):
        compile_kwargs.append(kwargs)

    monkeypatch.setattr(T2MotionAuxiliaryLoss, "compile", record_compile)
    config = Gr00tN1d7Config(
        motion_aux_loss_enabled=True,
        hidden_size=64,
        input_embedding_dim=64,
        backbone_embedding_dim=64,
        max_state_dim=8,
        max_action_dim=132,
        action_horizon=4,
        max_num_embodiments=4,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 64,
            "interleave_self_attention": True,
        },
    )

    Gr00tN1d7ActionHead(config)

    assert compile_kwargs == [
        {
            "backend": "inductor",
            "mode": "default",
            "fullgraph": True,
            "dynamic": False,
        }
    ]
