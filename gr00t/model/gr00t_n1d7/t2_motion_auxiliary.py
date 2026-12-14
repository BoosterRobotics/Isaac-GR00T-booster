# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Fast differentiable reconstruction losses for Booster T2 motion commands."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


POLICY_TO_CONTROL = [
    0,
    4,
    1,
    5,
    8,
    11,
    15,
    19,
    23,
    2,
    6,
    9,
    12,
    16,
    20,
    24,
    3,
    7,
    10,
    13,
    17,
    21,
    25,
    27,
    29,
    14,
    18,
    22,
    26,
    28,
    30,
]
PARENTS = [
    -1,
    0,
    -1,
    2,
    3,
    4,
    5,
    6,
    7,
    -1,
    9,
    10,
    11,
    12,
    13,
    14,
    -1,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    18,
    25,
    26,
    27,
    28,
    29,
]
ORIGIN_XYZ = [
    [0.0537, 0.0, 0.2174],
    [0.0, 0.0, 0.08506],
    [0.0615, 0.11422, 0.16458],
    [0.0, 0.04926, -0.0107],
    [0.00662, 0.1084, 0.0],
    [0.0059, 0.109, 0.0],
    [-0.00092228, 0.094, 0.0],
    [0.0, 0.118, 0.0],
    [0.0, 0.0, 0.0],
    [0.0615, -0.11422, 0.16458],
    [0.0, -0.04926, -0.0107],
    [0.00662, -0.1084, 0.0],
    [0.0059, -0.109, 0.0],
    [-0.00092228, -0.094, 0.0],
    [0.0, -0.118, 0.0],
    [0.0, 0.0, 0.0],
    [0.0583, 0.0, -0.0745],
    [0.0027, 0.0, -0.008],
    [0.0, 0.0, -0.0832],
    [0.0, 0.076211, -0.090904],
    [0.0, 0.040414, -0.058925],
    [0.0052077, 0.0, -0.069095],
    [-0.0283, 0.0, -0.20868],
    [0.029576, 0.0, -0.33515],
    [0.0, 0.0, -0.008],
    [0.0, -0.076211, -0.090904],
    [0.0, -0.040414, -0.058925],
    [0.0052077, 0.0, -0.069095],
    [-0.0283, 0.0, -0.20868],
    [0.029576, 0.0, -0.33515],
    [0.0, 0.0, -0.008],
]
ORIGIN_RPY = [
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.13963, 0.0, 0.0],
    [-0.13963, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [-0.13963, 0.0, 0.0],
    [0.13963, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [-0.2618, 0.0, 0.0],
    [0.2618, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.2618, 0.0, 0.0],
    [-0.2618, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
]
AXES = [
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
]
LINK_POINTS = [
    [-2.7e-05, -0.002413, 0.075111],
    [0.030031, 0.000746, 0.054589],
    [0.011491, 0.04675, -0.010016],
    [0.010335, 0.072674, 7.4e-05],
    [0.006651, 0.089887, 0.003695],
    [-0.00138, 0.061499, 0.004207],
    [-1.9e-05, 0.047083, 0.00156],
    [0.004067, -0.001319, 0.000413],
    [0.004576, 0.075222, -0.003233],
    [0.011491, -0.04675, -0.010016],
    [0.010335, -0.072674, 7.4e-05],
    [0.006651, -0.089887, 0.003695],
    [-0.00138, -0.061499, 0.004207],
    [-1.9e-05, -0.047083, 0.00156],
    [0.004067, 0.001319, 0.000413],
    [0.004576, -0.075222, -0.003233],
    [-0.000276, 0.0, -0.003164],
    [0.00039, 0.000105, -0.06002],
    [0.000386, 2e-06, -0.079302],
    [-0.01281, 0.039172, -0.056087],
    [0.021535, 0.000342, -0.029932],
    [-0.012074, -0.0088744, -0.120867],
    [0.026976, 0.001486, -0.136575],
    [-0.000276, 0.0, -0.003164],
    [0.028351, -5.8e-05, -0.012984],
    [-0.01281, -0.039172, -0.056087],
    [0.021535, -0.000342, -0.029932],
    [-0.012074, 0.0088744, -0.120867],
    [0.026976, -0.001486, -0.136575],
    [-0.000276, 0.0, -0.003164],
    [0.028351, 5.8e-05, -0.012984],
]


def _rpy_matrix(rpy: list[float]) -> list[list[float]]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _skew(axis: list[float]) -> list[list[float]]:
    x, y, z = axis
    return [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask
    while expanded.ndim < values.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(values)
    return (values * expanded).sum() / expanded.sum().clamp_min(1.0)


def _smooth_l1_zero(error: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=1.0, reduction="none")


class T2MotionAuxiliaryLoss(nn.Module):
    """Reconstruction losses using the legacy T2 checkpoint slot layout."""

    joint_position_slice = slice(0, 31)
    root_orientation_slice = slice(62, 68)
    root_position_slice = slice(68, 71)

    def __init__(
        self,
        *,
        fps: float = 50.0,
        fk_frame_stride: int = 4,
        fk_scale: float = 0.5,
        root_angular_velocity_scale: float = 10.0,
    ):
        super().__init__()
        if fps <= 0 or fk_frame_stride < 1 or fk_scale <= 0 or root_angular_velocity_scale <= 0:
            raise ValueError(
                "fps, fk_frame_stride, fk_scale, and root_angular_velocity_scale must be positive"
            )
        self.fps = float(fps)
        self.fk_frame_stride = int(fk_frame_stride)
        self.fk_scale = float(fk_scale)
        self.root_angular_velocity_scale = float(root_angular_velocity_scale)
        self.register_buffer("action_scale", torch.empty(0), persistent=False)
        self.register_buffer("action_offset", torch.empty(0), persistent=False)
        self.register_buffer("policy_to_control", torch.tensor(POLICY_TO_CONTROL), persistent=False)
        self.register_buffer("parents", torch.tensor(PARENTS), persistent=False)
        self.register_buffer(
            "origin_xyz", torch.tensor(ORIGIN_XYZ, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "origin_rotation",
            torch.tensor([_rpy_matrix(rpy) for rpy in ORIGIN_RPY], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "link_points", torch.tensor(LINK_POINTS, dtype=torch.float32), persistent=False
        )
        skew = torch.tensor([_skew(axis) for axis in AXES], dtype=torch.float32)
        self.register_buffer("axis_skew", skew, persistent=False)
        self.register_buffer("axis_skew_sq", torch.matmul(skew, skew), persistent=False)

    def configure_normalization(self, scale: torch.Tensor, offset: torch.Tensor) -> None:
        if scale.ndim != 1 or offset.shape != scale.shape or scale.numel() < 71:
            raise ValueError(
                f"Expected action affine vectors with at least 71 entries, got {scale.shape}"
            )
        self.action_scale = scale.detach().float().clone()
        self.action_offset = offset.detach().float().clone()

    @property
    def is_configured(self) -> bool:
        return self.action_scale.numel() >= 71

    def _physical(self, normalized: torch.Tensor) -> torch.Tensor:
        if not self.is_configured:
            raise RuntimeError("T2 motion auxiliary normalization was not configured")
        # The parent model is commonly moved to BF16 after construction, which also
        # casts registered buffers. Keep the reconstruction kernel in FP32 so all
        # normalization arithmetic and downstream FK matmuls have one dtype.
        scale = self.action_scale.float()
        offset = self.action_offset.float()
        return normalized.float() * scale + offset

    @staticmethod
    def rotation_matrix_from_6d(rotation_6d: torch.Tensor) -> torch.Tensor:
        """Project controller-layout 6D rotations onto SO(3)."""

        columns = rotation_6d.reshape(*rotation_6d.shape[:-1], 3, 2)
        first = columns[..., :, 0]
        first = first / torch.linalg.vector_norm(first, dim=-1, keepdim=True).clamp_min(1.0e-6)
        second = columns[..., :, 1]
        second = second - (first * second).sum(dim=-1, keepdim=True) * first
        second = second / torch.linalg.vector_norm(second, dim=-1, keepdim=True).clamp_min(1.0e-6)
        third = torch.cross(first, second, dim=-1)
        return torch.stack((first, second, third), dim=-1)

    @staticmethod
    def rotation_angle(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Return the stable SO(3) geodesic angle between rotation matrices."""

        relative = torch.matmul(left.transpose(-1, -2), right)
        cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
        sine_vector = torch.stack(
            (
                relative[..., 2, 1] - relative[..., 1, 2],
                relative[..., 0, 2] - relative[..., 2, 0],
                relative[..., 1, 0] - relative[..., 0, 1],
            ),
            dim=-1,
        )
        sine = 0.5 * torch.linalg.vector_norm(sine_vector, dim=-1)
        return torch.atan2(sine, cosine)

    def forward_kinematics(self, joint_position_policy: torch.Tensor) -> torch.Tensor:
        """Return all child-link COM points in the trunk frame."""

        q = joint_position_policy[..., self.policy_to_control]
        eye = torch.eye(3, device=q.device, dtype=q.dtype)
        origin_xyz = self.origin_xyz.to(device=q.device, dtype=q.dtype)
        origin_rotation = self.origin_rotation.to(device=q.device, dtype=q.dtype)
        link_points = self.link_points.to(device=q.device, dtype=q.dtype)
        axis_skew = self.axis_skew.to(device=q.device, dtype=q.dtype)
        axis_skew_sq = self.axis_skew_sq.to(device=q.device, dtype=q.dtype)
        joint_rotation = (
            eye
            + torch.sin(q)[..., None, None] * axis_skew
            + (1.0 - torch.cos(q))[..., None, None] * axis_skew_sq
        )
        rotations: list[torch.Tensor] = []
        origins: list[torch.Tensor] = []
        points: list[torch.Tensor] = []
        for joint_index, parent in enumerate(PARENTS):
            if parent < 0:
                parent_rotation = eye
                parent_origin = torch.zeros(3, device=q.device, dtype=q.dtype)
            else:
                parent_rotation = rotations[parent]
                parent_origin = origins[parent]
            child_origin = parent_origin + torch.matmul(
                parent_rotation, origin_xyz[joint_index].unsqueeze(-1)
            ).squeeze(-1)
            child_rotation = torch.matmul(
                torch.matmul(parent_rotation, origin_rotation[joint_index]),
                joint_rotation[..., joint_index, :, :],
            )
            point = child_origin + torch.matmul(
                child_rotation, link_points[joint_index].unsqueeze(-1)
            ).squeeze(-1)
            origins.append(child_origin)
            rotations.append(child_rotation)
            points.append(point)
        return torch.stack(points, dim=-2)

    def forward(
        self,
        reconstructed_normalized: torch.Tensor,
        physical_target: torch.Tensor,
        joint_velocity_target: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        predicted_flow: torch.Tensor | None = None,
        integration_scale: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if (predicted_flow is None) != (integration_scale is None):
            raise ValueError("predicted_flow and integration_scale must be provided together")
        if predicted_flow is not None:
            # Keep the one-step physical reconstruction in the compiled kernel and
            # integrate in FP32 before undoing the action normalization.
            reconstructed_normalized = (
                reconstructed_normalized.float()
                + integration_scale.float() * predicted_flow.float()
            )
        prediction = self._physical(reconstructed_normalized)
        target = physical_target.float()
        target_velocity = joint_velocity_target.float()
        horizon_mask = action_mask[..., self.joint_position_slice.start].float()

        pred_q = prediction[..., self.joint_position_slice]
        target_q = target[..., self.joint_position_slice]
        transition_mask = horizon_mask[..., 1:] * horizon_mask[..., :-1]
        pred_velocity = (pred_q[..., 1:, :] - pred_q[..., :-1, :]) * self.fps
        velocity_error = pred_velocity - target_velocity[..., 1:, :]
        velocity_normalizer = (
            self.action_scale[self.joint_position_slice].float().clamp_min(1.0e-4) * self.fps
        )
        velocity_loss = _masked_mean(
            _smooth_l1_zero(velocity_error / velocity_normalizer), transition_mask
        )

        pred_root = prediction[..., self.root_position_slice]
        target_root = target[..., self.root_position_slice]
        root_scale = self.action_scale[self.root_position_slice].float().clamp_min(1.0e-4)
        root_error = pred_root - target_root
        root_height_loss = _masked_mean(
            _smooth_l1_zero(root_error[..., 2:3] / root_scale[2:3]), horizon_mask
        )
        root_trajectory_loss = _masked_mean(
            _smooth_l1_zero(root_error[..., :2] / root_scale[:2]), horizon_mask
        )

        pred_root_rotation = self.rotation_matrix_from_6d(
            prediction[..., self.root_orientation_slice]
        )
        target_root_rotation = self.rotation_matrix_from_6d(
            target[..., self.root_orientation_slice]
        )
        orientation_mask = action_mask[..., self.root_orientation_slice.start].float()
        orientation_error = self.rotation_angle(pred_root_rotation, target_root_rotation)
        root_orientation_loss = _masked_mean(
            _smooth_l1_zero(orientation_error),
            orientation_mask,
        )

        pred_root_increment = torch.matmul(
            pred_root_rotation[..., :-1, :, :].transpose(-1, -2),
            pred_root_rotation[..., 1:, :, :],
        )
        target_root_increment = torch.matmul(
            target_root_rotation[..., :-1, :, :].transpose(-1, -2),
            target_root_rotation[..., 1:, :, :],
        )
        orientation_transition_mask = orientation_mask[..., 1:] * orientation_mask[..., :-1]
        root_angular_velocity_error = (
            self.rotation_angle(pred_root_increment, target_root_increment) * self.fps
        )
        root_angular_velocity_loss = _masked_mean(
            _smooth_l1_zero(root_angular_velocity_error / self.root_angular_velocity_scale),
            orientation_transition_mask,
        )

        frame_slice = slice(None, None, self.fk_frame_stride)
        fk_prediction = self.forward_kinematics(pred_q[..., frame_slice, :])
        pred_root_rotation_local = torch.matmul(
            pred_root_rotation[..., :1, :, :].transpose(-1, -2),
            pred_root_rotation[..., frame_slice, :, :],
        )
        fk_prediction = pred_root[..., frame_slice, :].unsqueeze(-2) + torch.matmul(
            pred_root_rotation_local.unsqueeze(-3), fk_prediction.unsqueeze(-1)
        ).squeeze(-1)
        with torch.no_grad():
            fk_target = self.forward_kinematics(target_q[..., frame_slice, :])
            target_root_rotation_local = torch.matmul(
                target_root_rotation[..., :1, :, :].transpose(-1, -2),
                target_root_rotation[..., frame_slice, :, :],
            )
            fk_target = target_root[..., frame_slice, :].unsqueeze(-2) + torch.matmul(
                target_root_rotation_local.unsqueeze(-3), fk_target.unsqueeze(-1)
            ).squeeze(-1)
        fk_mask = horizon_mask[..., frame_slice]
        fk_error = fk_prediction - fk_target
        fk_loss = _masked_mean(_smooth_l1_zero(fk_error / self.fk_scale), fk_mask)

        return {
            "motion_velocity_loss": velocity_loss,
            "motion_root_height_loss": root_height_loss,
            "motion_root_trajectory_loss": root_trajectory_loss,
            "motion_root_orientation_loss": root_orientation_loss,
            "motion_root_angular_velocity_loss": root_angular_velocity_loss,
            "motion_fk_loss": fk_loss,
            "motion_velocity_rmse_rad_s": torch.sqrt(
                _masked_mean(torch.square(velocity_error), transition_mask)
            ),
            "motion_root_height_rmse_m": torch.sqrt(
                _masked_mean(torch.square(root_error[..., 2:3]), horizon_mask)
            ),
            "motion_root_trajectory_rmse_m": torch.sqrt(
                _masked_mean(torch.square(root_error[..., :2]), horizon_mask)
            ),
            "motion_root_orientation_rmse_deg": torch.rad2deg(
                torch.sqrt(_masked_mean(torch.square(orientation_error), orientation_mask))
            ),
            "motion_root_angular_velocity_rmse_deg_s": torch.rad2deg(
                torch.sqrt(
                    _masked_mean(
                        torch.square(root_angular_velocity_error),
                        orientation_transition_mask,
                    )
                )
            ),
            "motion_fk_rmse_m": torch.sqrt(_masked_mean(torch.square(fk_error), fk_mask)),
        }
