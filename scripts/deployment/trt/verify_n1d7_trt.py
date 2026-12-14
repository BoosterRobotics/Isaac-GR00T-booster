#!/usr/bin/env python3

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

"""Quick verification: compare PyTorch vs TRT action head outputs for N1.7."""

from dataclasses import dataclass
import math
import os
import sys

import torch
from torch.nn.functional import cosine_similarity
import tyro


# Make sibling imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.deployment.modes import VerifyMode
from gr00t.deployment.observation import make_synthetic_observation
from gr00t.policy.gr00t_policy import Gr00tPolicy

from ._trt_contract import resolve_batch_size
from .export_onnx_n1d7 import prepare_observation


@dataclass
class VerifyConfig:
    """Configuration for TRT verification."""

    model_path: str
    """Path to model checkpoint (required)."""

    dataset_path: str = "demo_data/libero_demo"
    """Path to dataset."""

    synthetic_observation: bool = False
    """Verify with checkpoint-shaped synthetic inputs, without a dataset."""

    synthetic_image_size: tuple[int, int] = (480, 640)
    """Raw RGB height and width for synthetic inputs."""

    synthetic_image_sizes_json: str | None = None
    """JSON mapping of all camera keys to raw [height, width], overriding the common size."""

    device: str = "cuda"
    """CUDA device for verification."""

    shared_camera_crop: bool = False
    """Use the online policy's deterministic camera crop."""

    engine_dir: str = "./gr00t_trt_deployment/engines"
    """Directory with TRT engines."""

    mode: VerifyMode = VerifyMode.action_head
    """TRT setup mode. 'dit_only' loads only the DiT engine; 'vit_llm_only' keeps the action head in PyTorch."""

    embodiment_tag: EmbodimentTag = EmbodimentTag.LIBERO_PANDA
    """Embodiment tag to use."""

    batch_size: int = 1
    """Batch size for TRT inference. If > 1, tiles the observation and takes slice [0] for comparison."""

    verify_rtc: bool = False
    """Verify changing RTC inputs, both overlap modes, and reset on the same graph signature."""


def _flatten_action(action):
    return torch.cat([torch.as_tensor(action[key]).float().flatten() for key in sorted(action)])


def _rtc_verification_cases(previous_action, horizon):
    if horizon < 2:
        raise ValueError("RTC verification requires an action horizon of at least two")
    overlap = min(20, horizon - 1)
    common = {
        "action_horizon": horizon,
        "rtc_overlap_steps": overlap,
        "rtc_frozen_steps": min(2, overlap),
        "rtc_ramp_rate": 6.0,
    }
    return [
        ("ramp", {**common, "rtc_previous_normalized_action": previous_action.copy()}),
        (
            "training_time",
            {
                **common,
                "rtc_overlap_steps": max(1, overlap // 2),
                "rtc_frozen_steps": 0,
                "rtc_apply_ramp": False,
                "rtc_previous_normalized_action": previous_action * 0.9,
            },
        ),
        (
            "updated_ramp",
            {
                **common,
                "rtc_frozen_steps": 0,
                "rtc_ramp_rate": 2.0,
                "rtc_previous_normalized_action": previous_action * 1.1,
            },
        ),
        ("reset", {}),
    ]


def _tile_observation(obs, n):
    """Tile a single observation dict to batch size n."""
    tiled = {}
    for modality, entries in obs.items():
        tiled[modality] = {}
        for key, val in entries.items():
            if isinstance(val, list):
                # language: [["text"]] -> [["text"]] * n
                tiled[modality][key] = val * n
            else:
                # numpy/tensor: repeat along batch dim 0
                import numpy as np

                if isinstance(val, np.ndarray):
                    tiled[modality][key] = np.repeat(val, n, axis=0)
                else:
                    tiled[modality][key] = val.repeat(n, *([1] * (val.ndim - 1)))
    return tiled


def main(args: VerifyConfig | None = None):
    if args is None:
        args = tyro.cli(VerifyConfig)
    if args.verify_rtc and args.batch_size != 1:
        raise ValueError("RTC verification currently requires batch size 1")

    print("=" * 60)
    print("N1.7 TRT Verification")
    print("=" * 60)

    resolve_batch_size(args.engine_dir, args.batch_size, source="verify_n1d7_trt")

    # Step 1: Load policy and get PyTorch reference output
    print("\n[1] Loading policy...")
    torch.cuda.set_device(torch.device(args.device).index or 0)
    policy = Gr00tPolicy(
        embodiment_tag=args.embodiment_tag,
        model_path=args.model_path,
        device=args.device,
        shared_camera_crop=args.shared_camera_crop,
    )

    print("[2] Loading dataset...")
    if args.synthetic_observation:
        obs = make_synthetic_observation(
            policy, args.synthetic_image_size, args.synthetic_image_sizes_json
        )
    else:
        dataset = LeRobotEpisodeLoader(
            dataset_path=args.dataset_path,
            modality_configs=policy.get_modality_config(),
        )
        obs = prepare_observation(policy, dataset, traj_idx=0)

    # --- Capture ViT input/output and backbone output from PyTorch ---
    pt_backbone_features = None
    pt_vit_output = None
    pt_vit_input = None

    def _capture_backbone_hook(module, args, output):
        nonlocal pt_backbone_features
        pt_backbone_features = output["backbone_features"].detach().clone()
        return output

    def _capture_vit_hook(module, args, kwargs, output):
        nonlocal pt_vit_output, pt_vit_input
        # Capture input pixel_values
        if args:
            pt_vit_input = args[0].detach().clone()
        elif "pixel_values" in kwargs:
            pt_vit_input = kwargs["pixel_values"].detach().clone()
        # Capture output (image_embeds after merger)
        if isinstance(output, tuple):
            pt_vit_output = output[0].detach().clone()
        else:
            pt_vit_output = output.detach().clone()
        return output

    backbone_hook = policy.model.backbone.register_forward_hook(_capture_backbone_hook)
    vit_hook = policy.model.backbone.model.model.visual.register_forward_hook(
        _capture_vit_hook, with_kwargs=True
    )

    print("[3] Running PyTorch inference...")
    torch.manual_seed(42)
    with torch.inference_mode():
        result = policy.get_action(
            obs, options={"return_normalized_action": True} if args.verify_rtc else None
        )

    backbone_hook.remove()
    vit_hook.remove()

    rtc_references = []
    if args.verify_rtc:
        horizon = len(policy.get_modality_config()["action"].delta_indices)
        cases = _rtc_verification_cases(result[1]["normalized_action"], horizon)
        for index, (name, options) in enumerate(cases):
            torch.manual_seed(100 + index)
            with torch.inference_mode():
                reference, _ = policy.get_action(obs, options=options)
            rtc_references.append((name, options, _flatten_action(reference)))

    # get_action returns (action_dict, info_dict)
    action_dict = result[0] if isinstance(result, tuple) else result
    print(f"  Action keys: {list(action_dict.keys())}")

    # Concatenate all action arrays into a single tensor for comparison
    pt_arrays = []
    for k in sorted(action_dict.keys()):
        v = action_dict[k]
        t = torch.tensor(v) if not isinstance(v, torch.Tensor) else v
        pt_arrays.append(t.float().flatten())
        print(f"  {k}: shape={v.shape if hasattr(v, 'shape') else len(v)}")
    pt_action = torch.cat(pt_arrays)

    # Step 2: Setup TRT engines and run
    print("\n[4] Loading TRT engines...")
    from .trt_model_forward import setup_tensorrt_engines

    setup_tensorrt_engines(policy, args.engine_dir, mode=args.mode)

    # --- Capture backbone output from TRT ---
    trt_backbone_features = None

    def _capture_trt_backbone_hook(module, args, output):
        nonlocal trt_backbone_features
        trt_backbone_features = output["backbone_features"].detach().clone()
        return output

    backbone_hook2 = policy.model.backbone.register_forward_hook(_capture_trt_backbone_hook)

    # Run ViT TRT with the same pixel_values captured during PyTorch pass
    trt_vit_output = None
    if pt_vit_input is not None and getattr(policy.model.backbone, "vit_engine", None) is not None:
        vit_dtype = policy.model.backbone.vit_engine.dtype_of("pixel_values")
        pv = pt_vit_input.to(vit_dtype).cuda().contiguous()
        # For batch_size > 1, tile pixel_values to match engine's expected num_patches
        if args.batch_size > 1:
            pv = pv.repeat(args.batch_size, 1)
        policy.model.backbone.vit_engine.set_runtime_tensor_shape("pixel_values", pv.shape)
        vit_result = policy.model.backbone.vit_engine(pv)
        # Take first batch's merged patches for comparison
        num_merged = (
            pt_vit_output.shape[0]
            if pt_vit_output is not None
            else vit_result["image_embeds"].shape[0] // args.batch_size
        )
        trt_vit_output = vit_result["image_embeds"][:num_merged].detach().clone()

    print("[5] Running TRT inference...")
    obs2 = obs
    if args.batch_size > 1:
        print(f"  Tiling observation to batch_size={args.batch_size}")
        obs2 = _tile_observation(obs2, args.batch_size)
    torch.manual_seed(42)
    with torch.inference_mode():
        result2 = policy.get_action(obs2)

    backbone_hook2.remove()

    action_dict2 = result2[0] if isinstance(result2, tuple) else result2
    trt_arrays = []
    for k in sorted(action_dict2.keys()):
        v = action_dict2[k]
        # For batch_size > 1, take slice [0] to compare against single PyTorch output
        if args.batch_size > 1 and hasattr(v, "shape") and v.shape[0] == args.batch_size:
            v = v[0:1]
        t = torch.tensor(v) if not isinstance(v, torch.Tensor) else v
        trt_arrays.append(t.float().flatten())
    trt_act = torch.cat(trt_arrays)

    # Step 3a: Compare ViT outputs
    if pt_vit_output is not None and trt_vit_output is not None:
        vit_pt = pt_vit_output.float().flatten()
        vit_trt = trt_vit_output.float().flatten()
        vit_cosine = cosine_similarity(vit_pt.unsqueeze(0), vit_trt.unsqueeze(0)).item()
        vit_l1 = (vit_pt - vit_trt).abs().mean().item()
        vit_linf = (vit_pt - vit_trt).abs().max().item()
        print("\n[6a] ViT output comparison (image_embeds):")
        print(f"  Cosine Similarity: {vit_cosine:.6f}")
        print(f"  L1 Mean Error:     {vit_l1:.6f}")
        print(f"  L∞ Max Error:      {vit_linf:.6f}")
    else:
        print("\n[6a] ViT comparison skipped (PyTorch ViT was deleted before capture)")

    # Step 3b: Compare backbone outputs (before vl_self_attention)
    if pt_backbone_features is not None and trt_backbone_features is not None:
        bb_pt = pt_backbone_features.float().flatten()
        # For batch_size > 1, take slice [0] to match PyTorch single-batch output
        trt_bb = trt_backbone_features[:1] if args.batch_size > 1 else trt_backbone_features
        bb_trt = trt_bb.float().flatten()
        bb_cosine = cosine_similarity(bb_pt.unsqueeze(0), bb_trt.unsqueeze(0)).item()
        bb_l1 = (bb_pt - bb_trt).abs().mean().item()
        bb_linf = (bb_pt - bb_trt).abs().max().item()
        print("\n[6b] Backbone output comparison (LLM output, before vl_self_attention):")
        print(f"  Cosine Similarity: {bb_cosine:.6f}")
        print(f"  L1 Mean Error:     {bb_l1:.6f}")
        print(f"  L∞ Max Error:      {bb_linf:.6f}")

    # Step 4: Compare final action outputs
    print("\n[6b] Final action output comparison:")
    pt_flat = pt_action.float().flatten()
    trt_flat = trt_act.float().flatten()

    cosine = cosine_similarity(pt_flat.unsqueeze(0), trt_flat.unsqueeze(0)).item()
    l1 = (pt_flat - trt_flat).abs().mean().item()
    linf = (pt_flat - trt_flat).abs().max().item()

    print(f"\n  Cosine Similarity: {cosine:.6f}")
    print(f"  L1 Mean Error:     {l1:.6f}")
    print(f"  L∞ Max Error:      {linf:.6f}")

    if cosine > 0.999:
        print("\n  PASS — TRT matches PyTorch")
    elif cosine > 0.99:
        print("\n  WARN — Minor drift detected")
    else:
        print("\n  FAIL — Significant divergence")

    from .trt_model_forward import close_tensorrt_engines

    cosines = [cosine]
    try:
        for index, (name, options, reference) in enumerate(rtc_references):
            torch.manual_seed(100 + index)
            with torch.inference_mode():
                action, _ = policy.get_action(obs2, options=options)
            actual = _flatten_action(action)
            rtc_cosine = cosine_similarity(reference.unsqueeze(0), actual.unsqueeze(0)).item()
            print(f"  RTC {name}: cosine={rtc_cosine:.6f}")
            cosines.append(rtc_cosine)
    finally:
        close_tensorrt_engines(policy)
    return min(cosines) if all(math.isfinite(value) for value in cosines) else float("nan")


if __name__ == "__main__":
    config = tyro.cli(VerifyConfig)
    main(config)
