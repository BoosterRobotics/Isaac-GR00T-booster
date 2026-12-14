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

# Finetune config used for single node post-training.
from dataclasses import dataclass
import warnings


@dataclass
class FinetuneConfig:
    """
    Configuration for fine-tuning a Vision-Language-Action (VLA) model.

    This dataclass defines all parameters needed to launch a fine-tuning job
    on a pretrained base model using a custom dataset and embodiment-specific
    modality configuration. It controls model tuning options, data augmentation,
    and training hyperparameters.
    """

    # --- Data and Model Paths ---
    base_model_path: str
    """Path to the pretrained base model checkpoint (e.g., Hugging Face model hub or local directory)."""

    dataset_path: str
    """Path to one dataset root, or an os.pathsep-separated list of dataset roots."""

    embodiment_tag: str
    """One embodiment tag for all roots, or comma-separated tags in dataset path order."""

    progress_anchor_manifest: str | None = None
    """Optional JSONL manifest restricting training to positive-progress anchors."""

    offline_rl_manifest: str | None = None
    """Optional per-timestep reward/return manifest for offline AWR."""

    recap_enabled: bool = False
    """Enable binary-outcome advantage-conditioned policy fine-tuning."""

    recap_advantage_threshold: float = 0.0
    """Threshold applied to Monte Carlo return minus the learned value estimate."""

    recap_advantage_dropout: float = 0.3
    """Fraction of action samples trained without the advantage condition."""

    recap_value_loss_coef: float = 0.5
    """Weight of the value regression loss."""

    dataset_cycle_root: str | None = None
    """Optional directory containing immutable ``cycle_*`` datasets and an atomic
    ``LATEST`` pointer. When set, training hot-reloads a newly published cycle
    without restarting the Trainer, optimizer, scheduler, or distributed workers."""

    dataset_cycle_check_steps: int = 500
    """Optimizer-step interval for checking ``dataset_cycle_root/LATEST``."""

    modality_config_path: str | None = None
    """
    Path to a Python file defining the modality configuration for the given embodiment. 
    If None, use the pre-registered modality config in `gr00t/configs/data/embodiment_configs.py`. 
    """

    # --- Model Tuning Flags ---
    tune_llm: bool = False
    """If True, fine-tune the language model (LLM) backbone during training."""

    tune_visual: bool = False
    """If True, fine-tune the visual encoder (e.g., ViT or CNN backbone)."""

    tune_projector: bool = True
    """If True, fine-tune the multimodal projector layers that map vision/language features to a shared space."""

    tune_diffusion_model: bool = True
    """If True, fine-tune the diffusion-based action decoder (if present in the model)."""

    state_dropout_prob: float = 0.2
    """Dropout probability applied to state inputs for regularization during training."""

    # Optional Booster T2 reconstruction losses.
    motion_aux_loss_enabled: bool = False
    motion_aux_compile: bool = True
    """Compile the T2 reconstruction/FK loss kernel with TorchInductor."""

    motion_aux_velocity_weight: float = 1.0
    motion_aux_root_height_weight: float = 1.0
    motion_aux_root_trajectory_weight: float = 1.0
    motion_aux_root_orientation_weight: float = 1.0
    motion_aux_root_angular_velocity_weight: float = 1.0
    motion_aux_fk_weight: float = 1.0
    motion_aux_fps: float = 50.0
    motion_aux_fk_frame_stride: int = 4
    motion_aux_fk_scale: float = 0.5
    motion_aux_root_angular_velocity_scale: float = 10.0

    # Training-time Real-Time Chunking (RTC): condition on a random known
    # action prefix and train the denoiser on the remaining suffix.
    use_training_time_rtc: bool = False
    rtc_max_delay: int = 8
    rtc_mask_loss: bool = True

    # --- Data Augmentation ---
    random_rotation_angle: int | None = None
    """Maximum rotation angle (in degrees) for random rotation augmentation of input images."""

    color_jitter_params: dict[str, float] | None = None
    """
    Parameters for color jitter augmentation on images.

    Expected keys include:
      - "brightness": float
      - "contrast": float
      - "saturation": float
      - "hue": float
    Example: {"brightness": 0.4, "contrast": 0.4, "saturation": 0.4, "hue": 0.1}

    If None, applying the default color jitter augmentation from the pretrained model.
    """

    use_percentiles: bool = True
    """
    If True, use q01/q99 percentile statistics for state/action min-max normalization.
    If False, use full min/max statistics.
    """

    shortest_image_edge: int | None = None
    """
    Resize images so the shortest edge has this size before fractional cropping.
    If set, crop_fraction must also be set and legacy image_crop_size/image_target_size
    preprocessing is disabled.
    """

    crop_fraction: float | None = None
    """
    Fraction of the resized image retained by the random/center crop.
    If set, shortest_image_edge must also be set and legacy image_crop_size/image_target_size
    preprocessing is disabled.
    """

    extra_augmentation_config: str | None = None
    """
    JSON string for extra image augmentations (mask-based and others).

    Expected keys include:
      - "background_noise_transforms": list of dicts for noise on mask regions
          - "target_mask_values": list of int (e.g., [0])
          - "p": float (probability of applying)
      - "masked_region_transforms": list of dicts for color tint on mask regions
          - "target_mask_values": list of int (e.g., [4] or [5])
          - "p": float (probability of applying)
          - "alpha_range": [min, max] for random_tint intensity

    Example: {"background_noise_transforms": [{"target_mask_values": [0], "p": 0.9}],
              "masked_region_transforms": [{"target_mask_values": [4], "p": 1.0, "alpha_range": [0, 1]}]}

    If None, no extra augmentations are applied.
    """

    # --- Training Configuration ---
    global_batch_size: int = 64
    """Total batch summed across all GPUs in one forward/backward, BEFORE
    gradient accumulation."""

    dataloader_num_workers: int = 2
    """Number of parallel worker processes used for data loading."""

    learning_rate: float = 1e-4
    """Initial learning rate for optimizer."""

    gradient_accumulation_steps: int = 1
    """Forward passes per optimizer step. Multiplies ``global_batch_size`` to
    produce the post-accumulation per-optimizer-step batch."""

    output_dir: str = "./outputs"
    """Directory where model checkpoints, logs, and outputs are saved."""

    experiment_name: str | None = None
    """Optional experiment name used as the W&B run name. Defaults to the output directory basename."""

    wandb_project: str = "finetune-gr00t-n1d7"
    """W&B project name to log runs to."""

    save_steps: int = 1000
    """Frequency (in training steps) at which to save checkpoints."""

    save_total_limit: int = 5
    """Maximum number of checkpoints to keep before older ones are deleted."""

    deploy_checkpoint_steps: int = 0
    """When positive, publish a weights-only deployment snapshot at this step interval.
    The interval must be divisible by ``save_steps``."""

    num_gpus: int = 1
    """Number of GPUs available for distributed or single-node training."""

    use_wandb: bool = False
    """
    If True, log metrics and artifacts to Weights & Biases (wandb).
    The project is `finetune-gr00t-n1d7`.
    You need to login to wandb to view the logs.
    """

    max_steps: int = 10000
    """Total number of training steps to run before stopping."""

    fixed_eval_steps: int = 0
    """Optimizer-step interval for deterministic fixed-subset evaluation; zero disables it."""

    fixed_eval_subset_size: int | None = None
    """Number of examples in the fixed subset; defaults to one global training batch."""

    fixed_eval_seed: int = 20260817
    """Seed for both fixed-subset selection and fixed flow noise/time."""

    awr_beta: float = 0.5
    """Temperature for exponentiated AWR advantages."""

    awr_value_loss_coef: float = 0.5
    """Coefficient on the value-head Huber loss."""

    awr_bc_loss_coef: float = 0.0
    """Success-only behavior-cloning anchor coefficient retained during AWR."""

    awr_max_weight: float = 20.0
    """Maximum detached AWR actor weight."""

    awr_critic_warmup_steps: int = 1000
    """Steps during which only the detached value head is trained."""

    awr_reward_scale: float = 500.0
    """Scale applied to raw manifest rewards/returns before losses."""

    weight_decay: float = 1e-5
    """Weight decay coefficient for optimizer (L2 regularization)."""

    warmup_ratio: float = 0.05
    """Proportion of total training steps used for learning rate warm-up."""

    ds_weights_alpha: float | None = None
    """Power-law exponent for dataset soup weighting. When set, each dataset's
    sampling weight is len(dataset)^alpha and per-dataset mix_ratio values are ignored."""

    successful_episodes_only: bool = False
    """Keep only episodes whose outcome is success when outcome metadata is available.
    Datasets without outcome metadata are retained in full."""

    exclude_failed_episodes: bool = False
    """Exclude episodes explicitly labeled with outcome ``failure``.
    Episodes without outcome metadata or with any other outcome are retained."""

    teleop_sampling_weight: float | None = None
    """Target sample fraction for datasets without intervention metadata."""

    autonomous_sampling_weight: float | None = None
    """Target sample fraction for successful intervention-dataset episodes that remain
    autonomous for the entire episode."""

    intervention_sampling_weight: float | None = None
    """Target sample fraction for successful episodes containing any intervention or
    control-transition frame. Only anchors whose full action horizon remains under
    active human control are retained from those episodes."""

    filter_static_joint_anchors: bool = False
    """Drop training anchors whose current frame lies inside a sustained near-static
    robot-joint interval. Source parquet/video timing remains unchanged."""

    static_joint_delta_threshold: float = 0.006
    """Maximum per-frame absolute joint-position change, in radians, for a frame to
    count as near-static."""

    static_joint_min_duration_seconds: float = 0.6
    """Minimum duration of a near-static joint run before its interior anchors may be
    filtered."""

    filter_invalid_action_anchors: bool = False
    """Drop action anchors whose full horizon contains invalid policy telemetry."""

    override_pretraining_statistics: bool = True
    """Replace checkpoint normalization statistics with statistics merged from the new
    datasets. Disable this to keep the starting checkpoint's normalization contract."""

    shard_size: int = 2**10
    """Size of the shard to use for the dataset during preloading."""

    episode_sampling_rate: float = 0.1
    """Sampling rate for the episodes."""

    num_shards_per_epoch: int = int(1e5)
    """Number of shards to use for the dataset. reduce this number if vram is limited."""

    save_only_model: bool = False
    """If True, save only model weights (skip optimizer/scheduler/RNG states). Cannot resume training from these checkpoints."""

    resume_from_checkpoint: bool = False
    """If True, resume from the latest ``checkpoint-*`` in ``output_dir``. Default
    False so a rerun against an existing ``output_dir`` starts fresh instead of
    silently merging with a previous experiment. Incompatible with
    ``save_only_model=True`` (enforced by ``experiment.run``)."""

    skip_weight_loading: bool = False
    """If True, skip loading model weights from base_model_path (architecture only).
    The processor (tokenizer/config) is still loaded from base_model_path.
    Useful for CI/testing to skip the slow checkpoint shard loading."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.recap_advantage_dropout < 1.0:
            raise ValueError("recap_advantage_dropout must be in [0, 1)")
        if not 0 <= self.recap_value_loss_coef < float("inf"):
            raise ValueError("recap_value_loss_coef must be finite and non-negative")
        if self.save_steps < 1:
            raise ValueError(f"save_steps must be >= 1, got {self.save_steps}")
        if self.deploy_checkpoint_steps < 0:
            raise ValueError("deploy_checkpoint_steps must be >= 0")
        if self.deploy_checkpoint_steps % self.save_steps:
            raise ValueError("deploy_checkpoint_steps must be divisible by save_steps")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, got {self.gradient_accumulation_steps}"
            )
        if self.gradient_accumulation_steps > 1:
            accumulated_batch_size = self.global_batch_size * self.gradient_accumulation_steps
            warnings.warn(
                f"global_batch_size={self.global_batch_size} is pre-accumulation; "
                f"accumulated_batch_size={accumulated_batch_size} "
                f"(× gradient_accumulation_steps={self.gradient_accumulation_steps}).",
                stacklevel=2,
            )
