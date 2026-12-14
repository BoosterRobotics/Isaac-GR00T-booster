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

"""Custom Trainer with simple profiling utilities.

This subclass of HuggingFace's ``Trainer`` measures:
1. Data loading latency (time between the end of the previous ``training_step`` and
   the start of the current ``training_step``).
2. Forward-pass latency (time spent inside the base ``training_step`` implementation,
   which essentially wraps the model's forward / loss computation).

The statistics are logged via ``self.log`` every ``profile_log_interval`` steps and
also sent to the standard ``logging`` logger.  This is *not* meant to be a fully
fledged profiler – it is a quick, lightweight way to confirm whether the training
pipeline is bottlenecked by data loading or by the model's computation.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import queue
import threading
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers.trainer import TRAINER_STATE_NAME, Trainer, TrainerState, get_last_checkpoint
from transformers.trainer_callback import TrainerCallback

from gr00t.utils.recap import compute_recap_losses


MOTION_METRIC_KEYS = (
    "flow_matching_loss",
    "motion_auxiliary_loss",
    "motion_velocity_loss",
    "motion_root_height_loss",
    "motion_root_trajectory_loss",
    "motion_root_orientation_loss",
    "motion_root_angular_velocity_loss",
    "motion_fk_loss",
    "motion_velocity_rmse_rad_s",
    "motion_root_height_rmse_m",
    "motion_root_trajectory_rmse_m",
    "motion_root_orientation_rmse_deg",
    "motion_root_angular_velocity_rmse_deg_s",
    "motion_fk_rmse_m",
    "training_time_rtc_prefix_frames",
)


class ProfCallback(TrainerCallback):
    def __init__(self, prof):
        self.prof = prof

    def on_step_end(self, args, state, control, **kwargs):
        self.prof.step()


def _resolve_ready_cycle(cycles_root: Path) -> Path:
    """Resolve an atomic ``LATEST`` pointer to a complete immutable cycle."""
    cycles_root = cycles_root.expanduser().resolve(strict=True)
    latest_path = cycles_root / "LATEST"
    if not latest_path.is_file():
        raise FileNotFoundError(f"Dataset cycle pointer does not exist: {latest_path}")
    cycle_name = latest_path.read_text(encoding="utf-8").strip()
    if not cycle_name or Path(cycle_name).name != cycle_name:
        raise ValueError(f"Invalid dataset cycle name in {latest_path}: {cycle_name!r}")
    cycle_path = (cycles_root / cycle_name).resolve(strict=True)
    if not cycle_path.is_relative_to(cycles_root):
        raise ValueError(f"Dataset cycle escaped {cycles_root}: {cycle_path}")
    required = (
        cycle_path / "READY",
        cycle_path / "meta" / "info.json",
        cycle_path / "meta" / "episodes.jsonl",
        cycle_path / "meta" / "tasks.jsonl",
        cycle_path / "meta" / "stats.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Dataset cycle is not complete: missing {missing}")
    return cycle_path


def _collective_device() -> torch.device:
    if torch.distributed.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _broadcast_latest_cycle(cycles_root: Path) -> Path:
    """Have rank 0 resolve ``LATEST`` and send the exact cycle path to all ranks."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return _resolve_ready_cycle(cycles_root)

    payload: list[str | None] = [None, None]
    if torch.distributed.get_rank() == 0:
        try:
            payload[0] = str(_resolve_ready_cycle(cycles_root))
        except BaseException as exc:
            payload[1] = f"{type(exc).__name__}: {exc}"
    torch.distributed.broadcast_object_list(payload, src=0, device=_collective_device())
    if payload[1] is not None:
        raise RuntimeError(f"Rank 0 could not resolve the latest dataset cycle: {payload[1]}")
    if payload[0] is None:
        raise RuntimeError("Rank 0 broadcast an empty dataset cycle path")
    return Path(payload[0])


def _reload_dataset_on_all_ranks(train_dataset, cycle_path: Path, global_step: int) -> None:
    """Reload locally, then turn any rank-local failure into an all-rank failure."""
    local_error = None
    try:
        train_dataset.reload_single_dataset(cycle_path, global_step=global_step)
    except BaseException as exc:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        local_error = f"rank={rank} {type(exc).__name__}: {exc}"

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        if local_error is not None:
            raise RuntimeError(f"Dataset cycle reload failed: {local_error}")
        train_dataset._assert_seed_rank_symmetric(train_dataset.seed)
        return

    device = _collective_device()
    failed = torch.tensor([int(local_error is not None)], dtype=torch.int, device=device)
    torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
    if failed.item():
        errors: list[str | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, local_error)
        details = "; ".join(error for error in errors if error is not None)
        raise RuntimeError(f"Dataset cycle reload failed on one or more ranks: {details}")
    train_dataset._assert_seed_rank_symmetric(train_dataset.seed)
    torch.distributed.barrier()


class DatasetCycleReloadCallback(TrainerCallback):
    """Hot-swap immutable dataset cycles without restarting the optimizer run."""

    def __init__(self, train_dataset, cycles_root: str | Path, check_steps: int):
        if check_steps < 1:
            raise ValueError(f"check_steps must be positive, got {check_steps}")
        if not hasattr(train_dataset, "reload_single_dataset"):
            raise TypeError("train_dataset does not support dynamic cycle reload")
        self.train_dataset = train_dataset
        self.cycles_root = Path(cycles_root).expanduser().resolve()
        self.check_steps = check_steps
        self.active_cycle = train_dataset.current_dataset_path

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if step <= 0 or step % self.check_steps != 0:
            return control
        next_cycle = _broadcast_latest_cycle(self.cycles_root)
        if next_cycle == self.active_cycle:
            return control

        logging.info(
            "Switching dataset cycle at optimizer step %d: %s -> %s",
            step,
            self.active_cycle,
            next_cycle,
        )
        _reload_dataset_on_all_ranks(self.train_dataset, next_cycle, step)
        self.active_cycle = next_cycle
        # End only the current data epoch. The next iterator starts fresh workers
        # from the reloaded dataset while model/optimizer/scheduler stay resident.
        control.should_epoch_stop = True
        return control


class _BatchIterator:
    """Lightweight iterator that yields pre-collated batches."""

    def __init__(self, buffer, bs, collator, total_steps):
        self._buffer = buffer
        self._bs = bs
        self._collate = collator
        self._total_steps = total_steps
        self._produced = 0

    def __iter__(self):
        return self

    def __len__(self):
        return self._total_steps

    def __next__(self):
        if self._produced >= self._total_steps:
            raise StopIteration

        # Fast path – single lock acquisition inside ``sample_batch``.
        batch_samples = self._buffer.sample_batch(self._bs)  # type: ignore[attr-defined]
        self._produced += 1
        return self._collate(batch_samples)


class _PrefetchIterator:
    def __init__(self, buffer, bs, collate_fn, total_steps):
        self.buffer = buffer
        self.bs = bs
        self.collate = collate_fn
        self.total = total_steps
        self.produced = 0

        self._q = queue.Queue(maxsize=4)
        self._stop = False

        # Start background worker
        self._worker = threading.Thread(target=self._fill)
        self._worker.daemon = True
        self._worker.start()

    def _fill(self):
        while not self._stop:
            if self.produced + self._q.qsize() >= self.total:
                break
            # block if queue is full
            samples = self.buffer.sample_batch(self.bs)
            batch = self.collate(samples)
            self._q.put(batch)

    def __iter__(self):
        return self

    def __len__(self):
        return self.total

    def __next__(self):
        if self.produced >= self.total:
            self._stop = True
            # in case worker is blocked on put()
            raise StopIteration
        batch = self._q.get()  # this will block until the next batch is ready
        self.produced += 1
        return batch


class _CycleReloadDataLoader(torch.utils.data.DataLoader):
    """DataLoader that retires old non-persistent workers before a cycle switch."""

    def __iter__(self):
        active_iterator = getattr(self, "_cycle_active_iterator", None)
        if active_iterator is not None:
            shutdown_workers = getattr(active_iterator, "_shutdown_workers", None)
            if shutdown_workers is not None:
                shutdown_workers()
        iterator = super().__iter__()
        self._cycle_active_iterator = iterator
        return iterator


def _batch_accuracy(
    preds: torch.Tensor, labels: torch.Tensor, action_offset: Optional[int] = None
) -> torch.Tensor:  # noqa: D401
    """Compute token-level accuracy, ignoring ``-100`` label positions.

    Args:
        preds: Predicted token ids of shape ``(batch, seq_len)``.
        labels: Ground-truth label ids with the same shape as ``preds``.

    Returns:
        Scalar tensor with the fraction of correctly predicted labels in the
        current batch.
    """
    # casual prediction
    # Shift so that tokens < n predict n
    # https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py#L60
    preds = preds[:, :-1]
    labels = labels[:, 1:]

    # Ignore positions with label == -100 (HF convention)
    mask = labels != -100

    if action_offset is not None:
        # we offset the labels to the action tokens range, with normal tokens in the negatives
        labels = labels - action_offset

    correct = (preds == labels) & mask

    # Avoid division by zero for empty masks (should not happen in practice)
    denom = mask.sum().clamp(min=1)
    accuracy = correct.sum().float() / denom.float()
    return accuracy


def compute_awr_losses(
    parent_actor_loss: torch.Tensor,
    per_sample_action_loss: torch.Tensor,
    value_pred: torch.Tensor,
    return_raw: torch.Tensor,
    actor_mask: torch.Tensor,
    *,
    global_step: int,
    beta: float,
    value_loss_coef: float,
    bc_loss_coef: float,
    max_weight: float,
    critic_warmup_steps: int,
    reward_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine flow-matching actor loss with conservative offline AWR losses.

    Returns a scalar loss and detached metrics. The value target uses every
    offline sample, while the actor mask restricts imitation to successful
    trajectories. Actor weights are detached so the critic cannot alter the
    policy through the advantage calculation.
    """
    if beta <= 0 or max_weight <= 0 or reward_scale <= 0:
        raise ValueError("beta, max_weight, and reward_scale must be positive")
    if critic_warmup_steps < 0:
        raise ValueError("critic_warmup_steps must be non-negative")

    per_sample_action_loss = per_sample_action_loss.float().reshape(-1)
    value_pred = value_pred.float().reshape(-1)
    return_target = return_raw.to(device=value_pred.device, dtype=torch.float32).reshape(-1)
    actor_mask = actor_mask.to(device=value_pred.device, dtype=torch.float32).reshape(-1)
    if not (
        per_sample_action_loss.numel()
        == value_pred.numel()
        == return_target.numel()
        == actor_mask.numel()
    ):
        raise ValueError(
            "AWR batch tensors must have the same batch size: "
            f"actor={per_sample_action_loss.shape}, value={value_pred.shape}, "
            f"return={return_target.shape}, actor_mask={actor_mask.shape}"
        )
    if not torch.all((actor_mask == 0) | (actor_mask == 1)):
        raise ValueError("actor_mask must contain only 0/1 values")

    return_target = return_target / float(reward_scale)
    value_loss = F.smooth_l1_loss(value_pred, return_target)
    value_mae = (value_pred - return_target).abs().mean()
    advantage = return_target - value_pred.detach()
    max_log_weight = math.log(max_weight)
    log_weight = (advantage / float(beta)).clamp(min=min(-5.0, max_log_weight), max=max_log_weight)
    weight = log_weight.exp()
    actor_sample_count = actor_mask.sum()
    actor_weight_sum = (weight * actor_mask).sum()
    actor_weighted = (weight * per_sample_action_loss * actor_mask).sum() / (
        actor_weight_sum.clamp_min(1e-6)
    )
    actor_count_denom = actor_sample_count.clamp_min(1.0)
    bc_loss = (per_sample_action_loss * actor_mask).sum() / actor_count_denom
    actor_mean_weight = actor_weight_sum / actor_count_denom
    actor_mean_advantage = (advantage * actor_mask).sum() / actor_count_denom

    if global_step < critic_warmup_steps:
        # Keep the actor in the distributed autograd graph, but give it exactly
        # zero gradient while the detached value head warms up.
        actor_loss = parent_actor_loss * 0.0
        used_bc_anchor = torch.zeros((), device=value_pred.device, dtype=torch.float32)
    else:
        actor_loss = actor_weighted + float(bc_loss_coef) * bc_loss
        used_bc_anchor = bc_loss.detach()
    total_loss = actor_loss + float(value_loss_coef) * value_loss
    metrics = {
        "awr_actor_loss": (
            actor_weighted.detach()
            if global_step >= critic_warmup_steps
            else value_pred.new_zeros(())
        ),
        "awr_value_loss": value_loss.detach(),
        "awr_value_mae": value_mae.detach(),
        "awr_value_pred_mean": value_pred.detach().mean(),
        "awr_value_target_std": return_target.detach().std(unbiased=False),
        "awr_mean_weight": actor_mean_weight.detach(),
        "awr_mean_advantage": actor_mean_advantage.detach(),
        "awr_bc_loss": used_bc_anchor,
        "awr_return_mean": return_target.detach().mean(),
        "awr_actor_sample_fraction": actor_mask.detach().mean(),
        "awr_actor_updates_enabled": value_pred.new_tensor(
            float(global_step >= critic_warmup_steps)
        ),
        "awr_reward_valid_fraction": torch.ones((), device=value_pred.device, dtype=torch.float32),
    }
    return total_loss, metrics


class Gr00tTrainer(Trainer):
    """Trainer that bypasses torch dataloader and makes data collator async."""

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:  # noqa: D401 – simple description above
        """Initialize the trainer.

        Args:
            *args: Positional arguments forwarded to ``Trainer``.
        """
        self.action_offset = kwargs.pop("action_offset", None)
        self.multiprocessing_context = kwargs.pop("multiprocessing_context", "fork")
        self.dataset_cycle_root = kwargs.pop("dataset_cycle_root", None)
        self.dataset_cycle_check_steps = int(kwargs.pop("dataset_cycle_check_steps", 500))
        self.awr_enabled = bool(kwargs.pop("awr_enabled", False))
        self.awr_beta = float(kwargs.pop("awr_beta", 0.5))
        self.awr_value_loss_coef = float(kwargs.pop("awr_value_loss_coef", 0.5))
        self.awr_bc_loss_coef = float(kwargs.pop("awr_bc_loss_coef", 0.1))
        self.awr_max_weight = float(kwargs.pop("awr_max_weight", 20.0))
        self.awr_critic_warmup_steps = int(kwargs.pop("awr_critic_warmup_steps", 1000))
        self.awr_reward_scale = float(kwargs.pop("awr_reward_scale", 500.0))
        self.recap_enabled = bool(kwargs.pop("recap_enabled", False))
        self.recap_advantage_threshold = float(kwargs.pop("recap_advantage_threshold", 0.0))
        self.recap_value_loss_coef = float(kwargs.pop("recap_value_loss_coef", 0.5))
        feedback_dir = os.environ.get("GR00T_EPISODE_LOSS_DIR")
        self._episode_loss_dir = Path(feedback_dir).expanduser() if feedback_dir else None
        self._episode_loss_sample_every = int(
            os.environ.get("GR00T_EPISODE_LOSS_SAMPLE_EVERY_STEPS", "10")
        )
        self._episode_loss_flush_every = int(
            os.environ.get("GR00T_EPISODE_LOSS_FLUSH_EVERY_STEPS", "500")
        )
        if self._episode_loss_sample_every < 1 or self._episode_loss_flush_every < 1:
            raise ValueError("Episode-loss sample/flush intervals must be positive")
        self._episode_loss_accumulator: dict[int, list[float | int]] = {}
        self._motion_eval_sums: dict[str, float] = {}
        self._motion_eval_count = 0
        super().__init__(*args, **kwargs)
        if self.dataset_cycle_root is not None:
            self.add_callback(
                DatasetCycleReloadCallback(
                    self.train_dataset,
                    self.dataset_cycle_root,
                    self.dataset_cycle_check_steps,
                )
            )

    def _record_episode_losses(self, inputs: dict, outputs: Any) -> None:
        """Accumulate rank-local per-episode action loss for the rollout daemon."""
        if self._episode_loss_dir is None or not self.model.training:
            return
        step = int(self.state.global_step)
        if step % self._episode_loss_sample_every != 0:
            return
        model_inputs = inputs.get("inputs", inputs)
        feedback_ids = model_inputs.get("feedback_id")
        action_loss = outputs.get("action_loss") if hasattr(outputs, "get") else None
        action_mask = outputs.get("action_mask") if hasattr(outputs, "get") else None
        if feedback_ids is None or action_loss is None or action_mask is None:
            return
        with torch.no_grad():
            reduce_dims = tuple(range(1, action_loss.ndim))
            numerator = action_loss.detach().float().sum(dim=reduce_dims)
            denominator = action_mask.detach().float().sum(dim=reduce_dims).clamp(min=1.0)
            per_sample = (numerator / denominator).cpu().tolist()
            ids = feedback_ids.detach().cpu().reshape(-1).tolist()
        for feedback_id, sample_loss in zip(ids, per_sample):
            entry = self._episode_loss_accumulator.setdefault(int(feedback_id), [0.0, 0])
            entry[0] = float(entry[0]) + float(sample_loss)
            entry[1] = int(entry[1]) + 1
        if step > 0 and step % self._episode_loss_flush_every == 0:
            self._flush_episode_losses(step)

    def _flush_episode_losses(self, step: int) -> None:
        if self._episode_loss_dir is None or not self._episode_loss_accumulator:
            return
        self._episode_loss_dir.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get("RANK", self.args.local_rank if self.args.local_rank >= 0 else 0))
        output_path = self._episode_loss_dir / f"rank_{rank:03d}.jsonl"
        rows = self._episode_loss_accumulator
        self._episode_loss_accumulator = {}
        with output_path.open("a", encoding="utf-8") as stream:
            for feedback_id, (loss_sum, count) in sorted(rows.items()):
                stream.write(
                    '{"feedback_id":%d,"global_step":%d,"loss_sum":%.9g,'
                    '"sample_count":%d,"rank":%d}\n'
                    % (feedback_id, step, float(loss_sum), int(count), rank)
                )

    def _record_motion_metrics(self, inputs: dict, outputs: Any, training: bool) -> None:
        if not hasattr(outputs, "get"):
            return
        available = {key: outputs.get(key) for key in MOTION_METRIC_KEYS}
        available = {key: value for key, value in available.items() if value is not None}
        if not available:
            return
        model_inputs = inputs.get("inputs", inputs)
        action = model_inputs.get("action")
        batch_size = int(action.shape[0]) if action is not None else 1
        if not training:
            self._motion_eval_count += batch_size
            for key, value in available.items():
                self._motion_eval_sums[key] = self._motion_eval_sums.get(key, 0.0) + (
                    float(value.detach().float().cpu()) * batch_size
                )
            return
        if self.state.global_step % self.args.logging_steps != 0:
            return
        gathered = {}
        for key, value in available.items():
            metric = self._nested_gather(value.detach().float()).mean().item()
            gathered[f"train_{key}"] = metric
        if self.args.local_rank in (-1, 0):
            self.log(gathered)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Motion evaluation needs only scalar losses. Avoid gathering action-loss,
        # backbone, and state feature tensors from the model output.
        model_inputs = inputs.get("inputs", inputs)
        if "flow_noise" not in model_inputs or "motion_aux_action_target" not in model_inputs:
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            num_items_in_batch = self._get_num_items_in_batch([inputs], self.args.device)
            loss, _ = self.compute_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch,
            )
        return loss.detach().mean(), None, None

    def evaluate(self, *args, metric_key_prefix: str = "eval", **kwargs):
        self._motion_eval_sums = {}
        self._motion_eval_count = 0
        metrics = super().evaluate(*args, metric_key_prefix=metric_key_prefix, **kwargs)
        if not self._motion_eval_sums:
            return metrics

        keys = sorted(self._motion_eval_sums)
        payload = torch.tensor(
            [self._motion_eval_sums[key] for key in keys] + [float(self._motion_eval_count)],
            device=self.args.device,
            dtype=torch.float64,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(payload, op=torch.distributed.ReduceOp.SUM)
        count = payload[-1].clamp_min(1.0)
        component_metrics = {
            f"{metric_key_prefix}_{key}": float(payload[index] / count)
            for index, key in enumerate(keys)
        }
        metrics.update(component_metrics)
        self.log(component_metrics)
        return metrics

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        # Hide epoch from logged metrics as it's misleading for Iterable datasets.
        epoch = self.state.epoch
        self.state.epoch = None
        super().log(logs, start_time=start_time)
        self.state.epoch = epoch

    def get_train_dataloader(self):  # noqa: D401
        """Return a iterable dataloader without skipping the data during resume, but reseed the dataset instead."""

        # Fall back to default behaviour if not using the custom buffer.
        # During resume, don't skip the data
        self.args.ignore_data_skip = True
        curr_global_step = self.state.global_step
        print(f"Current global step: {curr_global_step}")
        if curr_global_step > 0:
            # ``new_seed`` MUST be the same on every rank: ``ShardedMixtureDataset``
            # builds its shard schedule from this seed and partitions disjointly
            # by index, so a per-rank delta here would cause sample duplication
            # / loss across ranks. Both inputs are rank-symmetric (the dataset's
            # own seed was set rank-symmetrically at __init__, and global_step
            # is read from TrainerState which is broadcast via rendezvous).
            new_seed = self.train_dataset.seed + curr_global_step
            self.train_dataset.reset_seed(new_seed)
            print(
                f"Resetting seed to {new_seed}. Please note that this will make the experiment non-reproducible."
            )

        print("Creating custom train dataloader")
        # Handle the case where the dataset is an IterableDataset
        data_collator = self.data_collator
        data_collator = self._get_collator_with_removed_columns(
            data_collator, description="training"
        )
        # Use persistent workers for sharded dataset if num_workers is greater than 0
        persistent_workers = (
            self.args.dataloader_num_workers > 0 and self.dataset_cycle_root is None
        )

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": persistent_workers,
        }

        # multiprocessing_context can only be used with num_workers > 0
        if self.args.dataloader_num_workers > 0:
            dataloader_params["multiprocessing_context"] = self.multiprocessing_context

        dataloader_class = (
            _CycleReloadDataLoader
            if self.dataset_cycle_root is not None
            else torch.utils.data.DataLoader
        )
        return dataloader_class(self.train_dataset, **dataloader_params)

    def train(
        self,
        resume_from_checkpoint=None,
        **kwargs,
    ):
        """Pre-load TrainerState before super().train() so get_train_dataloader
        can read self.state.global_step (stateful samplers rely on this).
        ``resume_from_checkpoint=True`` with no checkpoint raises rather than
        silently starting fresh.
        """
        if resume_from_checkpoint is True:
            latest_checkpoint = get_last_checkpoint(self.args.output_dir)
            if latest_checkpoint is None:
                raise ValueError(
                    f"No valid checkpoint found in output directory ({self.args.output_dir})"
                )
        elif resume_from_checkpoint in (False, None):
            latest_checkpoint = None
        else:
            latest_checkpoint = resume_from_checkpoint  # caller passed an explicit path

        if latest_checkpoint is not None:
            logging.info(f"Resuming from checkpoint {latest_checkpoint}")
            # In case of repeating the find_executable_batch_size, set `self._train_batch_size` properly
            self.state = TrainerState.load_from_json(
                os.path.join(latest_checkpoint, TRAINER_STATE_NAME)
            )

        return super().train(resume_from_checkpoint=latest_checkpoint, **kwargs)

    # ------------------------------------------------------------------
    # Loss / accuracy computation override
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):  # type: ignore[override]
        """Compute loss *and* log token-level accuracy every training step.

        We delegate the heavy-lifting (including label smoothing, custom loss
        functions, etc.) to the parent ``Trainer.compute_loss`` implementation
        by calling it with ``return_outputs=True``.  After obtaining the loss
        *and* model outputs, we calculate accuracy and push it to the logger.
        """

        # Use parent implementation to preserve built-in functionality.
        loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )

        model_inputs = inputs.get("inputs", inputs)
        return_raw = model_inputs.get("awr_return_raw")
        if self.awr_enabled or return_raw is not None:
            value_pred = outputs.get("value_pred") if hasattr(outputs, "get") else None
            per_sample_action_loss = (
                outputs.get("per_sample_action_loss") if hasattr(outputs, "get") else None
            )
            actor_mask = model_inputs.get("awr_actor_mask")
            if (
                return_raw is None
                or actor_mask is None
                or value_pred is None
                or per_sample_action_loss is None
            ):
                raise RuntimeError(
                    "AWR training requires awr_return_raw and awr_actor_mask metadata, "
                    "value_pred, and per_sample_action_loss outputs"
                )
            loss, awr_metrics = compute_awr_losses(
                loss,
                per_sample_action_loss,
                value_pred,
                return_raw,
                actor_mask,
                global_step=int(self.state.global_step),
                beta=self.awr_beta,
                value_loss_coef=self.awr_value_loss_coef,
                bc_loss_coef=self.awr_bc_loss_coef,
                max_weight=self.awr_max_weight,
                critic_warmup_steps=self.awr_critic_warmup_steps,
                reward_scale=self.awr_reward_scale,
            )
            if "awr_reward_valid_fraction" in model_inputs:
                awr_metrics["awr_reward_valid_fraction"] = (
                    model_inputs["awr_reward_valid_fraction"].float().mean().detach()
                )
            self.loss = loss
            if (
                self.state.global_step % self.args.logging_steps == 0
                and model.training
                and self.args.local_rank in (-1, 0)
            ):
                self.log({key: float(value.cpu()) for key, value in awr_metrics.items()})

        if self.recap_enabled:
            recap_return = model_inputs.get("recap_return")
            value_pred = outputs.get("recap_value_pred") if hasattr(outputs, "get") else None
            if recap_return is None or value_pred is None:
                raise RuntimeError("RECAP training requires recap_return and recap_value_pred")
            loss, recap_metrics = compute_recap_losses(
                loss,
                value_pred,
                recap_return,
                value_loss_coef=self.recap_value_loss_coef,
                advantage_threshold=self.recap_advantage_threshold,
            )
            if (
                self.state.global_step % self.args.logging_steps == 0
                and model.training
                and self.args.local_rank in (-1, 0)
            ):
                self.log({key: float(value.cpu()) for key, value in recap_metrics.items()})

        # import ipdb; ipdb.set_trace()
        # # save the model's embedding for the first step
        # input_embeddings = model.get_input_embeddings().weight.data.cpu()
        # output_embeddings = model.get_output_embeddings().weight.data.cpu()
        # torch.save(input_embeddings, f"input_embeddings_{self.state.global_step}.pt")
        # torch.save(output_embeddings, f"output_embeddings_{self.state.global_step}.pt")

        # Record last loss for testing purposes.
        self.loss = loss
        self._record_episode_losses(inputs, outputs)
        self._record_motion_metrics(inputs, outputs, training=model.training)

        # --------------------------------------------------------------
        # Accuracy calculation
        # --------------------------------------------------------------
        if (
            self.state.global_step % self.args.logging_steps == 0
            and model.training
            and "labels" in inputs
        ):
            if self.action_offset is not None:
                preds = outputs.logits.detach()[:, :, self.action_offset :].argmax(dim=-1).cpu()
            else:
                preds = outputs.logits.detach().argmax(dim=-1).cpu()
            with torch.no_grad():
                acc_local = _batch_accuracy(
                    preds, inputs["labels"].to(device=preds.device), self.action_offset
                )
            acc_tensor = torch.tensor(acc_local.item(), device=loss.device)
            acc_mean = self._nested_gather(acc_tensor).mean().item()

            if self.args.local_rank in (-1, 0):
                self.log({"train_accuracy": acc_mean})

                # Log a sample of ground-truth vs predicted action tokens from
                # the first batch element so users can verify the model is
                # learning the right behaviors.
                shifted_labels = inputs["labels"][:1, 1:].cpu()
                shifted_preds = preds[:1, :-1]
                mask_0 = shifted_labels[0] != -100
                gt_tokens = shifted_labels[0][mask_0][:20]
                if self.action_offset is not None:
                    gt_tokens = gt_tokens - self.action_offset
                gt_sample = gt_tokens.tolist()
                pred_sample = shifted_preds[0][mask_0[: shifted_preds.shape[1]]][:20].tolist()
                logging.info(
                    "Step %d — GT vs Pred (first 20 action tokens, batch[0]):\n"
                    "  GT:   %s\n  Pred: %s",
                    self.state.global_step,
                    gt_sample,
                    pred_sample,
                )

        return (loss, outputs) if return_outputs else loss
