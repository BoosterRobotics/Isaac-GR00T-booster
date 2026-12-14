# GR00T Deployment & Inference Guide

Run inference with PyTorch or TensorRT acceleration for the GR00T N1.7 policy.

## Episode Task Labeler

Use the browser tool to review only the egocentric `ego_view` video and correct each episode's task description. The task library is shared at `~/.local/share/gr00t/task_library.jsonl`, so tasks added in one dataset can be selected in later datasets.

Supports LeRobot v2.1 (`meta/episodes.jsonl`) and v3.0 (`meta/episodes/chunk-*/file-*.parquet`). The dataset stays in its original format: v3 saves update `meta/tasks.parquet` and episode metadata Parquet in place, preserving their Arrow schemas. The launcher uses this repository's uv environment, ignoring any unrelated active virtual environment.

```bash
bash scripts/deployment/start_episode_task_review.sh
```

To label another dataset:

```bash
bash scripts/deployment/start_episode_task_review.sh /path/to/dataset
```

每次点击保存都会直接覆盖当前 episode 的 task 元数据、parquet `task_index` 和相关统计；原始视频始终只读。任务选择优先使用当前 episode 原有的 task，任务库中的共享任务使用稳定 `task_id`，写入本数据集时再分配连续的本地 `task_index`。

旧版本留下的 `meta/episode_task_reviews.jsonl` 也可以批量补写到数据集：

```bash
uv run --no-sync python scripts/deployment/episode_task_review.py \
  --dataset-path /path/to/dataset \
  --apply-reviewed
```

`meta/episode_task_reviews.jsonl` 会继续保留为审计和断点记录。共享任务库位于 `~/.local/share/gr00t/task_library.jsonl`。

---

## Merge folders into a trainable dataset and zip it

Use `build_train_dataset_zip.py` when one or more reviewed/raw LeRobot folders need to become a single trainable dataset. It accepts v2.1 and v3.0 inputs, reuses the existing v3-to-v2.1 converter `filter_lerobot_v3_dataset.py`, removes episodes marked `discard` by default, rebuilds continuous episode/frame/task indices, validates Parquet/video consistency, writes a v2.1 dataset, and creates a verified zip plus a sibling `.sha256` file.

The input folders are never modified. The generated dataset contains a `README.md` and `meta/package_manifest.json` describing its sources and counts.

One folder:

```bash
uv run --no-sync python scripts/deployment/build_train_dataset_zip.py \
  /path/to/reviewed_dataset \
  --output-dir outputs/train_dataset \
  --zip outputs/train_dataset.zip
```

Several folders directly on the command line:

```bash
uv run --no-sync python scripts/deployment/build_train_dataset_zip.py \
  /path/to/dataset_a /path/to/dataset_b \
  --output-dir outputs/train_dataset \
  --zip outputs/train_dataset.zip
```

Or use a text file with one folder per line. Blank lines and lines beginning with `#` are ignored:

```bash
uv run --no-sync python scripts/deployment/build_train_dataset_zip.py \
  --input-list dataset_paths.txt \
  --output-dir outputs/train_dataset \
  --zip outputs/train_dataset.zip
```

Useful options:

- `--require-reviewed`: fail if any input episode is not marked `reviewed`.
- `--keep-discarded`: include episodes marked `discarded`/`discard` instead of filtering them.
- `--chunks-size 1000`: set the output chunk size.
- `--overwrite`: replace an existing output directory and archive.

The resulting directory can be supplied to the normal fine-tuning command, for example:

```bash
bash examples/finetune.sh \
  --base-model-path /path/to/base_model \
  --dataset-path outputs/train_dataset \
  --embodiment-tag booster_t2_eqds \
  --output-dir outputs/checkpoint
```

The zip archive has the dataset directory as its top-level entry. Verify it before transfer:

```bash
unzip -t outputs/train_dataset.zip
(cd outputs && sha256sum -c train_dataset.zip.sha256)
```

---

## Prerequisites

- Model checkpoint: `nvidia/GR00T-N1.7-3B`
- Dataset in LeRobot format (e.g., `demo_data/libero_demo`)
- CUDA-enabled GPU
- Setup uv environment following README.md

| Platform | Installation |
|----------|-------------|
| **dGPU** (H100, A100, RTX 4090/5090, L20, RTX Pro 5000/6000, etc.) | `uv sync` — GPU deps (`flash-attn`, `onnx`, `tensorrt`) included |
| **[Jetson Thor](https://developer.nvidia.com/embedded/jetson)** | [Jetson Thor Setup](#jetson-thor-setup) (Docker or bare metal) |
| **[DGX Spark](https://developer.nvidia.com/dgx-spark)** | [DGX Spark Setup](#dgx-spark-setup) (Docker or bare metal) |
| **[Jetson Orin](https://developer.nvidia.com/embedded/jetson)** | [Jetson Orin Setup](#jetson-orin-setup) (Docker or bare metal) |

- dGPU local environment: use the installation commands below, then use the PyTorch or TensorRT commands in this guide
- Thor Docker or bare metal: skip to [Jetson Thor Setup](#jetson-thor-setup)
- Spark Docker or bare metal: skip to [DGX Spark Setup](#dgx-spark-setup)
- Orin Docker or bare metal: skip to [Jetson Orin Setup](#jetson-orin-setup)

### dGPU Installation

```bash
uv sync
```

GPU dependencies (`flash-attn`, `onnx`, `tensorrt`) are included in the default install.

## Download Model and Dataset

Download the finetuned model to a local directory (HuggingFace does not support nested repo paths directly):

```bash
uv run hf download nvidia/GR00T-N1.7-LIBERO \
  --include "libero_10/config.json" "libero_10/embodiment_id.json" \
  "libero_10/model-*.safetensors" "libero_10/model.safetensors.index.json" \
  "libero_10/processor_config.json" "libero_10/statistics.json" \
  --local-dir checkpoints/GR00T-N1.7-LIBERO
```

For demo dataset setup, see the [Data Format section in the main README](../../README.md#data-format).

---

## Quick Start: PyTorch Inference

Run inference on demo trajectories using PyTorch (no TRT setup needed):

```bash
uv run python scripts/deployment/standalone_inference_script.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --traj-ids 0 1 2 3 4 \
  --inference-mode pytorch \
  --execution-horizon 8
```

---

## Cheatsheet: G1 AWR Value Visualizer

Replace `CKPT` with either a concrete checkpoint directory or a training run
directory containing `checkpoint-N` subdirectories. A run directory resolves to
its highest numbered checkpoint. This regenerates the selected value curves and
serves the page at `http://127.0.0.1:8787`. The command samples `V(s)` every 10
frames (0.2 s at 50 Hz) and computes a fixed-40-frame Monte Carlo target from every
valid frame start; the original 40-frame training anchors remain marked on the chart:

```bash
cd /home/ubuntu/projects/Isaac-GR00T && CKPT=/path/to/new_checkpoint_or_run && .venv/bin/python scripts/deployment/g1_value_visualizer.py --checkpoint-path "$CKPT" --dataset-path /home/ubuntu/projects/gr00t--full-body-control/outputs/2026-08-07-progress-merged-v2 --output-path outputs/g1_value_visualizer --generate --replan-interval-frames 10 --host 127.0.0.1 --port 8787
```

---

## TensorRT Acceleration

The `trt_full_pipeline` mode (passed via `--inference-mode trt_full_pipeline`
in `standalone_inference_script.py`) accelerates all model components with
TRT engines. Speedup varies by platform — see benchmark tables below for
measured results on each device. The same pipeline is referred to as
`n17_full_pipeline` inside the engine-loading and build scripts
(`trt_model_forward.py`, `build_trt_pipeline.py`); the two names describe
the same set of engines.

| Component | Engine | Notes |
|-----------|--------|-------|
| ViT | **TRT** | Qwen3-VL Vision (24 blocks; online defaults to BF16, FP32 available) |
| LLM | **TRT** | Qwen3-VL Text Model (16 layers, with deepstack injection) |
| VL Self-Attention | **TRT** | SelfAttentionTransformer (4 layers, if present) |
| State Encoder | **TRT** | CategorySpecificMLP |
| Action Encoder | **TRT** | MultiEmbodimentActionEncoder |
| DiT | **TRT** | AlternateVLDiT (32 layers) |
| Action Decoder | **TRT** | CategorySpecificMLP |

Lightweight ops remain in PyTorch: `embed_tokens`, `masked_scatter`, `get_rope_index`, VLLN.

### TRT Export Modes

| Export mode | TRT components | PyTorch components | Typical use |
|-------------|----------------|--------------------|-------------|
| `dit_only` | DiT only | Backbone, state encoder, action encoder, action decoder | Legacy path and fallback/debug |
| `action_head` | State encoder, action encoder, DiT, action decoder | Backbone | Isolate action-head TRT accuracy/performance |
| `full_pipeline` | Backbone and action head | Lightweight glue ops listed above | Recommended fast path on dGPU, Thor, Spark, and Orin |

<details>
<summary>DiT-only mode (legacy from N1.6)</summary>

The `dit_only` export mode (`--export-mode dit_only`) optimizes only the action head DiT, leaving the backbone in PyTorch. This was the default in N1.6. For N1.7, **full_pipeline is recommended** as it accelerates the backbone (ViT + LLM) which dominates inference time.
</details>

### Online Server: TensorRT by Default

`gr00t/eval/run_gr00t_server.py --model-path ...` now defaults to
`--inference-mode tensorrt`. By default it reuses a verified engine cache, or
automatically runs ONNX export → TRT build → accuracy verification before
serving. `--trt-build-on-first-observation` is an opt-in alternative: the
server reads only checkpoint JSON metadata at startup, waits for the first real
observation, then derives the raw camera size, builds TRT, and loads the GPU
policy. Build or verification failures stop that first request; there is no
silent PyTorch fallback. Replay/dataset mode does not build TRT engines.

Activate the platform's deployment environment first (on Thor, use
`source scripts/activate_thor.sh`), then use that environment's `python`:

```bash
PYTHONPATH=. python gr00t/eval/run_gr00t_server.py \
  --model-path /path/to/local/checkpoint \
  --embodiment-tag NEW_EMBODIMENT --device cuda:0 \
  --host 127.0.0.1 --port 5555
```

- Engines default to `<checkpoint>/trt_online/<embodiment>/engines`. Override
  with `--trt-engine-path /writable/dedicated/engines` for read-only checkpoints.
  This is a managed cache directory, not a directory for unrelated files.
- Automatic builds default to **optimized full-pipeline BF16** (including ViT),
  batch 1, without quantization. Cross-attention K/V reuse, fused projections,
  and action-head CUDA graphs are enabled. Dynamic RTC previous actions,
  overlap/frozen-prefix settings, ramps, and RTC reset update persistent input
  buffers without recapturing the graph. Capture failures or changed input
  signatures use eager optimized TRT, preserving RTC rather than dropping it.
  `--trt-execution-profile baseline` selects the original execution path;
  default `auto` also retains baseline for RECAP checkpoints, whose dynamic
  conditions are not supported by the optimized runner.
- Online ViT precision defaults to BF16; rotary buffers/calculation and attention
  softmax retain FP32. Use `--trt-vit-precision fp32` (T2 launcher:
  `T2_GR00T_TRT_VIT_PRECISION=fp32`) for the previous conservative precision.
  Precision is part of the managed cache identity and export metadata: switching
  precision triggers export/build/verification once, then unchanged starts reuse
  the verified bundle. Verification failures stop startup, without silently
  reducing accuracy checks or changing the backend. No calibration dataset is
  required for BF16. Manual builds keep the previous FP32 ViT default; pass
  `--vit-precision bf16 --quantization none` to the pipeline or exporter to match
  online builds. FP8/NVFP4 recipes cannot be combined with this override.
  Optional ONNX Runtime checks skip BF16 inputs because their NumPy interface
  cannot represent them; the mandatory online TensorRT final-action/RTC checks
  remain enabled with the same threshold.
- Optimized automatic builds verify both ordinary actions and changing RTC
  inputs (ramped, training-time, updated ramp, and reset) against PyTorch. The
  minimum final-action cosine across these cases must exceed 0.99. Missing
  optimized constants/K/V engines or RTC verification invalidate the cache.
- No training dataset is needed: deterministic RGB and checkpoint state
  statistics supply synthetic inputs for export and numerical verification.
  `--trt-image-size 480 640` is raw RGB **height width**; change it to match
  your camera aspect/layout. Existing runtime grid checks reject incompatible
  camera grids rather than silently changing image embeddings.
- With `--trt-build-on-first-observation`, `--trt-image-size` is ignored for
  the initial build. The first observation must contain batched RGB arrays
  shaped `(1,T,H,W,3)`. Each camera's raw `H,W` is inferred independently, so
  mixed camera resolutions are supported without resizing the observations.
  Export and verification use deterministic RGB with these per-camera sizes
  and checkpoint-derived state statistics. The first action request waits for the build and should use a client
  timeout long enough for ONNX/TRT compilation.
- A cache manifest records checkpoint/source paths, file sizes and modification
  times, embodiment, crop/image settings, and GPU/CUDA/PyTorch/TRT versions.
  Missing, incomplete, or stale caches rebuild. No file checksums are used.
  Unchanged restarts reuse engines and print `Reusing verified TensorRT engines`;
  a rebuild prints `TRT cache miss:` with the changed identity fields or cache error.
  Source tracking currently includes all `gr00t/**/*.py` and TRT Python modules,
  including runtime-only code: editing these files or changing their timestamps
  can trigger a rebuild even when the exported computation is unchanged. Preserve
  timestamps when syncing files (for example, `rsync -a`); do not delete the cache.
  Loading engines and warming up/capturing CUDA graphs still happen in each new
  serving process; those steps are not ONNX export or TensorRT engine compilation.
- The first build can take a long time and consume significant GPU memory;
  eager builds run in a child process before the serving model is loaded.
  First-observation builds keep the server alive but delay the first action;
  the GPU policy is loaded only after the child build completes. Parallel
  starts sharing a cache serialize through a lock. Wait for
  `Online inference backend ready: TensorRT` before relying on action output.
  The detailed build log is `engines-build.log` beside the engine directory.
- Verification requires finite final-action cosine **> 0.99** against PyTorch
  on the same synthetic observation. This is a numerical smoke test, not
  task-success, latency, concurrency, or physical robot validation.
- Explicitly retain the old backend with `--inference-mode pytorch`.
  The first-observation TRT option is ignored in PyTorch mode; PyTorch still
  loads and starts exactly as before.
  Offline/Hugging Face settings are inherited by the build subprocess; the
  checkpoint and required tokenizer/vision-processor assets must already be local.

#### Camera-size mismatches after switching to TRT

PyTorch and TRT use the same checkpoint processor, including optional
`--shared-camera-crop`. However, the ViT engine freezes the **processed** image
grid, positional/rotary buffers, attention chunks, and total patch count at
export time. Aspect-preserving preprocessing can produce different grids for
4:3 and 16:9 input, even with the same `image_target_size`. Synthetic verification
can pass for the default 480x640 images while the real cameras remain incompatible.

Use the decoded RGB **height and width**, not the training crop/target size, for
`--trt-image-size HEIGHT WIDTH`. Keep the checkpoint processor and crop option
consistent with the working PyTorch deployment. Restarting the managed server
with the corrected size rebuilds and verifies the cache automatically; no manual
cache deletion is necessary. For the T2 launcher, set
`T2_GR00T_TRT_IMAGE_HEIGHT` and `T2_GR00T_TRT_IMAGE_WIDTH` before launch when using
an eager synthetic build (`T2_GR00T_TRT_BUILD_ON_FIRST_OBSERVATION=0`). This single
size describes all synthetic camera views. The default first-observation build
instead infers every camera's size, including mixed resolutions, and records
them in the managed cache identity. For manual synthetic export/build/verify,
pass `--synthetic-image-sizes-json '{"ego_view": [448, 544], "wrist_left": [508, 676], "wrist_right": [508, 676]}'`
with all checkpoint video keys to override the common size. Do not
stretch or pad every camera just to silence a TRT shape error.

New exports record `raw_video_shapes` (B,T,H,W,C), `vit_grid_thw` (one observation),
and `vit_pixel_values_shape` (the exported engine batch) in `export_metadata.json`.
Runtime checks reject grid order/count and static patch-shape mismatches before
executing the ViT engine, and policy errors include the actual raw camera shapes.
Manual exports require re-export/build/verify with the correct observation layout
(or `--synthetic-image-size HEIGHT WIDTH` for synthetic input). These checks do
not establish real-camera compatibility until a real observation passes inference.

### Build TRT Engines

The unified `build_trt_pipeline.py` script runs all steps (export ONNX → build engines → verify accuracy → benchmark) in a single command:

```bash
uv run python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --flat-e2e
```

> **Finetuned models:** Replace `--model-path` with your checkpoint path. The pipeline is identical for base and finetuned models.

For a custom finetuned embodiment whose deployment machine does not have the
training dataset, pass `--synthetic-observation`. The exporter then uses the
checkpoint's saved modality config and statistics only; the default dataset
path remains unchanged when this flag is absent. See
[`examples/G1Joint/README.md`](../../examples/G1Joint/README.md) for the direct
43-DoF G1 joint-control commands.

> **Note:** Engine build takes ~2-5 minutes depending on GPU. Engines are GPU-architecture-specific and must be rebuilt for different GPUs.

> **Batch size:** The `--batch-size` value is baked as a **static** dimension into the ONNX and TRT models. Engines built with one batch size cannot be used with a different batch size at runtime. If you need a different batch size, re-run the full pipeline (`--steps export,build,verify`) with the new `--batch-size` value.

> **ONNX exporter:** The baseline N1.7 TRT export path uses PyTorch's legacy ONNX exporter explicitly (`dynamo=False`) for all components. Keep this explicit in custom export code as well: the dynamo exporter can specialize dynamic sequence dimensions such as `vl_seq_len`, which breaks TensorRT runtime flexibility for different token lengths.

You can also run a subset of steps:

```bash
# Export + build only (skip verify and benchmark)
uv run python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --steps export,build
```

<details>
<summary>What each step does</summary>

The pipeline runs 4 steps in sequence:

1. **Export to ONNX** (`export`) — Exports all model components (LLM, VL Self-Attention, State Encoder, Action Encoder, DiT, Action Decoder) to ONNX format under `<output-dir>/onnx/`.
2. **Build TensorRT Engines** (`build`) — Compiles each ONNX model into a GPU-specific TensorRT engine under `<output-dir>/engines/`.
3. **Verify Accuracy** (`verify`) — Runs PyTorch vs TRT output comparison. Expected: `Cosine Similarity: 0.999+` (PASS).
4. **Benchmark** (`benchmark`) — Measures E2E latency for PyTorch Eager, torch.compile, and TRT modes.

Each step can be run individually via `--steps <step>`. Verbose logs are written to `<output-dir>/pipeline.log`.
</details>

---

### Optional Thor quantization and execution optimization

The [Jetson AI Lab recipe](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)
adds `--execution-profile optimized` (cross-attention K/V caching, projection
fusion, and CUDA graphs) and `--quantization fp8|mixed_nvfp4`. Baseline execution
and unquantized BF16 remain the defaults. Optimized execution requires
`--export-mode action_head` or `full_pipeline` (the default).

The Thor installer includes the quantization dependencies.

```bash
python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo --embodiment-tag LIBERO_PANDA \
  --output-dir gr00t_trt_optimized_mixed_nvfp4 --batch-size 1 \
  --execution-profile optimized --quantization mixed_nvfp4 \
  --calib-dataset-path demo_data/libero_demo --calib-size 10
```

Use representative calibration observations from the target embodiment.
ModelOpt is required only for quantization. Build the baseline and optimized
engines in separate output directories with the same checkpoint, inputs, and
software stack. Standalone `trt_full_pipeline` inference reads the profile and
precision from the selected engine directory's metadata; select it with
`--trt-engine-path gr00t_trt_optimized_mixed_nvfp4/engines`.

## Performance

### Benchmark Results

These refreshed measurements report the median synchronized complete local policy
call, including preprocessing and action decoding, excluding RPC. Each run uses
the full N1.7 LIBERO `libero_10` checkpoint (32 DiT blocks), `LIBERO_PANDA`, batch
size 1, action horizon 40, four denoising steps, and the same episode-zero/step-zero
observation: `image` and `wrist_image`, each 256×256, producing 156 VLM tokens.
Each backend uses 10 untimed warmups and 20 timed calls per repetition, seed 42,
and disabled cuDNN autotuning. All six devices report the median of 60 calls
pooled across three independent repetitions for eager, compile and baseline TRT.
Thor has a separate 20-call mixed NVFP4 series. `torch.compile` compiles the DiT
action head with `max-autotune` on every device; the backbone remains eager.

Values below are milliseconds for the complete call. Previous numbers obtained
by summing component timings have been removed from this comparison.

| Device | PyTorch eager | torch.compile | TensorRT full pipeline | TensorRT optimized + mixed NVFP4 |
|--------|---------------|---------------|------------------------|---------------------------------|
| H100 80GB HBM3 | 101.5 | 53.4 | 22.9 | — |
| RTX Pro 6000 Blackwell Server Edition (96 GB) | 75.7 | 52.1 | 24.7 | — |
| L40 | 123.7 | 66.8 | 35.0 | — |
| DGX Spark | 200.8 | 183.1 | 116.6 | — |
| AGX Thor (120 W) | 111.5 | 100.5 | 77.6 | 35.9 |
| Jetson Orin (30 W) | 500.1 | 412.4 | 312.2 | — |

All devices use eight PyTorch CPU threads and one interop thread. Effective CPU
quotas are 12 cores for H100/L40/Spark/Thor and 8 cores for RTX/Orin. Thor 120 W
and Orin 30 W were measured with `jetson_clocks` enabled: CPU, GPU and memory
clocks fixed at the maxima allowed by those power modes. MAXN was not compared.
All TRT rows passed the existing 0.99 final-action cosine threshold; this does
not measure closed-loop task success.

To select the same complete-policy-call measurement used above, benchmark the
already-built, device-specific engines with `--flat-e2e` and replay the same
frozen raw observation on every device:

```bash
uv run python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --output-dir ./gr00t_trt_deployment \
  --steps benchmark \
  --flat-e2e \
  --observation-path /absolute/path/to/canonical-observation.npz \
  --warmup 10 \
  --num-iterations 20
```

`--observation-path` accepts a NumPy NPZ containing the raw observation arrays
under `observation.video.<camera>`, `observation.state.<key>` and
`observation.language.<key>`. Supply the same saved episode-zero/step-zero NPZ
on each device; keys, shapes and dtypes must match the checkpoint's dataset
modalities. Language arrays must use the matching NumPy string dtype, not
pickled objects. Cached `processed.*` arrays are ignored: preprocessing runs
inside each timed policy call. The frozen NPZ is a separately supplied input,
not included in this repository. A newly decoded or different observation does
not establish an identical-input reproduction of the published table.

Repeat the command three times and pool the 60 raw complete-call samples per
backend, with the model, runtime, CPU and power/clock configuration above.
Without `--flat-e2e`, the benchmark retains its component-timing default and
sums independently measured components; those results are not comparable to
this table. `--observation-path` cannot be combined with trajectory timing.

### Standalone Inference with TRT

The standalone inference script serves as both an accuracy validation and a reference for deploying TRT inference in your own code. It runs per-step inference on real trajectories and compares action predictions:

```bash
uv run python scripts/deployment/standalone_inference_script.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --traj-ids 0 1 2 3 4 \
  --inference-mode trt_full_pipeline \
  --trt-engine-path ./gr00t_trt_deployment/engines \
  --save-plot-path ./output/trt_inference.png
```

Expected accuracy: MSE/MAE match PyTorch within noise. TRT produces identical action quality. Speedup varies by platform — run `build_trt_pipeline.py --steps benchmark --flat-e2e` on your hardware for exact numbers.

### Optional: LIBERO Closed-Loop Sim Evaluation

To validate TRT accuracy in end-to-end robotic tasks, run the LIBERO closed-loop evaluation. This requires a separate environment setup (~10-30 min, MuJoCo simulator + dependencies).

<details>
<summary>Setup, commands, and results (H100, 20 episodes)</summary>

Task: `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it`, 20 episodes:

| Mode | Success Rate |
|------|-------------|
| PyTorch | 100% (20/20) |
| TRT (n17_full_pipeline) | 95% (19/20) |

Difference is within simulation noise (p >> 0.05).

> **Note:** Use `--n-envs 1` for TRT evaluation (ViT engine has static shapes for single-observation inference).

```bash
# One-time LIBERO setup (~10 min)
bash gr00t/eval/sim/LIBERO/setup_libero.sh

# Activate LIBERO venv and install additional deps
source gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/activate
uv pip install diffusers transformers accelerate safetensors torchcodec

# TRT full pipeline evaluation
python gr00t/eval/rollout_policy.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --env-name "libero_sim/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it" \
  --n-episodes 20 --n-envs 1 --max-episode-steps 504 \
  --trt-engine-path ./gr00t_trt_deployment/engines \
  --trt-mode n17_full_pipeline
```
</details>

> Run `python scripts/deployment/build_trt_pipeline.py --steps benchmark --flat-e2e` to generate benchmarks for your hardware.

---

## Platform-Specific Setup

> Jetson and Spark platforms use different dependency stacks than dGPU. Thor and Orin use JetPack 7.2 / CUDA 13.2 with PyTorch 2.13.0 from the [PyTorch cu132 index](https://download.pytorch.org/whl/cu132). Spark uses CUDA 13.0 with PyTorch 2.10.0 from the [Jetson AI Lab cu130 index](https://pypi.jetson-ai-lab.io/sbsa/cu130).

> ⚠️ **aarch64 users (Spark / Thor / Orin):** After running `install_deps.sh`, always
> activate the venv with `source .venv/bin/activate && source scripts/activate_<platform>.sh`
> (`activate_spark.sh`, `activate_thor.sh`, or `activate_orin.sh`) and run the example
> commands with **plain `python`** / `torchrun`, not `uv run python` / `uv run torchrun` —
> the latter re-syncs against the root `pyproject.toml` (x86_64 Python 3.12) and destroys
> the platform-specific environment. This applies to every platform below; see also the
> [aarch64 note in the main README](../../README.md#set-up-the-environment).

### Shared Docker Workflow

The Docker steps below are identical across Thor, Spark, and Orin except the image tag
(`gr00t-thor`, `gr00t-spark`, or `gr00t-orin`). Each platform section builds its image, then
reuses these steps:

1. **Download the model** once on the host — see [Download Model and Dataset](#download-model-and-dataset).
2. **Start an interactive session** (replace `<profile>` with `thor`, `spark`, or `orin`):

```bash
docker run -it --rm --runtime nvidia --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network host \
  -v "$(pwd)":/workspace/repo \
  -v "${HF_HOME:-${HOME}/.cache/huggingface}":/root/.cache/huggingface \
  -w /workspace/repo \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  gr00t-<profile> \
  bash
```

Then run the platform's TRT pipeline command inside the container (shown per platform below).

### Jetson Thor Setup

Thor uses JetPack 7.2 / Jetson Linux 39.2, CUDA 13.2, Python 3.12, and
PyTorch 2.13.0 from the PyTorch cu132 index. Older JetPack releases are no
longer supported. Thor and Orin share one CUDA 13.2 / PyTorch 2.13.0
`flash-attn` wheel containing both `sm_87` and `sm_110` kernels. The installer
builds it when a local or cached wheel is unavailable.
There are two ways to run on Thor: Docker (recommended) or bare metal.

#### Minimal online inference (TensorRT included)

For T2 deployment without training, dataset replay, or quantization, use the
separate minimal installer instead of `install_deps.sh`. This profile retains
PyTorch, ONNX export, TensorRT engine building, verification, and full-pipeline
online inference.

Set `T2_GR00T_MODEL` to the local checkpoint produced by fine-tuning on your own
T2 demonstrations. **Use the same robot-side motion control policy for data
collection and deployment.** See the [Booster T2 fine-tuning guide](../../examples/T2MotionToken/README.md#fine-tuning).

```bash
bash scripts/deployment/thor/install_inference_deps.sh

# In each new shell (also required before launching into tmux):
source .venv-inference/bin/activate
source scripts/activate_thor.sh
export T2_GR00T_PYTHON="$PWD/.venv-inference/bin/python"
export T2_GR00T_INFERENCE_MODE=tensorrt

export T2_GR00T_MODEL="/path/to/your/finetuned_t2_checkpoint"
# Allow missing backbone/processor assets to download on the first run.
export T2_GR00T_OFFLINE=0
bash scripts/deployment/start_t2_motion_token.sh ROBOT_IP "Pick up the yellow toy."
```

Both Thor installers (`install_inference_deps.sh` and `install_deps.sh`, also
shared with Orin) automatically probe **PyPI, Aliyun, and Tsinghua** in parallel
before installing Python dependencies. Each probe fetches the package index and
a 256 KiB wheel sample, with a 2-second connection timeout and 3-second limit per
request (normally at most about 8 seconds overall). Selection uses index latency
plus normalized download time, not just ping or a HEAD request. Failed sources
are excluded; if all probes fail, the installer warns and falls back to PyPI,
which may still work from uv's cache. Auto probing requires `curl`.

No extra options are needed. To skip probing and explicitly select a source:

```bash
GR00T_PYPI_INDEX=aliyun bash scripts/deployment/thor/install_inference_deps.sh
# Choices: auto (default), pypi, aliyun, tsinghua
```

The installer also defaults to **per-wheel GPU download selection**: it probes
the exact locked Python 3.12/aarch64 wheel from PyTorch's `download` and
`download-r2` endpoints and the SJTU PyTorch mirror, and TensorRT wheels from
NVIDIA's `.com` and `.cn` endpoints. Each candidate receives a bounded 256 KiB
download probe, with at most six simultaneous requests. Missing wheels,
timeouts, and HTML challenge pages are excluded; if every candidate fails,
that wheel retains its original URL. The winner can differ for each wheel.
This does not substitute CPU wheels, another CUDA build, architecture, or version.

Dedicated PyTorch/NVIDIA **logical package indexes stay unchanged**; only the
download URL of the same locked artifact changes. All existing hashes remain
in place for uv's full-download verification. For PyTorch wheels without a
locked SHA256, only PyTorch-owned endpoints are eligible, not the third-party
SJTU mirror; the currently locked `torch` wheel has this limitation. Metadata
hashes are not treated as wheel hashes. A speed probe is not an integrity check:
a subsequent full-download hash failure stops installation.

Set `GR00T_GPU_WHEEL_SOURCE=official` to skip GPU probes and retain the original
locked URLs. This is independent of `GR00T_PYPI_INDEX`, which controls general
PyPI packages. Both kinds of URL remapping use a temporary lockfile copy,
retaining pinned versions and hashes; repository manifests/lockfiles and global
pip/uv configuration are not changed. If a mirror has not synced a pinned
artifact yet, rerun with `GR00T_PYPI_INDEX=pypi GR00T_GPU_WHEEL_SOURCE=official`.
This selection does not change apt, GitHub, or Hugging Face downloads, and small
NVIDIA metadata/source archives retain their original URLs.

The launcher detects its platform automatically. T2 Thor defaults to inference
only: **no exporter and no `.venv_data_collection` requirement**. The inference
process provides model selection and VLA controls on its lightweight page at
`http://<server-ip>:8090/`. Detection reads device-tree model/compatible in procfs
or sysfs, with a GPU-name fallback; it does not classify all ARM/Jetson machines
as Thor. No platform selection or separate startup command is needed.

Other hosts automatically start the recording exporter and unified console.
`T2_VLA_RECORD=auto` is the default; explicit `0` disables recording on any host,
and explicit `1` enables it even on Thor. Only recording mode requires the
collector environment; `BOOSTER_DATA_ENV` overrides its location. The lightweight
page uses the existing inference environment and no dataset/video dependencies.
Set `T2_TELEOP_ROOT` if the teleoperation checkout is not a sibling or
`~/booster_whole_body_teleoperation`. Model controls share the existing page,
without a second web server. Set `T2_MODEL_SELECTION=off` on both sides for
explicit-model/noninteractive deployment.

Inference-only mode defaults to `0.0.0.0:8090`; use `T2_VLA_WEB_PORT` to change it.
Recording mode uses the shared console on `8090` (`T2_VLA_RECORD_WEB_PORT`) and
an internal adapter API on `127.0.0.1:8091` (`T2_VLA_WEB_PORT`). Update the robot's
`T2_CONSOLE_URL` when changing the user-facing port.

In recording mode, the console runs in a separate `<T2_TMUX_SESSION>-console` tmux session so policy
shutdown/restarts do not interrupt pending dataset writes. A compatible console
is reused; an occupied port with different robot/prompt/backend settings fails
without killing anything. After safely stopping the robot and waiting for saves,
stop the console from its web page rather than killing its tmux session.

T2 inference is **uncapped by default** (`T2_GR00T_INFERENCE_HZ=0`). Once a
request completes, the adapter checks incoming observations/control and starts
the next request without an intentional rate-limit delay. It still waits when
paused or valid observations are unavailable, and only one policy request is
in flight. Set a positive `T2_GR00T_INFERENCE_HZ` explicitly if a deployment needs
a cap. Restart the adapter to apply changes; an existing tmux session retains
its original arguments. This setting controls chunk generation, not the
robot-side decoder's frame rate, and does not change RTC behavior.

For checkpoints with video `delta_indices=[0]`, the adapter also defaults to
decoding only the newest valid queued JPEG for each camera. It still processes
state and hand feedback, preserves each selected frame's original receive/source
timestamps, and retains the existing decode-all behavior for checkpoints that
need video history (or whose modality contract has not loaded yet). Each receive
pass processes at most 512 packets so a busy publisher cannot indefinitely delay
control handling or inference. Set `T2_GR00T_COALESCE_CAMERA_FRAMES=0` to compare
against decode-all behavior without changing the checkpoint's image processing.

Adapter stage timings are enabled by default and logged every five seconds;
only the inference selected for each log requests detailed server profiling.
Other requests skip policy-stage timers and profiling CUDA events. Set
`T2_GR00T_TIMING_LOG_INTERVAL_S=0` to disable detailed profiling and timing logs.
The dashboard's `/api/status` still reports basic `inference.timing_ms` and
`inference.input_stats` on every inference; `policy_*` timings are present only
on sampled calls, not copied from an older observation. Sampling does not add
observation queues, change RTC inputs, or change model precision.
`poll`, `receive`, `observation`, `rpc`, and `publish` partition the current
iteration through token publication; `cycle` is their sum. `camera_decode` is a
subset of `receive`, not an additional stage. `interval` measures time between
successful token publications, including intervening waits and logging. The
existing `latency_ms` remains policy RPC latency, not pure GPU execution time.
The adapter also requests server timings: `policy_preprocess`,
`policy_model_and_transfer`, `policy_decode`, and `policy_total`. They are
subcomponents of `rpc`, not extra adapter stages. `policy_model_and_transfer`
includes model execution and the existing blocking action copy to CPU; it is
not a pure GPU event measurement. Normalized actions reuse that same CPU copy
for RTC feedback instead of transferring them a second time.
The policy also reports `processor`, `collate`, `dtype`, and model-stage timings.
`model_prepare_cpu`, `backbone_cpu`, and `action_head_cpu` measure host execution;
their `_gpu` counterparts use CUDA events (including stream idle time between
submissions), read after the existing blocking action copy, without additional
device synchronization. Full TRT also reports `vit_gpu`, `backbone_bridge_gpu`,
and `llm_gpu`. These nested stages must not be added to the enclosing totals.
The periodic `runtime` line identifies `optimized_cuda_graph` versus eager
action-head fallback, ViT/LLM `cuda_graph` versus `async_eager`, and cumulative
backbone metadata cache hits/misses. `image_preprocess=uint8_lut` identifies the
validated CPU image shortcut (`original` means the normal processor is used).
Online BF16 preprocessing reports `image_preprocess=uint8_lut_bf16`: its lookup
table stores the exact bits obtained by normalizing uint8 values in FP32 and
then converting to BF16, so patch packing skips the full FP32 pixel buffer and
its subsequent dtype-conversion allocation. First-use geometry/configuration
checks compare against the normal processor followed by the same BF16 cast;
a mismatch falls back to the original processor. Single-frame image transforms
and single-sample state collation also skip redundant stacks. Returned buffers
remain independently owned; no image features or observations are carried over
from an earlier request, and no cross-request queue is introduced. Disable these
shortcuts with `T2_GR00T_INFERENCE_CACHE=0` to retain the original preprocessing.

Observation receiving/JSON parsing now runs in a dedicated socket-owning thread
during inference. `receive` measures only the foreground drain/assembly work,
not all receiver CPU work. Raw receive timestamps are preserved. The bounded
4096-packet FIFO reports overflow as `background_dropped`; a nonzero value means
observations were lost and needs investigation, especially for history models.
Set `T2_GR00T_BACKGROUND_RECEIVE=0` to restore synchronous reception.

The updated `boosterteleoplxp/scripts/start_t2_gr00t_robot.sh` additionally enables
a dedicated latest-per-stream inference channel on port **5568**, sampled at the
bridge publication cadence (normally 50 Hz). The full recording channel on 5560
is unchanged. The GR00T launcher prefers 5568 and falls back to 5560 after a
one-second startup probe for older bridges. It continues monitoring 5568 after
startup fallback and automatically switches when that channel supplies a state
packet, discarding the pending full-stream backlog. The normal startup sequence
is **adapter/web UI → model selection → bridge startup → automatic observation
connection**. Both bridge ports may be absent until selection completes; the
adapter keeps the web UI available and waits without requiring a restart or
starting the bridge first. The one-second probe is not a model-selection
deadline. Camera-only packets do not
trigger switching. History models stay on the full stream. Each timing line and
`input_stats` report `input_endpoint` (printed as `input=...`) and
`background_pending` so launch arguments cannot be mistaken for the actual
selected channel. A running inference-channel connection still relies on ZMQ
reconnection after a bridge restart; this is not an automatic stall failover.
Checkpoints needing nonzero state or
video history offsets use the full stream. Set `T2_ROBOT_INFERENCE_PORT=0` on
both launchers to disable this channel. Update and restart **both repositories'
processes** to use it; changing only GR00T retains the old full-rate source.

Inference caches retain only one prompt/token/grid entry. Image pixels, normalized
states and actions are always recomputed. Qwen3-VL tokenization/chat templates
are reused for unchanged text and image geometry; changes invalidate the entry.
The deterministic shared-camera evaluation replay plan is also reused, avoiding
per-frame Albumentations reconstruction. Large multi-camera observations are
resized/cropped in parallel on up to three persistent CPU workers, each with its
own replay transform; small or single-camera inputs remain sequential. Mixed raw image sizes retain the exact
existing crop/resize behavior; masks, random transforms and training use the
original path. Set `T2_GR00T_INFERENCE_CACHE=0` (`--no-inference-cache` on the
server) to compare without these caches.
TRT caches token-dependent position IDs, padding and placeholder metadata using
CPU-side token/mask/grid equality, removing repeated GPU-to-CPU-dependent RoPE
and padding work. Unknown/GPU-side token metadata uses the uncached path.
The CPU Qwen2-VL fast image processor additionally uses a 256-value-per-channel
normalization lookup and direct temporal patch packing for uint8 inference
images, avoiding float image intermediates and repeated batch stacks. Resize
still uses the original processor's implementation. On the first call for each
input geometry/configuration, the result is checked for exact tensor equality
against the original processor; a mismatch disables the shortcut. Unsupported
processors and input types keep the original path. No image features are reused.

ViT and LLM TRT engines use asynchronous execution with uninitialized output
buffers rather than zero-filling and synchronizing after every engine call.
With inference caches enabled, the ViT engine captures one CUDA graph after
warmup, checks it against the eager output, and copies fresh inputs before every
replay. LLM graph capture is now **off by default**: the deployed Thor LLM engine
has failed capture, so it uses ordinary asynchronous TRT while keeping all other
inference caches and action-head graphs enabled. To explicitly test a compatible
LLM engine, set `T2_GR00T_TRT_LLM_CUDA_GRAPH=1` before running the launcher; for a
direct server invocation use `GROOT_TRT_LLM_CUDA_GRAPH=1`. The launcher explicitly
forwards the setting into the policy command, including when tmux is already
running. These switches do not select PyTorch or change model precision.
Changing text or pixels with the same tensor signature does not reuse old
features. A shape/dtype/device change retires the graph before updating the
execution context and uses the asynchronous eager path thereafter; capture or
verification failure also falls back without changing precision. Warmup and
capture use the same CUDA stream. Backbone capture temporarily uses an isolated
CUDA generator state and restores the original state even if capture fails,
preventing an invalidated capture from breaking subsequent random sampling or
existing action-head graphs. Capture failure ends the capture scope,
waits for outstanding work, recreates the TRT execution context and input shapes,
then retries ordinary asynchronous TRT. Only one concise warning is emitted and
capture is not retried for that engine instance. If ordinary TRT also fails, the
error propagates instead of reporting successful recovery. The existing
action CPU copy remains the completion boundary. Graph buffers belong to the
sequential policy execution stream, not concurrent inference requests.
These are runtime-only optimizations: restart the policy server after syncing
the code; compatible TRT engines do not need rebuilding. The first inference
includes validation/warmup/capture and should be excluded from timing comparisons.
Shared backbone/action-head input tensors are transferred to the device once
per call rather than transferring the same image batch twice; target dtype and
values remain unchanged. Transfers are enqueued on the current CUDA stream
without a blocking synchronization after each tensor; the existing action CPU
copy still establishes completion before decoding. The TRT backbone also omits unused action/state fields
from its own input mapping when metadata caching is enabled.
RTC semantics, crop geometry, model precision, denoising steps, and system power
settings are unchanged. These runtime-only changes do not require new engines.
Policy and adapter OpenCV workers default to one to avoid nested CPU worker
oversubscription. Override `T2_GR00T_OPENCV_THREADS` (server/adapter option
`--opencv-threads`); zero disables OpenCV parallel workers.

The T2 launcher sets policy CPU/BLAS thread limits to eight by default to avoid
unbounded CPU oversubscription; override with `T2_GR00T_CPU_THREADS`. Optimized
BF16 execution is selected by `T2_GR00T_TRT_EXECUTION_PROFILE=auto` (default).
For comparison or rollback, set `T2_GR00T_TRT_EXECUTION_PROFILE=baseline`.
Changing profiles rebuilds the managed bundle, and the first request can block
while export/build/verification runs. Restart both the policy server and adapter
after updating; attaching an existing tmux session does not apply new code or
environment settings. Pause robot actuation during deployment validation.

This requires Jetson Linux 39.2, Python 3.12, `uv`, and the JetPack CUDA runtime.
The T2 launcher additionally needs `tmux` (`sudo apt-get install -y tmux`).
The installer creates **`.venv-inference`**, leaving `.venv` and system Python
untouched. It installs the same PyTorch cu132 versions as the full Jetson stack,
and the same TensorRT version range, but omits FlashAttention, ModelOpt,
training-only dependencies, development extras, FFmpeg, and CUDA development
package installation. PyTorch's own runtime
dependencies (including Triton where required by its wheel) are still installed.
Without `flash-attn`, the PyTorch backbone falls back to SDPA during reference
inference and export; the built engines still accelerate the full pipeline.
This does not shrink the checkpoint or promise a particular inference rate.

The installer checks GPU availability, TensorRT builder/plugin initialization,
model registration, and online/export/build/verify entry points without loading
model weights or connecting to a robot. Pandas remains
because the current model/server import chain imports dataset utilities;
`torchcodec` is loaded lazily and is not needed for live camera frames. Dataset
replay/video decoding, `torch.compile`, and FP8/NVFP4 quantization are outside
this profile. Use the full installer in a separate environment for those
workflows. `activate_thor.sh` may warn about missing `ptxas`; the unquantized TRT
path does not use `torch.compile` and the minimal installer does not install it.

The T2 launcher defaults to building optimized full-pipeline BF16 engines (including
ViT) from the first real observation, with quantization disabled (RECAP uses
baseline). Ordinary and dynamic RTC actions are verified against PyTorch and
cached on this device; do not copy engines built
on another GPU. First-build time is not steady-state inference latency. Measure
the actual three-camera T2 checkpoint on Thor before enabling robot execution;
the LIBERO benchmark table is not a T2 throughput guarantee.

Do **not** use root `uv sync` or `uv run` for the minimal environment; use its
`python` directly and keep `T2_GR00T_PYTHON` set, since the T2 launcher otherwise
prefers `.venv`. After all Hugging Face assets have been cached and offline model
loading succeeds, set `T2_GR00T_OFFLINE=1` for offline deployment. The robot-side
bridge, decoder, and controller are still required and are not installed here.

<details>
<summary><strong>Docker (Recommended)</strong></summary>

Build the Thor container from the repo root:

```bash
cd docker && bash build.sh --profile=thor && cd ..
```

Then follow the [Shared Docker Workflow](#shared-docker-workflow) (image `gr00t-thor`) to download the model and start the container. Inside the container, run the full TRT pipeline (export, build, verify, benchmark):

```bash
python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --flat-e2e
```
</details>

<details>
<summary><strong>Bare Metal</strong></summary>

```bash
# One-time install (validates JetPack 7.x/R39, installs FFmpeg, uv, CUDA 13.2
# dev packages when needed, Python deps, and a source-built flash-attn wheel)
bash scripts/deployment/thor/install_deps.sh

# In each new shell
source .venv/bin/activate
source scripts/activate_thor.sh
```

Then run the TRT pipeline or PyTorch inference as shown in the [TensorRT Acceleration](#tensorrt-acceleration) and [Quick Start](#quick-start-pytorch-inference) sections above.
The activation script exports the PyTorch and CUDA library/include paths that `torchcodec`
and `torch.compile` need on Thor.
If you later run `uv sync`, rerun the Thor installer to restore the locally built wheel.
</details>

---

### DGX Spark Setup

Spark uses CUDA 13 and Python 3.12 like Thor, but requires a dedicated dependency stack and
source-built `flash-attn` for `sm121`. TensorRT is pinned to 10.16.1.11 because
10.15.1 fails to compile the optimized Action Encoder at batch size 2. There are two ways
to run on Spark: Docker (recommended) or bare metal.

<details>
<summary><strong>Docker (Recommended)</strong></summary>

Build the Spark container from the repo root:

```bash
cd docker && bash build.sh --profile=spark && cd ..
```

Then follow the [Shared Docker Workflow](#shared-docker-workflow) (image `gr00t-spark`) to download the model and start the container. Inside the container, run the full TRT pipeline (export, build, verify, benchmark):

```bash
python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --flat-e2e
```
</details>

<details>
<summary><strong>Bare Metal</strong></summary>

```bash
# One-time install (installs NVPL libs, uv, Python deps, source-builds flash-attn for sm121, and builds
# torchcodec from source against the system FFmpeg runtime)
bash scripts/deployment/spark/install_deps.sh

# In each new shell
source .venv/bin/activate
source scripts/activate_spark.sh
```

Then run the TRT pipeline or PyTorch inference as shown in the [TensorRT Acceleration](#tensorrt-acceleration) and [Quick Start](#quick-start-pytorch-inference) sections above.
If you later rerun `uv sync`, rerun `bash scripts/deployment/spark/install_deps.sh` so the
Spark-specific `flash-attn` build is restored and revalidated.
</details>

---

### Jetson Orin Setup

Orin uses JetPack 7.2 / Jetson Linux 39.2, CUDA 13.2, Python 3.12, and PyTorch 2.13.0 from the PyTorch cu132 index. JetPack 6.x / Jetson Linux R36 is no longer supported. Orin and Thor share one CUDA 13.2 / PyTorch 2.13.0 `flash-attn` wheel containing both `sm_87` and `sm_110` kernels; the installer builds it when a local or cached wheel is unavailable.
There are two ways to run on Orin: Docker (recommended) or bare metal.

<details>
<summary><strong>Docker (Recommended)</strong></summary>

Build the Orin container from the repo root:

```bash
cd docker && bash build.sh --profile=orin && cd ..
```

Then follow the [Shared Docker Workflow](#shared-docker-workflow) (image `gr00t-orin`) to download the model and start the container. Inside the container, run the full TRT pipeline (export, build, verify, benchmark):

```bash
python scripts/deployment/build_trt_pipeline.py \
  --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10 \
  --dataset-path demo_data/libero_demo \
  --embodiment-tag LIBERO_PANDA \
  --flat-e2e
```
</details>

<details>
<summary><strong>Bare Metal</strong></summary>

```bash
# One-time install (validates JetPack 7.x/R39, installs FFmpeg, uv, CUDA 13.2
# dev packages when needed, Python deps, and a source-built flash-attn wheel)
bash scripts/deployment/orin/install_deps.sh

# In each new shell
source .venv/bin/activate
source scripts/activate_orin.sh
```

Then run the TRT pipeline or PyTorch inference as shown in the [TensorRT Acceleration](#tensorrt-acceleration) and [Quick Start](#quick-start-pytorch-inference) sections above.
The activation script exports the PyTorch and CUDA library/include paths that `torchcodec`
and `torch.compile` need on Orin.
If you later run `uv sync`, rerun the Orin installer to restore the locally built wheel.
</details>

> **Orin storage tip:** If your eMMC root is low on space, redirect the HuggingFace cache to an NVMe SSD with `export HF_HOME=/path/to/ssd/.cache/huggingface` before downloading models.

---

## Command-Line Arguments

### `build_trt_pipeline.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-path` | (required) | Path to model checkpoint |
| `--dataset-path` | `demo_data/libero_demo` | Path to dataset (LeRobot format) |
| `--synthetic-observation` | `false` | Build representative input from checkpoint metadata instead of loading a dataset |
| `--embodiment-tag` | Auto-detected | Embodiment tag (auto-detected from processor_config.json if single embodiment) |
| `--output-dir` | `./gr00t_trt_deployment` | Root output directory. ONNX → `<output-dir>/onnx/`, engines → `<output-dir>/engines/` |
| `--precision` | `bf16` | Precision for ONNX export and TRT engine build (`bf16` only) |
| `--batch-size` | `1` | Batch size baked into exported ONNX/TRT models (static — see note below) |
| `--export-mode` | `full_pipeline` | Export mode: `dit_only`, `action_head`, or `full_pipeline` |
| `--workspace` | `8192` | TRT builder workspace size in MB |
| `--num-iterations` | `20` | Number of benchmark iterations |
| `--flat-e2e` | `false` | Time synchronized complete policy calls, including preprocessing and action decoding; required for comparison with the table |
| `--observation-path` | None | Frozen raw observation NPZ to replay identical inputs across devices |
| `--warmup` | `5` | Number of warmup iterations |
| `--skip-compile` | `false` | Skip torch.compile benchmark |
| `--steps` | `all` | Steps to run: `all` or comma-separated subset of `export,build,verify,benchmark` |
| `--log-file` | `<output-dir>/pipeline.log` | Log file path |

### `standalone_inference_script.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-path` | (required) | Path to model checkpoint |
| `--dataset-path` | `demo_data/droid_sample` | Path to dataset (LeRobot format) |
| `--embodiment-tag` | `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` | Robot embodiment tag |
| `--traj-ids` | `[0]` | Episode indices to evaluate (space-separated) |
| `--steps` | `200` | Max steps per trajectory (capped by actual length) |
| `--execution-horizon` | `16` | Steps of each predicted chunk to execute per inference (old `--action-horizon` deprecated) |
| `--inference-mode` | `pytorch` | `pytorch`, `tensorrt` (DiT-only TRT), or `trt_full_pipeline` (all engines) |
| `--trt-engine-path` | `./gr00t_trt_deployment/engines` | Directory containing pre-built TRT engines (matches `build_trt_pipeline.py` output) |
| `--denoising-steps` | `4` | Diffusion denoising iterations |
| `--save-plot-path` | `None` | Save per-trajectory GT-vs-predicted comparison plots |
| `--skip-timing-steps` | `1` | Initial steps excluded from timing stats (warmup) |
| `--host` / `--port` | `127.0.0.1` / `5555` | Server address (when using client mode without `--model-path`) |
| `--seed` | `42` | Random seed for reproducibility |

## Files

TensorRT implementations live under `trt/`. Run these commands from the repository
root with `python -m scripts.deployment.trt.<module>`. The N1.7 exporter and runtime
include their optimized paths. Calibration and
shared precision/artifact configuration remain separate modules.

| File | Description |
|------|-------------|
| `trt/export_onnx_n1d7.py` | N1.7 component ONNX export, including optimized graph transformations |
| `trt/build_tensorrt_engine.py` | TensorRT engine construction |
| `trt/verify_n1d7_trt.py` | PyTorch/TensorRT action equivalence checks |
| `trt/_trt_contract.py` | Shared engine metadata and workload validation |
| `build_trt_pipeline.py` | Unified pipeline: export ONNX, build engines, verify, benchmark |
| `standalone_inference_script.py` | Main inference script (PyTorch + DiT-only or full-pipeline TensorRT) |
| `trt/trt_torch.py` | TRT Engine wrapper class (load, bind, execute) |
| `trt/trt_model_forward.py` | TRT forward functions and setup, including optimized action-head CUDA graphs |
| `trt/n1d7_optimization_config.py` | Shared precision recipes and optimized artifact contracts |
| `trt/n1d7_calibration.py` | FP8/NVFP4 calibration and recipe validation |

---

## Troubleshooting

### Engine Build Fails

- Ensure you have enough GPU memory (16GB+ recommended for full pipeline)
- Try reducing workspace size: `--workspace 4096`
- Ensure TensorRT version matches your CUDA version
- LLM engine requires `batch_size` dimension handling when using custom shape profiles

### ONNX Export Issues

- If export fails with COMPLEX128 error: ensure `_simple_causal_mask` is used (not HuggingFace's `create_causal_mask`)
- If `masked_scatter` size assertion fails: ensure `visual_pos_masks` has the correct number of True values matching deepstack tensor size
- Check that the dataset path is valid and contains at least one trajectory

### Accuracy Issues

- If cosine < 0.99: check that LLM export does NOT include the final RMSNorm (backbone returns pre-norm `hidden_states[-1]`)
- If output magnitude is ~12x too small: this is the norm bug — see above
- Run `build_trt_pipeline.py --steps verify --export-mode action_head` first to isolate backbone vs action head drift
