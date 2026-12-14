#!/usr/bin/env bash

# Container-side entry point for the queued G1 Sonic positive-progress SFT jobs.
# The task YAMLs select `base` (experiment 1), `a` (experiment 3), or `awr`.

set -Eeuo pipefail
trap 'rc=$?; echo "[g1-progress-task] failed at line $LINENO: $BASH_COMMAND (exit $rc)" >&2' ERR

if [[ "$#" -ne 1 || ( "$1" != "base" && "$1" != "a" && "$1" != "awr" ) ]]; then
    echo "Usage: $0 base|a|awr" >&2
    exit 2
fi
MODE="$1"

log() {
    echo "[g1-progress-task] $*" >&2
}

require_file() {
    [[ -f "$1" ]] || { log "required file is missing: $1"; exit 2; }
}

require_dir() {
    [[ -d "$1" ]] || { log "required directory is missing: $1"; exit 2; }
}

require_readable() {
    [[ -r "$1" ]] || { log "required path is not readable: $1"; exit 2; }
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
if [[ -d /workspace/project/liuxinpeng ]]; then
    execution_mode="task"
    default_storage_root=/workspace/project/liuxinpeng
    default_dataset_path=/workspace/project/2026-08-07-progress-merged-v2
else
    execution_mode="host"
    default_storage_root=/Workspace2/liuxinpeng
    default_dataset_path=/Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2
fi
storage_root="${STORAGE_ROOT:-$default_storage_root}"
dataset_path="${DATASET_PATH:-$default_dataset_path}"

task_local_root="${TASK_LOCAL_ROOT:-/tmp/isaac-groot-g1-progress-${MODE}-${BASHPID}}"
env_cache_root="${ENV_CACHE_ROOT:-$task_local_root/env}"
env_root="${ENV_ROOT:-}"
python_root="${PYTHON_ROOT:-}"
reuse_existing_env=0
if [[ -z "$env_root" && "$execution_mode" == "host" ]]; then
    for candidate in /home/liuxinpeng/isaac-groot-venv /Workspace2/liuxinpeng/isaac-groot-venv; do
        if [[ -f "$candidate/pyvenv.cfg" && -x "$candidate/bin/python" ]]; then
            env_root="$candidate"
            reuse_existing_env=1
            break
        fi
    done
fi
if [[ -z "$env_root" ]]; then
    env_root="$env_cache_root/isaac-groot-venv"
fi
if [[ -z "$python_root" && "$reuse_existing_env" == "1" ]]; then
    for candidate in \
        /home/liuxinpeng/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu \
        /Workspace2/liuxinpeng/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu; do
        if [[ -x "$candidate/bin/python3.12" ]]; then
            python_root="$candidate"
            break
        fi
    done
fi
if [[ -z "$python_root" ]]; then
    python_root="$env_cache_root/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu"
fi
if [[ "$reuse_existing_env" == "1" ]]; then
    env_ready_marker="$env_root/pyvenv.cfg"
else
    env_ready_marker="$env_cache_root/.migration-ready"
fi
venv_archive="$storage_root/isaac-groot-venv-py312-cu128.tar.zst"
python_archive="$storage_root/isaac-groot-python-runtime-py312.tar.zst"
task_cache_root="${TASK_CACHE_ROOT:-$task_local_root/cache}"
hf_home="${HF_HOME:-$storage_root/cache/huggingface}"
if [[ "$execution_mode" == "task" && ! -d "$hf_home" && -d "$storage_root/cache/huggingface" ]]; then
    log "configured HF_HOME is unavailable; using the mounted cache: $storage_root/cache/huggingface"
    hf_home="$storage_root/cache/huggingface"
fi
hf_hub_cache="${HF_HUB_CACHE:-$hf_home/hub}"
if [[ "$execution_mode" == "task" && ! -d "$hf_hub_cache" && -d "$storage_root/cache/huggingface/hub" ]]; then
    log "configured HF_HUB_CACHE is unavailable; using the mounted hub cache: $storage_root/cache/huggingface/hub"
    hf_hub_cache="$storage_root/cache/huggingface/hub"
fi
progress_manifest="${PROGRESS_MANIFEST:-$task_local_root/g1_positive_progress_anchors.jsonl}"
offline_rl_manifest="${OFFLINE_RL_MANIFEST:-$task_local_root/g1_progress_awr_manifest.jsonl}"
awr_takeover_reward="${AWR_TAKEOVER_REWARD:--250}"
if [[ -n "${FFMPEG_RUNTIME_ARCHIVE:-}" ]]; then
    ffmpeg_runtime_archive="$FFMPEG_RUNTIME_ARCHIVE"
else
    ffmpeg_runtime_archive="$storage_root/ffmpeg-runtime-x86_64.tar.zst"
    if [[ ! -e "$ffmpeg_runtime_archive" && -e "$dataset_path/ffmpeg-runtime-x86_64.tar.zst" ]]; then
        ffmpeg_runtime_archive="$dataset_path/ffmpeg-runtime-x86_64.tar.zst"
    fi
fi
ffmpeg_runtime_dir="${FFMPEG_RUNTIME_DIR:-$task_local_root/ffmpeg-runtime}"
num_gpus="${NUM_GPUS:-4}"
global_batch_size="${GLOBAL_BATCH_SIZE:-64}"

if [[ ! "$num_gpus" =~ ^[1-9][0-9]*$ ]]; then
    log "NUM_GPUS must be a positive integer, got: $num_gpus"
    exit 2
fi
if [[ ! "$global_batch_size" =~ ^[1-9][0-9]*$ ]]; then
    log "GLOBAL_BATCH_SIZE must be a positive integer, got: $global_batch_size"
    exit 2
fi
if ((global_batch_size % num_gpus != 0)); then
    log "GLOBAL_BATCH_SIZE=$global_batch_size must be divisible by NUM_GPUS=$num_gpus"
    exit 2
fi
per_gpu_batch_size=$((global_batch_size / num_gpus))
export NUM_GPUS="$num_gpus"
export GLOBAL_BATCH_SIZE="$global_batch_size"

if [[ "$MODE" == "base" ]]; then
    base_model_path="${BASE_MODEL_PATH:-$repo_root/checkpoints/GR00T-N1.7-3B}"
    output_dir="${OUTPUT_DIR:-$repo_root/outputs/g1_sonic_positive_progress_exp1_4gpu_b16_20260810}"
    experiment_name="${EXPERIMENT_NAME:-}"
elif [[ "$MODE" == "a" ]]; then
    base_model_path="${A_CHECKPOINT:-$storage_root/projects/Isaac-GR00T/outputs/g1_sonic_0729_0730_expert_2gpu_b32_20260731/checkpoint-20000}"
    # The original exp3 directory may contain a failed launch. Use a new
    # default for r2; explicit OUTPUT_DIR remains available for deliberate
    # resume/overwrite decisions and is still protected below.
    output_dir="${OUTPUT_DIR:-$repo_root/outputs/g1_sonic_A_positive_progress_exp3_r2_4gpu_b16_20260810}"
    experiment_name="${EXPERIMENT_NAME:-}"
else
    base_model_path="${A_CHECKPOINT:-$storage_root/projects/Isaac-GR00T/outputs/g1_sonic_0729_0730_expert_2gpu_b32_20260731/checkpoint-20000}"
    output_dir="${OUTPUT_DIR:-$repo_root/outputs/g1_sonic_A_offline_awr_4gpu_b16_20260811}"
    experiment_name="${EXPERIMENT_NAME:-}"
fi

log "mode=$MODE"
log "execution_mode=$execution_mode"
log "repo_root=$repo_root"
log "dataset_path=$dataset_path"
log "base_model_path=$base_model_path"
log "output_dir=$output_dir"
log "num_gpus=$num_gpus global_batch_size=$global_batch_size per_gpu_batch_size=$per_gpu_batch_size"
log "task_local_root=$task_local_root"
log "env_root=$env_root"

require_dir "$repo_root"
require_dir "$dataset_path"
require_readable "$dataset_path/meta/info.json"
require_readable "$dataset_path/meta/modality.json"
require_readable "$dataset_path/meta/episode_progress.jsonl"
if [[ "$MODE" == "awr" ]]; then
    require_readable "$dataset_path/meta/episode_outcomes.jsonl"
fi
require_dir "$storage_root"

for writable_path in "$task_local_root" "$env_cache_root" "$task_cache_root"; do
    case "$writable_path" in
        /tmp/*) ;;
        *) log "task-local writable paths must be under /tmp: $writable_path"; exit 2 ;;
    esac
done

mkdir -p "$task_local_root"
if [[ ! -f "$env_ready_marker" ]]; then
    require_readable "$venv_archive"
    require_readable "$python_archive"
    zstd_bin="${ZSTD_BIN:-$storage_root/.codex-tools/zstd}"
    if [[ ! -x "$zstd_bin" ]]; then
        zstd_bin="$(command -v zstd || command -v unzstd || true)"
    fi
    [[ -n "$zstd_bin" && -x "$zstd_bin" ]] || {
        log "zstd is missing; expected $storage_root/.codex-tools/zstd or zstd in PATH"
        exit 2
    }
    log "expanding the archived Python runtime and Isaac-GR00T environment"
    rm -rf "$task_local_root"
    mkdir -p "$env_cache_root"
    "$zstd_bin" -dc "$python_archive" | tar -xf - -C "$env_cache_root"
    "$zstd_bin" -dc "$venv_archive" | tar -xf - -C "$env_cache_root"
    touch "$env_ready_marker"
fi

require_dir "$env_root/bin"
require_readable "$env_root/pyvenv.cfg"
require_readable "$env_root/bin/activate"
require_executable() {
    [[ -x "$1" ]] || { log "required executable is missing: $1"; exit 2; }
}
require_executable "$python_root/bin/python3.12"

export PATH="$env_root/bin:$python_root/bin:$PATH"
export VIRTUAL_ENV="$env_root"
export HF_HOME="$hf_home"
export HF_HUB_CACHE="$hf_hub_cache"
export HUGGINGFACE_HUB_CACHE="$hf_hub_cache"
export TRANSFORMERS_CACHE="$hf_hub_cache"
export TORCH_HOME="$task_cache_root/torch"
export TRITON_CACHE_DIR="$task_cache_root/triton"
export TMPDIR="$task_cache_root/tmp"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GROOT_PATCH_MISTRAL=1

if [[ "$reuse_existing_env" == "0" ]]; then
    ln -sfn "$python_root/bin/python3.12" "$env_root/bin/python"
    sed -i -E "s|^home = .*|home = $python_root/bin|" "$env_root/pyvenv.cfg"
    sed -i -E "s|^VIRTUAL_ENV=.*|VIRTUAL_ENV=\"$env_root\"|" "$env_root/bin/activate"
    find "$env_root/bin" -maxdepth 1 -type f -exec \
        sed -i "1{/^#!.*python/s|^#!.*|#!$env_root/bin/python|}" {} +
fi
source "$env_root/bin/activate"

require_dir "$hf_home"
require_dir "$hf_hub_cache"
mkdir -p "$task_cache_root" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TMPDIR"

# torchcodec 0.8.0 only supports FFmpeg 4-7.  Queued workers may provide
# FFmpeg 8, so prefer a portable runtime bundle staged on the mounted storage
# volume and fail before dataloader workers start if no compatible runtime is
# available.  This keeps the decoder implementation unchanged.
setup_ffmpeg_runtime() {
    local archive="$ffmpeg_runtime_archive"
    local runtime_dir="$ffmpeg_runtime_dir"
    local ffmpeg_bin=""
    local version_output=""
    local version_line=""
    local major=""
    local zstd_bin=""

    if [[ -n "${FFMPEG_RUNTIME_DIR:-}" ]]; then
        require_dir "$runtime_dir"
    elif [[ -e "$archive" ]]; then
        require_readable "$archive"
        if [[ ! -x "$runtime_dir/bin/ffmpeg" ]]; then
            rm -rf "$runtime_dir"
            mkdir -p "$runtime_dir"
            case "$archive" in
                *.tar.zst|*.tzst)
                    zstd_bin="${ZSTD_BIN:-$storage_root/.codex-tools/zstd}"
                    if [[ ! -x "$zstd_bin" ]]; then
                        zstd_bin="$(command -v zstd || command -v unzstd || true)"
                    fi
                    [[ -n "$zstd_bin" && -x "$zstd_bin" ]] || {
                        log "zstd is missing; cannot extract FFmpeg runtime archive: $archive"
                        exit 2
                    }
                    "$zstd_bin" -dc "$archive" | tar -xf - -C "$runtime_dir"
                    ;;
                *.tar.xz|*.txz)
                    tar -xJf "$archive" -C "$runtime_dir"
                    ;;
                *.tar.gz|*.tgz)
                    tar -xzf "$archive" -C "$runtime_dir"
                    ;;
                *.tar)
                    tar -xf "$archive" -C "$runtime_dir"
                    ;;
                *)
                    log "unsupported FFmpeg runtime archive format: $archive"
                    log "use a directory or .tar.zst/.tar.xz/.tar.gz/.tar archive"
                    exit 2
                    ;;
            esac
        fi
    fi

    if [[ -d "$runtime_dir" ]]; then
        ffmpeg_bin="$(find "$runtime_dir" -type f -path '*/bin/ffmpeg' -print -quit)"
        if [[ -z "$ffmpeg_bin" ]]; then
            log "FFmpeg runtime directory has no bin/ffmpeg: $runtime_dir"
            exit 2
        fi
    else
        ffmpeg_bin="$(command -v ffmpeg || true)"
        if [[ -z "$ffmpeg_bin" ]]; then
            log "FFmpeg is missing; stage $archive or set FFMPEG_RUNTIME_DIR"
            exit 2
        fi
    fi

    if [[ -d "$runtime_dir" ]]; then
        local lib_dirs=""
        lib_dirs="$(find "$runtime_dir" -type f \( -name 'libav*.so*' -o -name 'libsw*.so*' -o -name 'libpostproc*.so*' \) -printf '%h\n' | sort -u | paste -sd: -)"
        export PATH="$(dirname "$ffmpeg_bin"):$PATH"
        if [[ -n "$lib_dirs" ]]; then
            export LD_LIBRARY_PATH="$lib_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
    fi

    if ! version_output="$($ffmpeg_bin -version 2>&1)"; then
        log "unable to run FFmpeg executable: $ffmpeg_bin"
        printf '%s\n' "$version_output" >&2
        exit 2
    fi
    version_line="$(sed -n '1p' <<<"$version_output")"
    major="$(sed -nE 's/^ffmpeg version ([0-9]+).*/\1/p' <<<"$version_line")"
    if [[ -z "$major" || "$major" -ge 8 ]]; then
        log "incompatible FFmpeg runtime: $version_line"
        log "torchcodec==0.8.0 requires FFmpeg 4-7; stage $archive or set FFMPEG_RUNTIME_DIR"
        exit 2
    fi

    export FFMPEG_BINARY="$ffmpeg_bin"
    log "using FFmpeg runtime: $version_line (binary=$ffmpeg_bin)"
}

setup_ffmpeg_runtime

video_probe="${VIDEO_PROBE_PATH:-}"
if [[ -z "$video_probe" ]]; then
    video_probe="$(find "$dataset_path/videos" -type f -name '*.mp4' -print -quit 2>/dev/null || true)"
fi
if [[ -n "$video_probe" ]]; then
    log "probing torchcodec with one dataset frame: $video_probe"
    python - "$video_probe" <<'PY'
import sys

from gr00t.utils.video_utils import get_frames_by_indices

frames = get_frames_by_indices(sys.argv[1], [0])
if frames.ndim != 4 or frames.shape[0] != 1 or frames.shape[-1] != 3:
    raise RuntimeError(f"unexpected decoded frame shape: {frames.shape}")
print(f"validated torchcodec video decode: shape={frames.shape} dtype={frames.dtype}")
PY
else
    log "no MP4 found under $dataset_path/videos; skipping video decode probe"
fi

# Match the queued T2 task contract: prefer a CUDA 12.x toolkit supplied by
# the worker, otherwise install only the NVIDIA nvcc redistributable under the
# task-local /tmp tree. This keeps JIT/extension builds off the read-only mount.
setup_cuda_compiler() {
    local candidate
    local nvcc_version
    local nvcc_path
    local candidates=("${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-12.8 /usr/local/cuda-12.9)

    if nvcc_path=$(command -v nvcc 2>/dev/null); then
        candidates=("$(dirname "$(dirname "$nvcc_path")")" "${candidates[@]}")
    fi

    for candidate in "${candidates[@]}"; do
        [[ -n "$candidate" ]] || continue
        if [[ -x "$candidate/bin/nvcc" ]]; then
            nvcc_version=$("$candidate/bin/nvcc" -V 2>&1) || continue
            if [[ "$nvcc_version" != *"release 12."* ]]; then
                log "ignoring incompatible CUDA compiler at $candidate/bin/nvcc: $nvcc_version"
                continue
            fi
            CUDA_HOME="$candidate"
            export CUDA_HOME
            export PATH="$CUDA_HOME/bin:$PATH"
            log "using existing CUDA compiler: $CUDA_HOME/bin/nvcc"
            printf '%s\n' "$nvcc_version"
            return 0
        fi
    done

    local nvcc_archive="$task_local_root/cuda_nvcc-linux-x86_64-12.8.93.tar.xz"
    local nvcc_download_root="$task_local_root/cuda-nvcc-redist"
    local toolchain_root="$task_local_root/cuda-12.8"
    local runtime_root
    local nvcc_root
    local nvcc_url="${CUDA_NVCC_URL:-https://developer.download.nvidia.cn/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz}"

    log "no existing nvcc found; downloading CUDA compiler redistributable from $nvcc_url"
    mkdir -p "$nvcc_download_root"
    if ! curl -fL --retry 4 --retry-delay 2 --connect-timeout 10 \
        --max-time "${CUDA_NVCC_DOWNLOAD_TIMEOUT:-600}" \
        -o "$nvcc_archive" "$nvcc_url"; then
        log "failed to download CUDA compiler redistributable; set CUDA_NVCC_URL to a reachable mirror"
        exit 2
    fi

    if ! tar -xJf "$nvcc_archive" -C "$nvcc_download_root"; then
        log "failed to extract CUDA compiler redistributable: $nvcc_archive"
        exit 2
    fi
    nvcc_path=$(find "$nvcc_download_root" -type f -path '*/bin/nvcc' -print -quit)
    if [[ -z "$nvcc_path" ]]; then
        log "CUDA compiler redistributable did not contain bin/nvcc"
        exit 2
    fi
    nvcc_root=$(dirname "$(dirname "$nvcc_path")")
    require_executable "$nvcc_path"

    rm -rf "$toolchain_root"
    mkdir -p "$toolchain_root"
    ln -s "$nvcc_root/bin" "$toolchain_root/bin"
    if [[ -d "$nvcc_root/nvvm" ]]; then
        ln -s "$nvcc_root/nvvm" "$toolchain_root/nvvm"
    fi
    if [[ -d "$nvcc_root/include" ]]; then
        ln -s "$nvcc_root/include" "$toolchain_root/include"
    fi

    runtime_root=$(python - <<'PY'
try:
    from pathlib import Path
    import nvidia.cuda_runtime as cuda_runtime
except Exception:
    print("")
else:
    print(Path(cuda_runtime.__file__).parent)
PY
    )
    if [[ -n "$runtime_root" && ! -e "$toolchain_root/include" && -d "$runtime_root/include" ]]; then
        ln -s "$runtime_root/include" "$toolchain_root/include"
    fi
    if [[ -n "$runtime_root" && -d "$runtime_root/lib" ]]; then
        ln -s "$runtime_root/lib" "$toolchain_root/lib64"
    elif [[ ! -e "$toolchain_root/include" ]]; then
        log "CUDA runtime wheel headers/libs were not found; nvcc probing can continue, but CUDA JIT builds may fail"
    fi

    CUDA_HOME="$toolchain_root"
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    log "using redistributable CUDA compiler: $CUDA_HOME/bin/nvcc"
    nvcc_version=$("$CUDA_HOME/bin/nvcc" -V 2>&1) || {
        log "redistributable nvcc failed to execute"
        exit 2
    }
    if [[ "$nvcc_version" != *"release 12."* ]]; then
        log "redistributable nvcc is not CUDA 12: $nvcc_version"
        exit 2
    fi
    printf '%s\n' "$nvcc_version"
}

setup_cuda_compiler

cd "$repo_root"
torchrun --help >/dev/null
python - <<'PY'
import os
import sys

import torch
import gr00t

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.startswith("2.9.0"), torch.__version__
assert torch.version.cuda and torch.version.cuda.startswith("12.8"), torch.version.cuda
gpu_count = torch.cuda.device_count()
expected_gpus = int(os.environ["NUM_GPUS"])
assert gpu_count >= expected_gpus, f"expected at least {expected_gpus} CUDA devices, got {gpu_count}"
print(f"validated runtime: python={sys.executable} torch={torch.__version__} cuda={torch.version.cuda} gpus={gpu_count} gr00t={gr00t.__file__}")
PY

require_file "$base_model_path/config.json"
require_file "$base_model_path/model-00001-of-00002.safetensors"
require_file "$dataset_path/meta/info.json"

if [[ "$MODE" == "awr" && ! -f "$offline_rl_manifest" ]]; then
    log "building offline AWR manifest at $offline_rl_manifest (takeover_reward=$awr_takeover_reward)"
    python scripts/build_progress_awr_manifest.py \
        --dataset-path "$dataset_path" \
        --output-path "$offline_rl_manifest" \
        --takeover-reward "$awr_takeover_reward"
fi
if [[ "$MODE" != "awr" && ! -f "$progress_manifest" ]]; then
    log "building positive-progress anchor manifest at $progress_manifest"
    python scripts/build_progress_anchor_manifest.py \
        --dataset-path "$dataset_path" \
        --output-path "$progress_manifest"
fi
if [[ "$MODE" == "awr" ]]; then
    require_file "$offline_rl_manifest"
else
    require_file "$progress_manifest"
fi

if [[ -e "$output_dir" ]]; then
    log "output directory already exists; refusing to overwrite: $output_dir"
    exit 2
fi

if [[ "$MODE" == "base" ]]; then
    export MAX_STEPS="${MAX_STEPS:-20000}"
elif [[ "$MODE" == "awr" ]]; then
    export MAX_STEPS="${MAX_STEPS:-12000}"
else
    export MAX_STEPS="${MAX_STEPS:-10000}"
fi
export SAVE_STEPS="${SAVE_STEPS:-1000}"
if [[ "$MODE" == "awr" ]]; then
    export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
else
    export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
fi
export USE_WANDB="${USE_WANDB:-1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export DATASET_PATH="$dataset_path"
export PROGRESS_MANIFEST="$progress_manifest"
export OFFLINE_RL_MANIFEST="$offline_rl_manifest"
export BASE_MODEL_PATH="$base_model_path"
export OUTPUT_DIR="$output_dir"
export EXPERIMENT_NAME="$experiment_name"
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-g1-sonic-progress-sft}"

log "starting $MODE: NUM_GPUS=$NUM_GPUS GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE MAX_STEPS=$MAX_STEPS"
if [[ "$MODE" == "awr" ]]; then
    exec bash "$repo_root/examples/G1Sonic/finetune_progress_awr.sh"
fi
exec bash "$repo_root/examples/G1Sonic/finetune_progress_sft.sh" "$MODE"
