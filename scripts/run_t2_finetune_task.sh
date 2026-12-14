#!/usr/bin/env bash

# Container/host runner for the small, hand-editable T2 finetune task YAMLs.
# The YAML should only set experiment variables (target, dataset, checkpoint,
# output) and resource-specific overrides. Runtime/cache/bootstrap details stay
# here so that new experiments do not copy a 300-line shell program.

set -Eeuo pipefail
CURRENT_STAGE=bootstrap

on_error() {
    local rc=$?
    local line="$1"
    trap - ERR
    echo "[t2-finetune] failed during $CURRENT_STAGE at line $line (exit $rc)" >&2
    exit "$rc"
}

trap 'on_error "$LINENO"' ERR

log() {
    echo "[t2-finetune] $*" >&2
}

die() {
    log "$*"
    exit 2
}

require_file() {
    [[ -f "$1" ]] || die "required file is missing: $1"
}

require_dir() {
    [[ -d "$1" ]] || die "required directory is missing: $1"
}

require_readable() {
    [[ -r "$1" ]] || die "required path is not readable: $1"
}

require_executable() {
    [[ -x "$1" ]] || die "required executable is missing or not executable: $1"
}

resolve_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$REPO_ROOT" "$1" ;;
    esac
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$REPO_ROOT/examples/T2MotionCommand/training_defaults.sh"

if [[ -d /workspace/project/liuxinpeng ]]; then
    EXECUTION_MODE=task
    DEFAULT_STORAGE_ROOT=/workspace/project/liuxinpeng
else
    EXECUTION_MODE=host
    DEFAULT_STORAGE_ROOT=/Workspace2/liuxinpeng
fi

STORAGE_ROOT="${STORAGE_ROOT:-$DEFAULT_STORAGE_ROOT}"
TASK_LOCAL_ROOT="${TASK_LOCAL_ROOT:-/tmp/isaac-groot-t2-finetune-${BASHPID}}"
ENV_CACHE_ROOT="${ENV_CACHE_ROOT:-$TASK_LOCAL_ROOT/env}"
ENV_ROOT="${ENV_ROOT:-$ENV_CACHE_ROOT/isaac-groot-venv}"
PYTHON_ROOT="${PYTHON_ROOT:-$ENV_CACHE_ROOT/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu}"
ENV_READY_MARKER="$ENV_CACHE_ROOT/.migration-ready"
REUSE_EXISTING_ENV="${REUSE_EXISTING_ENV:-0}"
VENV_ARCHIVE="${VENV_ARCHIVE:-$STORAGE_ROOT/isaac-groot-venv-py312-cu128.tar.zst}"
PYTHON_ARCHIVE="${PYTHON_ARCHIVE:-$STORAGE_ROOT/isaac-groot-python-runtime-py312.tar.zst}"
TASK_CACHE_ROOT="${TASK_CACHE_ROOT:-$TASK_LOCAL_ROOT/cache}"
FFMPEG_RUNTIME_ARCHIVE="${FFMPEG_RUNTIME_ARCHIVE:-$STORAGE_ROOT/ffmpeg-runtime-x86_64.tar.zst}"
FFMPEG_RUNTIME_DIR="${FFMPEG_RUNTIME_DIR:-$TASK_LOCAL_ROOT/ffmpeg-runtime}"

for writable_path in "$TASK_LOCAL_ROOT" "$ENV_CACHE_ROOT" "$TASK_CACHE_ROOT"; do
    case "$writable_path" in
        /tmp/*) ;;
        *) die "task-local writable paths must be under /tmp: $writable_path" ;;
    esac
done

TARGET="${T2_TARGET:-${TARGET:-motion_token}}"
case "$TARGET" in
    motion_token|token)
        TARGET=motion_token
        EMBODIMENT_TAG="${EMBODIMENT_TAG:-NEW_EMBODIMENT}"
        MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-$T2_DEFAULT_MODALITY_CONFIG_PATH}"
        DEFAULT_DATASET_PATH="$REPO_ROOT/data/t2_toys"
        ACTION_DESCRIPTION="motion_token (64D) + hand_left/right (6D + 6D)"
        ;;
    motion_command|command)
        TARGET=motion_command
        EMBODIMENT_TAG="${EMBODIMENT_TAG:-NEW_EMBODIMENT}"
        MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-$REPO_ROOT/examples/T2MotionCommand/t2_eqds_motion_command_config.py}"
        DEFAULT_DATASET_PATH="$REPO_ROOT/outputs/t2_onboard_20260901_160021"
        ACTION_DESCRIPTION="motion_command (68D) + hand_left/right (6D + 6D)"
        ;;
    *)
        die "T2_TARGET must be motion_token or motion_command, got: $TARGET"
        ;;
esac

BASE_MODEL_PATH="$(resolve_path "${BASE_MODEL_PATH:-$REPO_ROOT/checkpoints/GR00T-N1.7-3B}")"
DATASET_PATH="$(resolve_path "${DATASET_PATH:-$DEFAULT_DATASET_PATH}")"
OUTPUT_DIR="$(resolve_path "${OUTPUT_DIR:-$REPO_ROOT/outputs/t2_finetune/$TARGET}")"
MODALITY_CONFIG_PATH="$(resolve_path "$MODALITY_CONFIG_PATH")"

NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-50137}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * 16))}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-40000}"
SAVE_STEPS="${SAVE_STEPS:-20000}"
DEPLOY_CHECKPOINT_STEPS="${DEPLOY_CHECKPOINT_STEPS:-0}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.1}"
SHARD_SIZE="${SHARD_SIZE:-1024}"
NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-$(basename "$OUTPUT_DIR")}"
WANDB_PROJECT="${WANDB_PROJECT:-gr00t-t2-eqds-$TARGET}"
USE_WANDB="${USE_WANDB:-1}"

[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || die "NUM_GPUS must be a positive integer, got: $NUM_GPUS"
[[ "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || die "GLOBAL_BATCH_SIZE must be a positive integer, got: $GLOBAL_BATCH_SIZE"
((GLOBAL_BATCH_SIZE % NUM_GPUS == 0)) || die "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS=$NUM_GPUS"

log "target=$TARGET ($ACTION_DESCRIPTION)"
log "execution_mode=$EXECUTION_MODE"
log "repo_root=$REPO_ROOT"
log "dataset_path=$DATASET_PATH"
log "base_model_path=$BASE_MODEL_PATH"
log "output_dir=$OUTPUT_DIR"
log "modality_config_path=$MODALITY_CONFIG_PATH"
log "training_time_rtc=$TRAINING_TIME_RTC rtc_max_delay=$RTC_MAX_DELAY rtc_mask_loss=$RTC_MASK_LOSS"
log "num_gpus=$NUM_GPUS global_batch_size=$GLOBAL_BATCH_SIZE grad_accum=$GRADIENT_ACCUMULATION_STEPS"

require_dir "$REPO_ROOT"
require_dir "$STORAGE_ROOT"
require_dir "$DATASET_PATH"
require_file "$MODALITY_CONFIG_PATH"
require_file "$BASE_MODEL_PATH/config.json"
require_file "$DATASET_PATH/meta/info.json"
require_file "$DATASET_PATH/meta/modality.json"

mkdir -p "$TASK_LOCAL_ROOT"
if [[ "$REUSE_EXISTING_ENV" != "1" && ! -f "$ENV_READY_MARKER" ]]; then
    require_readable "$VENV_ARCHIVE"
    require_readable "$PYTHON_ARCHIVE"
    ZSTD_BIN="${ZSTD_BIN:-$STORAGE_ROOT/.codex-tools/zstd}"
    if [[ ! -x "$ZSTD_BIN" ]]; then
        ZSTD_BIN="$(command -v zstd || command -v unzstd || true)"
    fi
    [[ -n "$ZSTD_BIN" ]] || die "zstd is missing; expected $STORAGE_ROOT/.codex-tools/zstd or zstd in PATH"
    require_executable "$ZSTD_BIN"
    log "expanding Python runtime and venv into $ENV_CACHE_ROOT"
    rm -rf "$TASK_LOCAL_ROOT"
    mkdir -p "$ENV_CACHE_ROOT"
    "$ZSTD_BIN" -dc "$PYTHON_ARCHIVE" | tar -xf - -C "$ENV_CACHE_ROOT"
    "$ZSTD_BIN" -dc "$VENV_ARCHIVE" | tar -xf - -C "$ENV_CACHE_ROOT"
    touch "$ENV_READY_MARKER"
fi

require_dir "$ENV_ROOT/bin"
require_readable "$ENV_ROOT/pyvenv.cfg"
require_readable "$ENV_ROOT/bin/activate"
require_executable "$PYTHON_ROOT/bin/python3.12"
if [[ "$REUSE_EXISTING_ENV" != "1" ]]; then
    ln -sfn "$PYTHON_ROOT/bin/python3.12" "$ENV_ROOT/bin/python"
    sed -i -E "s|^home = .*|home = $PYTHON_ROOT/bin|" "$ENV_ROOT/pyvenv.cfg"
    sed -i -E "s|^VIRTUAL_ENV=.*|VIRTUAL_ENV=\"$ENV_ROOT\"|" "$ENV_ROOT/bin/activate"
    find "$ENV_ROOT/bin" -maxdepth 1 -type f -exec sed -i "1{/^#!.*python/s|^#!.*|#!$ENV_ROOT/bin/python|}" {} +
fi
source "$ENV_ROOT/bin/activate"
cd "$REPO_ROOT"

if [[ -f "$BASE_MODEL_PATH/model.safetensors.index.json" ]]; then
    python - "$BASE_MODEL_PATH" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index.get("weight_map", {}).values()))
if not shards:
    raise ValueError(f"empty checkpoint index: {root / 'model.safetensors.index.json'}")
missing = [name for name in shards if not (root / name).is_file()]
if missing:
    raise FileNotFoundError(f"checkpoint shards are missing: {missing}")
PY
elif [[ -f "$BASE_MODEL_PATH/model.safetensors" ]]; then
    :
else
    die "checkpoint has no model.safetensors or model.safetensors.index.json: $BASE_MODEL_PATH"
fi

# The task image injects HF_HOME/HF_HUB_CACHE under /workspace/.caches, but
# that path is not mounted in these pods. Do not let those ambient defaults
# shadow the read-only cache mounted with STORAGE_ROOT. An intentional override
# must use the task-specific T2_HF_* variables.
AMBIENT_HF_HOME="${HF_HOME:-}"
AMBIENT_HF_HUB_CACHE="${HF_HUB_CACHE:-}"
HF_HOME="${T2_HF_HOME:-$STORAGE_ROOT/cache/huggingface}"
HF_HUB_CACHE="${T2_HF_HUB_CACHE:-$HF_HOME/hub}"
if [[ -n "$AMBIENT_HF_HOME" && "$AMBIENT_HF_HOME" != "$HF_HOME" ]]; then
    log "overriding ambient HF_HOME=$AMBIENT_HF_HOME with mounted cache $HF_HOME"
fi
if [[ -n "$AMBIENT_HF_HUB_CACHE" && "$AMBIENT_HF_HUB_CACHE" != "$HF_HUB_CACHE" ]]; then
    log "overriding ambient HF_HUB_CACHE=$AMBIENT_HF_HUB_CACHE with mounted cache $HF_HUB_CACHE"
fi
require_dir "$HF_HOME"
require_dir "$HF_HUB_CACHE"
mkdir -p "$TASK_CACHE_ROOT" "$TASK_CACHE_ROOT/torch" "$TASK_CACHE_ROOT/triton" \
    "$TASK_CACHE_ROOT/torchinductor" "$TASK_CACHE_ROOT/tmp"

export PATH="$ENV_ROOT/bin:$PYTHON_ROOT/bin:$PATH"
export VIRTUAL_ENV="$ENV_ROOT"
export HF_HOME HF_HUB_CACHE
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$TASK_CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$TASK_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$TASK_CACHE_ROOT/torchinductor"
export TMPDIR="$TASK_CACHE_ROOT/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export GROOT_PATCH_MISTRAL=1
export USE_WANDB
if [[ "$USE_WANDB" == "1" && -z "${WANDB_API_KEY:-}" ]]; then
    die "USE_WANDB=1 requires WANDB_API_KEY to be injected externally"
fi

# Resolve the VLM repo strictly from the mounted cache before doing any GPU or
# dataloader setup. Pass the resolved snapshot directory to both Transformers
# processor and model loading so neither path invokes Hub APIs in offline mode.
CURRENT_STAGE=offline-backbone-preflight
BACKBONE_SNAPSHOT_FILE="$TASK_LOCAL_ROOT/backbone_snapshot_path"
python - "$BASE_MODEL_PATH" "$BACKBONE_SNAPSHOT_FILE" <<'PY'
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import Qwen3VLProcessor

base_model = Path(sys.argv[1])
snapshot_file = Path(sys.argv[2])
model_name = json.loads((base_model / "config.json").read_text()).get("model_name")
if not model_name:
    raise ValueError(f"model_name is missing from {base_model / 'config.json'}")
snapshot = Path(
    snapshot_download(
        repo_id=model_name,
        cache_dir=os.environ["HF_HUB_CACHE"],
        local_files_only=True,
    )
)
required = ["config.json", "preprocessor_config.json", "tokenizer_config.json"]
missing = [name for name in required if not (snapshot / name).is_file()]
has_weights = (snapshot / "model.safetensors").is_file() or (
    snapshot / "model.safetensors.index.json"
).is_file()
if not has_weights:
    missing.append("model.safetensors or model.safetensors.index.json")
if missing:
    raise FileNotFoundError(f"incomplete offline backbone snapshot {snapshot}: missing {missing}")
Qwen3VLProcessor.from_pretrained(snapshot, local_files_only=True)
snapshot_file.write_text(str(snapshot.resolve()) + "\n")
print(f"validated offline backbone cache: {model_name} -> {snapshot}")
PY
IFS= read -r GROOT_BACKBONE_MODEL_PATH < "$BACKBONE_SNAPSHOT_FILE"
require_dir "$GROOT_BACKBONE_MODEL_PATH"
export GROOT_BACKBONE_MODEL_PATH

setup_ffmpeg_runtime() {
    local runtime_dir="$FFMPEG_RUNTIME_DIR"
    local archive="$FFMPEG_RUNTIME_ARCHIVE"
    local ffmpeg_bin=""
    local version_output=""
    local version_line=""
    local major=""
    local zstd_bin=""

    if [[ ! -x "$runtime_dir/bin/ffmpeg" && -e "$archive" ]]; then
        require_readable "$archive"
        rm -rf "$runtime_dir"
        mkdir -p "$runtime_dir"
        case "$archive" in
            *.tar.zst|*.tzst)
                zstd_bin="${ZSTD_BIN:-$STORAGE_ROOT/.codex-tools/zstd}"
                [[ -x "$zstd_bin" ]] || zstd_bin="$(command -v zstd || command -v unzstd || true)"
                [[ -n "$zstd_bin" && -x "$zstd_bin" ]] || die "zstd is missing; cannot extract FFmpeg runtime archive"
                "$zstd_bin" -dc "$archive" | tar -xf - -C "$runtime_dir"
                ;;
            *.tar.xz|*.txz) tar -xJf "$archive" -C "$runtime_dir" ;;
            *.tar.gz|*.tgz) tar -xzf "$archive" -C "$runtime_dir" ;;
            *.tar) tar -xf "$archive" -C "$runtime_dir" ;;
            *) die "unsupported FFmpeg runtime archive format: $archive" ;;
        esac
    fi

    if [[ -x "$runtime_dir/bin/ffmpeg" ]]; then
        ffmpeg_bin="$runtime_dir/bin/ffmpeg"
        export PATH="$runtime_dir/bin:$PATH"
        local lib_dirs
        lib_dirs="$(find "$runtime_dir" -type f -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -)"
        [[ -z "$lib_dirs" ]] || export LD_LIBRARY_PATH="$lib_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    else
        ffmpeg_bin="$(command -v ffmpeg || true)"
    fi
    [[ -n "$ffmpeg_bin" ]] || die "FFmpeg is missing; stage $archive or set FFMPEG_RUNTIME_DIR"
    version_output="$($ffmpeg_bin -version 2>&1)" || die "unable to run FFmpeg executable: $ffmpeg_bin"
    version_line="$(sed -n '1p' <<<"$version_output")"
    major="$(sed -nE 's/^ffmpeg version ([0-9]+).*/\1/p' <<<"$version_line")"
    [[ -n "$major" && "$major" -lt 8 ]] || die "incompatible FFmpeg runtime: $version_line (torchcodec 0.8.0 needs FFmpeg 4-7)"
    export FFMPEG_BINARY="$ffmpeg_bin"
    log "using FFmpeg runtime: $version_line"
}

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
            [[ "$nvcc_version" == *"release 12."* ]] || continue
            export CUDA_HOME="$candidate"
            export PATH="$CUDA_HOME/bin:$PATH"
            log "using existing CUDA compiler: $CUDA_HOME/bin/nvcc"
            return 0
        fi
    done

    local nvcc_archive="$TASK_LOCAL_ROOT/cuda_nvcc-linux-x86_64-12.8.93.tar.xz"
    local nvcc_download_root="$TASK_LOCAL_ROOT/cuda-nvcc-redist"
    local toolchain_root="$TASK_LOCAL_ROOT/cuda-12.8"
    local runtime_root
    local nvcc_root
    local nvcc_url="${CUDA_NVCC_URL:-https://developer.download.nvidia.cn/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz}"

    log "no existing nvcc found; downloading CUDA compiler redistributable"
    mkdir -p "$nvcc_download_root"
    curl -fL --retry 4 --retry-delay 2 --connect-timeout 10 \
        --max-time "${CUDA_NVCC_DOWNLOAD_TIMEOUT:-600}" -o "$nvcc_archive" "$nvcc_url" \
        || die "failed to download CUDA compiler redistributable; set CUDA_NVCC_URL"
    tar -xJf "$nvcc_archive" -C "$nvcc_download_root" || die "failed to extract $nvcc_archive"
    nvcc_path="$(find "$nvcc_download_root" -type f -path '*/bin/nvcc' -print -quit)"
    [[ -n "$nvcc_path" ]] || die "CUDA compiler redistributable did not contain bin/nvcc"
    nvcc_root="$(dirname "$(dirname "$nvcc_path")")"
    require_executable "$nvcc_path"
    mkdir -p "$toolchain_root"
    ln -sfn "$nvcc_root/bin" "$toolchain_root/bin"
    [[ -d "$nvcc_root/nvvm" ]] && ln -sfn "$nvcc_root/nvvm" "$toolchain_root/nvvm"
    [[ -d "$nvcc_root/include" ]] && ln -sfn "$nvcc_root/include" "$toolchain_root/include"
    runtime_root="$(python - <<'PY'
try:
    from pathlib import Path
    import nvidia.cuda_runtime as cuda_runtime
except Exception:
    print("")
else:
    print(Path(cuda_runtime.__file__).parent)
PY
)"
    if [[ -n "$runtime_root" && ! -e "$toolchain_root/include" && -d "$runtime_root/include" ]]; then
        ln -s "$runtime_root/include" "$toolchain_root/include"
    fi
    if [[ -n "$runtime_root" && -d "$runtime_root/lib" ]]; then
        ln -sfn "$runtime_root/lib" "$toolchain_root/lib64"
    fi
    export CUDA_HOME="$toolchain_root"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$CUDA_HOME/bin/nvcc" -V >/dev/null || die "redistributable nvcc failed to execute"
}

prepare_motion_command_view() {
    local source="$1"
    local view="$TASK_LOCAL_ROOT/t2_motion_command_view"
    require_file "$source/meta/info.json"
    require_file "$source/meta/modality.json"
    require_file "$source/meta/stats.json"
    rm -rf "$view"
    mkdir -p "$view/meta"
    cp -a "$source/meta/." "$view/meta/"
    for payload_dir in data videos masks; do
        [[ -e "$source/$payload_dir" ]] && ln -s "$source/$payload_dir" "$view/$payload_dir"
    done
    python - "$view/meta/modality.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
modality = json.loads(path.read_text())
modality["action"] = {
    "motion_joint_pos": {"start": 0, "end": 31, "original_key": "telemetry.policy_motion_cmd"},
    "motion_joint_vel": {"start": 31, "end": 62, "original_key": "telemetry.policy_motion_cmd"},
    "motion_root_orientation_6d": {"start": 620, "end": 626, "original_key": "telemetry.policy_motion_cmd"},
    "hand_left": {"start": 0, "end": 6, "original_key": "action.hand_left"},
    "hand_right": {"start": 0, "end": 6, "original_key": "action.hand_right"},
}
path.write_text(json.dumps(modality, indent=2) + "\n")
PY
    DATASET_PATH="$view"
    log "raw onboard command data detected; prepared task-local metadata view: $DATASET_PATH"
}

if [[ "$TARGET" == motion_command ]]; then
    if python - "$DATASET_PATH/meta/info.json" <<'PY'
import json
import sys

features = json.loads(open(sys.argv[1]).read()).get("features", {})
raise SystemExit(0 if features.get("telemetry.policy_motion_cmd", {}).get("shape") == [680] else 1)
PY
    then
        prepare_motion_command_view "$DATASET_PATH"
    fi
fi

export BASE_MODEL_PATH DATASET_PATH OUTPUT_DIR MODALITY_CONFIG_PATH EMBODIMENT_TAG
export T2_TARGET="$TARGET"
export NUM_GPUS MASTER_PORT GLOBAL_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS
export DATALOADER_NUM_WORKERS MAX_STEPS SAVE_STEPS DEPLOY_CHECKPOINT_STEPS
export LEARNING_RATE EPISODE_SAMPLING_RATE SHARD_SIZE NUM_SHARDS_PER_EPOCH
export EXPERIMENT_NAME WANDB_PROJECT STATE_DROPOUT_PROB

video_probe=""
# torchcodec 0.8.0 supports FFmpeg 4-7 only. Stage and verify the known
# compatible runtime before importing torchcodec or starting dataloader workers.
CURRENT_STAGE=ffmpeg-preflight
setup_ffmpeg_runtime

if [[ "${T2_DRY_RUN:-0}" != "1" ]]; then
    video_probe="$(find -L "$DATASET_PATH/videos" -type f -name '*.mp4' -print -quit 2>/dev/null || true)"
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
    log "no MP4 found under $DATASET_PATH/videos; skipping video decode probe"
fi

if [[ "${T2_DRY_RUN:-0}" != "1" ]]; then
    setup_cuda_compiler
fi
CURRENT_STAGE=runtime-and-dataset-preflight
python - <<'PY'
import json
import os
import sys
from pathlib import Path

import torch

import gr00t

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.startswith("2.9.0"), torch.__version__
assert torch.version.cuda and torch.version.cuda.startswith("12.8"), torch.version.cuda
assert torch.cuda.device_count() >= int(os.environ["NUM_GPUS"])
root = Path(os.environ["DATASET_PATH"])
info = json.loads((root / "meta/info.json").read_text())
features = info["features"]
state_shape = features["observation.state"]["shape"]
assert state_shape in ([71], [105]), f"unsupported T2 state shape: {state_shape}"
if os.environ["T2_TARGET"] == "motion_token":
    assert features["action.motion_token"]["shape"] == [64]
    assert features["action.hand_left"]["shape"] == [6]
    assert features["action.hand_right"]["shape"] == [6]
    expected = "motion_token"
else:
    if features.get("action", {}).get("shape") == [68]:
        expected = "action"
    else:
        assert features["telemetry.policy_motion_cmd"]["shape"] == [680]
        expected = "telemetry.policy_motion_cmd"
    if "action.hand_left" in features:
        assert features["action.hand_left"]["shape"] == [6]
        assert features["action.hand_right"]["shape"] == [6]
assert info["total_episodes"] > 0 and info["total_frames"] > 0
print(
    f"validated T2 dataset: episodes={info['total_episodes']} frames={info['total_frames']} "
    f"state={state_shape[0]} target={expected} gr00t={gr00t.__file__}"
)
PY

if [[ "${T2_DRY_RUN:-0}" == "1" ]]; then
    log "dry run: validation-only mode; not creating output or launching training"
    exit 0
fi
mkdir -p "$OUTPUT_DIR"

CURRENT_STAGE=training-launch
exec bash "$REPO_ROOT/examples/finetune.sh" \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --modality-config-path "$MODALITY_CONFIG_PATH" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --output-dir "$OUTPUT_DIR" \
    --experiment-name "$EXPERIMENT_NAME" \
    --wandb-project "$WANDB_PROJECT" \
    --state-dropout-prob "$STATE_DROPOUT_PROB" \
    --use-percentiles true \
    -- \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
    --no-tune-llm \
    --no-tune-visual \
    --tune-projector \
    --tune-diffusion-model \
    --filter-invalid-action-anchors \
    "${TRAINING_TIME_RTC_ARGS[@]}"
