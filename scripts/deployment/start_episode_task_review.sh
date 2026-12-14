#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DATASET_PATH="${1:-$REPO_ROOT/outputs/t2_onboard_20261008_154458_train_final}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8790}"

if [[ ! -d "$DATASET_PATH/meta" ]]; then
  echo "数据集不存在或缺少 meta 目录: $DATASET_PATH" >&2
  exit 1
fi

cd "$REPO_ROOT"
exec env -u VIRTUAL_ENV uv run --no-sync python scripts/deployment/episode_task_review.py \
  --dataset-path "$DATASET_PATH" \
  --host "$HOST" \
  --port "$PORT"
