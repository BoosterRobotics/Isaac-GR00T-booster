#!/usr/bin/env bash

set -euo pipefail

# Poll two remote T2 experiments and download deployment-only checkpoints as
# soon as they are published. The actual transfer is delegated to the
# repository's existing sync_checkpoints.sh script.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SYNC_SCRIPT="$SCRIPT_DIR/sync_checkpoints.sh"

REMOTE_HOST="${REMOTE_HOST:-liuxinpeng@119.150.9.50}"
# This is the default used by sync_checkpoints.sh. Override when the remote
# Isaac-GR00T checkout is mounted elsewhere.
REMOTE_REPO_ROOT="${REMOTE_REPO_ROOT:-/Workspace/ns-liuxinpeng/projects/Isaac-GR00T}"
REMOTE_OUTPUTS_ROOT="$REMOTE_REPO_ROOT/outputs"
POLL_SECONDS="${POLL_SECONDS:-3600}"
LOG_PREFIX="${LOG_PREFIX:-[t2-deploy-watch]}"

EXPERIMENTS=(
    "t2_gr00t_train_20260828_motion_command_cups_finetune_from_gr00t_4x4090/t2_eqds_motion_command_from_gr00t_cups"
    "t2_gr00t_train_20260828_motion_command_cups_finetune_from_motion_300k_4x4090/t2_eqds_motion_command_from_motion_300k_cups"
)
STEPS=(20000 40000)

usage() {
    cat <<'EOF'
Poll remote T2 training outputs and sync deployment checkpoints.

Usage:
  scripts/watch_t2_deploy_checkpoints.sh [--once] [--start-now]

Default behavior waits until the next 23:00 local time, then checks once per
hour. --once performs one immediate check; --start-now begins the hourly loop
immediately. The transfer itself uses scripts/sync_checkpoints.sh.

Environment overrides:
  REMOTE_HOST         SSH target (default: liuxinpeng@119.150.9.50)
  REMOTE_REPO_ROOT    Remote Isaac-GR00T checkout
  POLL_SECONDS        Poll period (default: 3600)
EOF
}

once=false
start_now=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --once) once=true; shift ;;
        --start-now) start_now=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -x "$SYNC_SCRIPT" ]] || {
    echo "ERROR: sync script is not executable: $SYNC_SCRIPT" >&2
    exit 1
}
command -v ssh >/dev/null 2>&1 || { echo "ERROR: ssh is required" >&2; exit 1; }
command -v flock >/dev/null 2>&1 || { echo "ERROR: flock is required" >&2; exit 1; }

lock_path="${XDG_RUNTIME_DIR:-/tmp}/t2_deploy_checkpoint_watch.lock"
exec 9>"$lock_path"
if ! flock -n 9; then
    echo "$LOG_PREFIX another watcher is already running: $lock_path" >&2
    exit 1
fi

remote_checkpoint_ready() {
    local experiment="$1" step="$2"
    # DEPLOY_READY is written last by publish_deployment_checkpoint. Require
    # it when available; the fallback checks the deployment files so this also
    # works with older runs that predate the marker.
    ssh -o BatchMode=yes "$REMOTE_HOST" bash -s -- \
        "$REMOTE_OUTPUTS_ROOT/$experiment/checkpoint-$step" <<'REMOTE_CHECK'
set -euo pipefail
checkpoint_dir="$1"
if [[ -f "$checkpoint_dir/DEPLOY_READY" ]]; then
    exit 0
fi
[[ -f "$checkpoint_dir/config.json" ]] || exit 1
[[ -f "$checkpoint_dir/embodiment_id.json" ]] || exit 1
[[ -f "$checkpoint_dir/processor_config.json" ]] || exit 1
[[ -f "$checkpoint_dir/statistics.json" ]] || exit 1
if [[ -f "$checkpoint_dir/model.safetensors" || -f "$checkpoint_dir/model.safetensors.index.json" ]]; then
    exit 0
fi
exit 1
REMOTE_CHECK
}

local_checkpoint_ready() {
    local local_name="$1" step="$2"
    local checkpoint_dir="$SCRIPT_DIR/../checkpoints/$local_name/checkpoint-$step"
    [[ -f "$checkpoint_dir/DEPLOY_READY" ]] || {
        [[ -f "$checkpoint_dir/config.json" ]] || return 1
        [[ -f "$checkpoint_dir/embodiment_id.json" ]] || return 1
        [[ -f "$checkpoint_dir/processor_config.json" ]] || return 1
        [[ -f "$checkpoint_dir/statistics.json" ]] || return 1
        [[ -f "$checkpoint_dir/model.safetensors" || -f "$checkpoint_dir/model.safetensors.index.json" ]] || return 1
    }
    return 0
}

check_once() {
    local experiment local_name step
    for experiment in "${EXPERIMENTS[@]}"; do
        local_name="${experiment##*/}"
        for step in "${STEPS[@]}"; do
            if local_checkpoint_ready "$local_name" "$step"; then
                echo "$LOG_PREFIX already local: $local_name checkpoint-$step"
                continue
            fi
            if remote_checkpoint_ready "$experiment" "$step"; then
                echo "$LOG_PREFIX found remote: $experiment checkpoint-$step"
                REMOTE_REPO_ROOT="$REMOTE_REPO_ROOT" \
                    "$SYNC_SCRIPT" "$REMOTE_HOST" sync "$experiment" \
                    --name "$local_name" \
                    --deploy-checkpoint "$step" \
                    --skip-dependencies
            else
                echo "$LOG_PREFIX not ready: $experiment checkpoint-$step"
            fi
        done
    done
}

if [[ "$once" == true ]]; then
    check_once
    exit 0
fi

if [[ "$start_now" == false ]]; then
    now_epoch="$(date +%s)"
    today_2300="$(date -d 'today 23:00' +%s)"
    if (( now_epoch >= today_2300 )); then
        next_2300="$(date -d 'tomorrow 23:00' +%s)"
    else
        next_2300="$today_2300"
    fi
    wait_seconds=$((next_2300 - now_epoch))
    echo "$LOG_PREFIX waiting until $(date -d "@$next_2300" '+%F %T %Z')"
    sleep "$wait_seconds"
fi

while true; do
    echo "$LOG_PREFIX check started: $(date '+%F %T %Z')"
    check_once || echo "$LOG_PREFIX check failed; will retry next interval" >&2
    [[ "$POLL_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
        echo "ERROR: POLL_SECONDS must be a positive integer" >&2
        exit 2
    }
    sleep "$POLL_SECONDS"
done
