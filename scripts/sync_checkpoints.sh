#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
List and sync training results from another Isaac-GR00T checkout.

Usage:
  scripts/sync_checkpoints.sh <ssh-host> list
  scripts/sync_checkpoints.sh <ssh-host> sync <experiment> [options]

Sync options:
  --name <local-name>       Destination name under checkpoints/.
                            Defaults to the last component of <experiment>.
  --checkpoint <step>       Also copy one resume checkpoint, for example 20000.
  --deploy-checkpoint <step>
                            Copy only deployment files from one checkpoint.
                            Skips the final model and all training state.
  --all-checkpoints         Copy every checkpoint, including optimizer state.
  --skip-dependencies       Do not sync the base GR00T and Cosmos models.
  --dry-run                 Show what rsync would transfer without copying it.

The experiment is a path relative to the remote outputs/ directory. Use the
list command to discover valid paths.

Optional environment overrides:
  REMOTE_REPO_ROOT  Remote Isaac-GR00T repository path.
  REMOTE_HF_HUB     Remote Hugging Face hub cache path.
  LOCAL_HF_HUB      Local Hugging Face hub cache path.
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
fi

[[ $# -ge 2 ]] || die "Expected <ssh-host> and a list or sync command."

remote_host="$1"
command_name="$2"
shift 2

[[ "$remote_host" != -* ]] || die "SSH host cannot start with '-': $remote_host"

remote_repo="${REMOTE_REPO_ROOT:-/Workspace/ns-liuxinpeng/projects/Isaac-GR00T}"
remote_outputs="$remote_repo/outputs"
remote_hf_hub="${REMOTE_HF_HUB:-/Workspace2/liuxinpeng/cache/huggingface/hub}"

list_experiments() {
    command -v ssh >/dev/null 2>&1 || die "ssh is not installed on this machine."

    ssh "$remote_host" bash -s -- "$remote_outputs" <<'REMOTE_SCRIPT'
set -euo pipefail

outputs_dir="$1"
if [[ ! -d "$outputs_dir" ]]; then
    echo "ERROR: Remote outputs directory does not exist: $outputs_dir" >&2
    exit 1
fi

is_result_dir() {
    local directory="$1"
    local candidate

    # Recursive discovery also visits checkpoint and deployment directories;
    # neither is an experiment root that should be offered to `sync`.
    case "$(basename "$directory")" in
        checkpoint-*|deploy)
            return 1
            ;;
    esac

    [[ -f "$directory/config.json" || -d "$directory/experiment_cfg" ]] && return 0
    for candidate in "$directory"/checkpoint-*; do
        [[ -d "$candidate" ]] && return 0
    done
    return 1
}

print_result() {
    local result_dir="$1"
    local relative_path has_final checkpoint_steps checkpoint_dir modified

    relative_path="${result_dir#"$outputs_dir"/}"
    if [[ -f "$result_dir/model.safetensors.index.json" || -f "$result_dir/model.safetensors" ]]; then
        has_final="yes"
    else
        has_final="no"
    fi

    checkpoint_steps="$({
        for checkpoint_dir in "$result_dir"/checkpoint-*; do
            [[ -d "$checkpoint_dir" ]] || continue
            basename "$checkpoint_dir"
        done
    } | sort -V | sed 's/^checkpoint-//' | paste -sd, -)"
    checkpoint_steps="${checkpoint_steps:--}"

    modified="$(stat -c '%y' "$result_dir")"
    modified="${modified%%.*}"
    printf '%-72s %-7s %-36s %s\n' \
        "$relative_path" "$has_final" "$checkpoint_steps" "$modified"
}

printf '%-72s %-7s %-36s %s\n' "EXPERIMENT" "FINAL" "CHECKPOINT_STEPS" "MODIFIED"
found=false

while IFS= read -r -d '' result_dir; do
    if is_result_dir "$result_dir"; then
        print_result "$result_dir"
        found=true
    fi
done < <(
    find "$outputs_dir" -mindepth 1 -type d \
        ! -name 'checkpoint-*' ! -name 'deploy' -print0 | sort -z
)

if [[ "$found" == false ]]; then
    echo "No experiments found under $outputs_dir"
fi
REMOTE_SCRIPT
}

validate_experiment() {
    local value="$1"

    [[ -n "$value" ]] || die "Experiment cannot be empty."
    [[ "$value" != /* ]] || die "Experiment must be relative to outputs/: $value"
    [[ "$value" != *$'\n'* && "$value" != *$'\r'* ]] || die "Experiment contains a newline."
    case "/$value/" in
        *"//"*|*"/./"*|*"/../"*) die "Invalid experiment path: $value" ;;
    esac
}

validate_local_name() {
    local value="$1"

    [[ -n "$value" && "$value" != "." && "$value" != ".." ]] || \
        die "Invalid local name: $value"
    [[ "$value" != */* && "$value" != *$'\n'* && "$value" != *$'\r'* ]] || \
        die "Local name must be one directory name: $value"
}

resolve_local_hf_hub() {
    if [[ -n "${LOCAL_HF_HUB:-}" ]]; then
        printf '%s\n' "$LOCAL_HF_HUB"
    elif [[ -n "${HF_HUB_CACHE:-}" ]]; then
        printf '%s\n' "$HF_HUB_CACHE"
    elif [[ -n "${HF_HOME:-}" ]]; then
        printf '%s/hub\n' "$HF_HOME"
    elif [[ -n "${XDG_CACHE_HOME:-}" ]]; then
        printf '%s/huggingface/hub\n' "$XDG_CACHE_HOME"
    else
        printf '%s/.cache/huggingface/hub\n' "$HOME"
    fi
}

sync_experiment() {
    [[ $# -ge 1 ]] || die "The sync command requires an experiment path."

    experiment="$1"
    shift
    validate_experiment "$experiment"

    local_name="${experiment##*/}"
    checkpoint=""
    deploy_checkpoint=""
    all_checkpoints=false
    sync_dependencies=true
    dry_run=false

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --name)
                [[ $# -ge 2 ]] || die "--name requires a value."
                local_name="$2"
                shift 2
                ;;
            --checkpoint)
                [[ $# -ge 2 ]] || die "--checkpoint requires a step."
                checkpoint="$2"
                shift 2
                ;;
            --deploy-checkpoint)
                [[ $# -ge 2 ]] || die "--deploy-checkpoint requires a value."
                deploy_checkpoint="$2"
                shift 2
                ;;
            --all-checkpoints)
                all_checkpoints=true
                shift
                ;;
            --skip-dependencies)
                sync_dependencies=false
                shift
                ;;
            --dry-run)
                dry_run=true
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown sync option: $1"
                ;;
        esac
    done

    validate_local_name "$local_name"
    selected_checkpoint="$checkpoint"
    if [[ -n "$deploy_checkpoint" ]]; then
        [[ -z "$checkpoint" ]] || \
            die "--checkpoint and --deploy-checkpoint cannot be used together."
        selected_checkpoint="$deploy_checkpoint"
    fi
    if [[ -n "$selected_checkpoint" ]]; then
        [[ "$all_checkpoints" == false ]] || \
            die "Checkpoint selection and --all-checkpoints cannot be used together."
        if [[ "$selected_checkpoint" =~ ^[0-9]+$ ]]; then
            selected_checkpoint="checkpoint-$selected_checkpoint"
        elif [[ ! "$selected_checkpoint" =~ ^checkpoint-[0-9]+$ ]]; then
            die "Checkpoint must be a step number or checkpoint-<step>: $selected_checkpoint"
        fi
    fi
    if [[ -n "$checkpoint" ]]; then
        checkpoint="$selected_checkpoint"
    elif [[ -n "$deploy_checkpoint" ]]; then
        deploy_checkpoint="$selected_checkpoint"
    fi

    command -v rsync >/dev/null 2>&1 || die "rsync is not installed on this machine."

    script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
    local_repo="$(cd -- "$script_dir/.." && pwd -P)"
    local_hf_hub="$(resolve_local_hf_hub)"

    remote_experiment="$remote_outputs/$experiment"
    local_experiment="$local_repo/checkpoints/$local_name"
    base_model_dir="$local_repo/checkpoints/GR00T-N1.7-3B"
    cosmos_cache_dir="$local_hf_hub/models--nvidia--Cosmos-Reason2-2B"

    rsync_args=(-aHhs --partial --append-verify --info=progress2)
    if [[ "$dry_run" == true ]]; then
        rsync_args+=(--dry-run)
    fi

    sync_dir() {
        local label="$1"
        local remote_dir="$2"
        local local_dir="$3"
        shift 3

        mkdir -p "$local_dir"
        echo
        echo "==> $label"
        echo "    $remote_host:$remote_dir"
        echo " -> $local_dir"
        rsync "${rsync_args[@]}" "$@" "$remote_host:$remote_dir/" "$local_dir/"
    }

    if [[ "$sync_dependencies" == true ]]; then
        sync_dir \
            "GR00T base model" \
            "$remote_repo/checkpoints/GR00T-N1.7-3B" \
            "$base_model_dir"
        sync_dir \
            "Cosmos model cache" \
            "$remote_hf_hub/models--nvidia--Cosmos-Reason2-2B" \
            "$cosmos_cache_dir"
    fi

    if [[ -n "$deploy_checkpoint" ]]; then
        sync_dir \
            "Deploy checkpoint ${deploy_checkpoint#checkpoint-}" \
            "$remote_experiment/$deploy_checkpoint" \
            "$local_experiment/$deploy_checkpoint" \
            --include='/config.json' \
            --include='/embodiment_id.json' \
            --include='/model.safetensors' \
            --include='/model-*.safetensors' \
            --include='/model.safetensors.index.json' \
            --include='/processor_config.json' \
            --include='/statistics.json' \
            --exclude='*'
    elif [[ "$all_checkpoints" == true ]]; then
        sync_dir "Experiment" "$remote_experiment" "$local_experiment"
    else
        sync_dir \
            "Final model and experiment config" \
            "$remote_experiment" \
            "$local_experiment" \
            --exclude='/checkpoint-*/'
    fi

    if [[ -n "$checkpoint" ]]; then
        sync_dir \
            "Resume checkpoint ${checkpoint#checkpoint-}" \
            "$remote_experiment/$checkpoint" \
            "$local_experiment/$checkpoint"
    fi

    echo
    if [[ "$dry_run" == true ]]; then
        echo "Dry run complete; no model files were copied."
    else
        echo "Checkpoint sync complete."
    fi
    echo "Experiment: $local_experiment"
}

case "$command_name" in
    list)
        [[ $# -eq 0 ]] || die "The list command does not accept additional arguments."
        list_experiments
        ;;
    sync)
        sync_experiment "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        die "Unknown command: $command_name"
        ;;
esac
