import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    REPO_ROOT / "examples/T2MotionCommand/t2_eqds_motion_token_hand_obs_current_state_config.py"
)
DEFAULTS_SCRIPT = REPO_ROOT / "examples/T2MotionCommand/training_defaults.sh"
TRAINING_ENV_KEYS = {
    "BASE_MODEL_PATH",
    "COLOR_JITTER_PARAMS",
    "CUDA_HOME",
    "CUDA_NVCC_DOWNLOAD_TIMEOUT",
    "CUDA_NVCC_URL",
    "CUDA_VISIBLE_DEVICES",
    "DATASET_PATH",
    "DEPLOY_CHECKPOINT_STEPS",
    "DRY_RUN",
    "DS_WEIGHTS_ALPHA",
    "EMBODIMENT_TAG",
    "FFMPEG_RUNTIME_ARCHIVE",
    "FFMPEG_RUNTIME_DIR",
    "EXPERIMENT_NAME",
    "GLOBAL_BATCH_SIZE",
    "GRADIENT_ACCUMULATION_STEPS",
    "MASTER_PORT",
    "MAX_STEPS",
    "MODALITY_CONFIG_PATH",
    "NUM_GPUS",
    "OUTPUT_DIR",
    "RTC_MASK_LOSS",
    "RTC_MAX_DELAY",
    "SAVE_STEPS",
    "STATE_DROPOUT_PROB",
    "TARGET",
    "T2_TARGET",
    "TASK_LOCAL_ROOT",
    "ENV_CACHE_ROOT",
    "TASK_CACHE_ROOT",
    "TRAINING_TIME_RTC",
    "ZSTD_BIN",
}


def _clean_environment():
    return {key: value for key, value in os.environ.items() if key not in TRAINING_ENV_KEYS}


def _option_value(arguments, option):
    normalized = [argument.replace("_", "-") for argument in arguments]
    return arguments[normalized.index(option) + 1]


@pytest.fixture
def launch_environment(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    dataset = tmp_path / "dataset"
    metadata = dataset / "meta"
    metadata.mkdir(parents=True)

    state_mapping = {
        "joint_pos": ("observation.state", 0, 31),
        "joint_vel": ("observation.state", 31, 62),
        "root_orientation_6d": ("observation.state", 62, 68),
        "base_ang_vel": ("observation.state", 68, 71),
    }
    action_mapping = {"motion_token": ("action.motion_token", 0, 64)}
    features = {
        "observation.state": {"shape": [71]},
        "action.motion_token": {"shape": [64]},
    }
    for side in ("left", "right"):
        action_feature = f"action.hand_{side}"
        action_mapping[f"hand_{side}"] = (action_feature, 0, 6)
        features[action_feature] = {"shape": [6], "names": list(range(6))}
        for field in ("position", "velocity", "effort"):
            feature = f"observation.hand_{side}.{field}"
            state_mapping[f"hand_{side}_{field}"] = (feature, 0, 6)
            features[feature] = {"shape": [6], "names": list(range(6))}

    video_mapping = {}
    for camera in ("ego_view", "wrist_left", "wrist_right"):
        feature = f"observation.images.{camera}"
        features[feature] = {"shape": [8, 8, 3]}
        video_mapping[camera] = {"original_key": feature}

    modality = {
        "video": video_mapping,
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    for group, mapping in (("state", state_mapping), ("action", action_mapping)):
        modality[group] = {
            key: {"original_key": feature, "start": start, "end": end}
            for key, (feature, start, end) in mapping.items()
        }
    info = {
        "codebase_version": "v2.1",
        "total_episodes": 1,
        "total_frames": 80,
        "features": features,
    }
    stats = {
        feature: {"mean": [0.0] * specification["shape"][0]}
        for feature, specification in features.items()
        if len(specification["shape"]) == 1
    }
    for name, contents in (("info", info), ("modality", modality), ("stats", stats)):
        (metadata / f"{name}.json").write_text(json.dumps(contents))

    capture = tmp_path / "command.json"
    executables = tmp_path / "bin"
    executables.mkdir()
    torchrun = executables / "torchrun"
    torchrun.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['COMMAND_CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    torchrun.chmod(0o755)
    ffmpeg_runtime = tmp_path / "ffmpeg-runtime"
    ffmpeg_bin = ffmpeg_runtime / "bin" / "ffmpeg"
    ffmpeg_bin.parent.mkdir(parents=True)
    ffmpeg_bin.write_text("#!/bin/sh\necho 'ffmpeg version 7.1.1 test-runtime'\n")
    ffmpeg_bin.chmod(0o755)
    environment = _clean_environment()
    environment.update(
        BASE_MODEL_PATH=str(checkpoint),
        DATASET_PATH=str(dataset),
        OUTPUT_DIR=str(tmp_path / "output"),
        VENV_PATH=str(tmp_path / "unused-venv"),
        PYTHON_BIN=sys.executable,
        CUDA_VISIBLE_DEVICES="",
        FFMPEG_RUNTIME_DIR=str(ffmpeg_runtime),
        PATH=f"{executables}:{os.environ['PATH']}",
        USE_WANDB="0",
        COMMAND_CAPTURE=str(capture),
    )
    return environment, capture


def _run_launcher(script, environment, *arguments):
    return subprocess.run(
        ["bash", str(REPO_ROOT / script), *arguments],
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize(
    "script,batch,steps,save,port",
    [
        ("scripts/train_t2.sh", "64", "40000", "20000", "50137"),
        ("scripts/train_t2_toys_training_time_rtc.sh", "64", "20000", "5000", "50138"),
        ("scripts/train_t2_mixed_training_time_rtc.sh", "256", "60000", "20000", "50139"),
    ],
)
def test_t2_launchers_share_baseline_and_preserve_presets(
    script, batch, steps, save, port, launch_environment
):
    environment, capture = launch_environment
    result = _run_launcher(script, environment)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Using FFmpeg runtime: ffmpeg version 7.1.1" in result.stderr
    arguments = json.loads(capture.read_text())
    assert _option_value(arguments, "--modality-config-path") == str(DEFAULT_CONFIG)
    assert _option_value(arguments, "--embodiment-tag") == "NEW_EMBODIMENT"
    assert _option_value(arguments, "--global-batch-size") == batch
    assert _option_value(arguments, "--max-steps") == steps
    assert _option_value(arguments, "--save-steps") == save
    assert _option_value(arguments, "--state-dropout-prob") == "0.2"
    assert _option_value(arguments, "--rtc-max-delay") == "8"
    assert _option_value(arguments, "--ds-weights-alpha") == "0.0"
    assert f"--master_port={port}" in arguments
    assert "--use-training-time-rtc" in arguments
    assert "--rtc-mask-loss" in arguments
    assert "--filter-invalid-action-anchors" in arguments
    assert "--motion-aux-loss-enabled" not in arguments


def test_t2_training_overrides_and_extra_arguments_are_forwarded(launch_environment):
    environment, capture = launch_environment
    environment.update(
        NUM_GPUS="2",
        GLOBAL_BATCH_SIZE="32",
        MAX_STEPS="1000",
        SAVE_STEPS="500",
        TRAINING_TIME_RTC="0",
        RTC_MAX_DELAY="3",
        RTC_MASK_LOSS="0",
        STATE_DROPOUT_PROB="0.0",
        DS_WEIGHTS_ALPHA="0.5",
        MODALITY_CONFIG_PATH=str(DEFAULT_CONFIG),
    )
    result = _run_launcher(
        "scripts/train_t2.sh",
        environment,
        "--save-only-model",
        "--exclude-failed-episodes",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    arguments = json.loads(capture.read_text())
    assert "--nproc_per_node=2" in arguments
    assert _option_value(arguments, "--global-batch-size") == "32"
    assert _option_value(arguments, "--rtc-max-delay") == "3"
    assert _option_value(arguments, "--state-dropout-prob") == "0.0"
    assert _option_value(arguments, "--ds-weights-alpha") == "0.5"
    assert "--no-use-training-time-rtc" in arguments
    assert "--use-training-time-rtc" not in arguments
    assert "--no-rtc-mask-loss" in arguments
    assert "--save-only-model" in arguments
    assert "--exclude-failed-episodes" in arguments


def test_t2_launcher_rejects_ffmpeg_8_before_launch(launch_environment):
    environment, capture = launch_environment
    ffmpeg_bin = Path(environment["FFMPEG_RUNTIME_DIR"]) / "bin/ffmpeg"
    ffmpeg_bin.write_text("#!/bin/sh\necho 'ffmpeg version 8.0 test-runtime'\n")

    result = _run_launcher("scripts/train_t2.sh", environment)

    assert result.returncode == 2
    assert "torchcodec 0.8.0 needs FFmpeg 4-7" in result.stderr
    assert not capture.exists()


def test_t2_launcher_enables_recap_without_filtering_failures(launch_environment):
    environment, capture = launch_environment
    result = _run_launcher("scripts/train_t2.sh", environment, "--recap")

    assert result.returncode == 0, result.stdout + result.stderr
    arguments = json.loads(capture.read_text())
    assert "--recap-enabled" in arguments
    assert "--exclude-failed-episodes" not in arguments


def test_t2_launcher_rejects_recap_with_failure_filter(launch_environment):
    environment, capture = launch_environment
    result = _run_launcher(
        "scripts/train_t2.sh", environment, "--recap", "--exclude-failed-episodes"
    )

    assert result.returncode != 0
    assert "--recap requires all outcome groups" in result.stderr
    assert not capture.exists()


def test_t2_single_and_mixed_dry_runs_do_not_launch_training(launch_environment):
    environment, capture = launch_environment
    environment["DRY_RUN"] = "1"
    for dataset_paths in (
        environment["DATASET_PATH"],
        f"{environment['DATASET_PATH']}:{environment['DATASET_PATH']}",
    ):
        result = _run_launcher(
            "scripts/train_t2.sh", {**environment, "DATASET_PATH": dataset_paths}
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "training was not launched" in result.stdout
        assert not capture.exists()
        assert not Path(environment["OUTPUT_DIR"]).exists()


@pytest.mark.parametrize("missing_field", ["action.motion_token", "observation.hand_left.effort"])
def test_t2_invalid_dataset_is_rejected_before_launch(launch_environment, missing_field):
    environment, capture = launch_environment
    info_path = Path(environment["DATASET_PATH"]) / "meta/info.json"
    info = json.loads(info_path.read_text())
    del info["features"][missing_field]
    info_path.write_text(json.dumps(info))
    result = _run_launcher("scripts/train_t2.sh", environment)

    assert result.returncode != 0
    assert missing_field in result.stderr
    assert not capture.exists()


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"TRAINING_TIME_RTC": "invalid"}, "TRAINING_TIME_RTC"),
        ({"RTC_MASK_LOSS": "invalid"}, "RTC_MASK_LOSS"),
        ({"RTC_MAX_DELAY": "-1"}, "RTC_MAX_DELAY"),
        ({"RTC_MAX_DELAY": "40"}, "RTC_MAX_DELAY"),
        ({"RTC_MAX_DELAY": "invalid"}, "RTC_MAX_DELAY"),
        ({"GLOBAL_BATCH_SIZE": "63"}, "divisible"),
        ({"DATASET_PATH": ":empty"}, "non-empty"),
        ({"DATASET_PATH": "empty:"}, "non-empty"),
    ],
)
def test_t2_invalid_options_are_rejected_before_launch(overrides, error, launch_environment):
    environment, capture = launch_environment
    result = _run_launcher("scripts/train_t2.sh", {**environment, **overrides})

    assert result.returncode != 0
    assert error in result.stderr
    assert not capture.exists()


@pytest.mark.parametrize("delay", ["0", "08", "39"])
def test_t2_rtc_delay_accepts_horizon_boundaries(delay):
    environment = {**_clean_environment(), "RTC_MAX_DELAY": delay}
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail; source "$1"; printf "%s\\n" "${TRAINING_TIME_RTC_ARGS[@]}"',
            "bash",
            str(DEFAULTS_SCRIPT),
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "--use-training-time-rtc",
        "--rtc-max-delay",
        delay,
        "--rtc-mask-loss",
    ]


@pytest.mark.parametrize("target", [None, "motion_command"])
def test_task_runner_defaults_to_baseline_but_keeps_explicit_legacy_target(
    target, launch_environment, tmp_path
):
    environment, capture = launch_environment
    environment["STORAGE_ROOT"] = str(tmp_path / "missing-storage")
    if target:
        environment["T2_TARGET"] = target
    result = _run_launcher("scripts/run_t2_finetune_task.sh", environment)

    assert result.returncode == 2
    assert "required directory is missing" in result.stderr
    assert f"target={target or 'motion_token'}" in result.stderr
    config_name = "t2_eqds_motion_command_config.py" if target else DEFAULT_CONFIG.name
    assert config_name in result.stderr
    assert "training_time_rtc=1 rtc_max_delay=8 rtc_mask_loss=1" in result.stderr
    assert not capture.exists()


def test_bones_seed_launcher_keeps_legacy_data_contract_with_t2_rtc_defaults(launch_environment):
    environment, capture = launch_environment
    result = _run_launcher("examples/T2MotionCommand/train_8gpu.sh", environment)

    assert result.returncode == 0, result.stdout + result.stderr
    arguments = json.loads(capture.read_text())
    assert _option_value(arguments, "--embodiment-tag") == "BOOSTER_T2_MOTION_COMMAND"
    assert "--modality-config-path" not in arguments
    assert "--motion-aux-loss-enabled" in arguments
    assert "--use-training-time-rtc" in arguments
    assert _option_value(arguments, "--rtc-max-delay") == "8"
