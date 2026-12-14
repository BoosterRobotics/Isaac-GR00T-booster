import os
from pathlib import Path
import subprocess


def test_finetune_recap_launcher_forwards_conditions_and_rtc(tmp_path):
    executable = tmp_path / "python"
    executable.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    executable.chmod(0o755)
    environment = dict(
        os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", USE_WANDB="0", NUM_GPUS="1"
    )
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "bash",
            "examples/finetune.sh",
            "--base-model-path",
            "base",
            "--dataset-path",
            "dataset",
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--output-dir",
            str(tmp_path / "output"),
            "--recap",
            "--",
            "--use-training-time-rtc",
            "--rtc-max-delay",
            "8",
        ],
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=True,
    )
    arguments = result.stdout.splitlines()
    assert "--recap-enabled" in arguments
    assert arguments[arguments.index("--recap-advantage-dropout") + 1] == "0.3"
    assert arguments[arguments.index("--recap-value-loss-coef") + 1] == "0.5"
    assert "--use-training-time-rtc" in arguments
    assert arguments[arguments.index("--rtc-max-delay") + 1] == "8"
