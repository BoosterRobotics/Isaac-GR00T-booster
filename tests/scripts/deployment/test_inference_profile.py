import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
JETSON_DIR = REPO_ROOT / "scripts/deployment/jetson"
INSTALLER = JETSON_DIR / "install_inference_deps.sh"
EXCLUDED_PACKAGES = {
    "datasets",
    "deepspeed",
    "flash-attn",
    "gymnasium",
    "ipython",
    "lmdb",
    "matplotlib",
    "nvidia-modelopt",
    "peft",
    "pre-commit",
    "pytest",
    "ruff",
    "torchcodec",
    "wandb",
}


def _dependencies(project_path: Path) -> dict[str, str]:
    project = tomllib.loads(project_path.read_text())
    return {
        re.split(r"[\[<>=!~ ]", requirement, maxsplit=1)[0]: requirement
        for requirement in project["project"]["dependencies"]
    }


def test_inference_profile_retains_full_jetson_trt_stack() -> None:
    minimal = _dependencies(JETSON_DIR / "inference/pyproject.toml")
    full = _dependencies(JETSON_DIR / "pyproject.toml")
    for package in ("torch", "torchvision", "tensorrt-cu13", "tensorrt-cu13-libs", "onnx"):
        assert minimal[package] == full[package]
    assert "onnxscript" in minimal
    assert not EXCLUDED_PACKAGES.intersection(minimal)


def test_inference_lock_excludes_optional_stacks() -> None:
    lock = tomllib.loads((JETSON_DIR / "inference/uv.lock").read_text())
    packages = {package["name"] for package in lock["package"]}
    assert {"torch", "torchvision", "tensorrt-cu13", "onnx", "onnxscript"} <= packages
    assert not EXCLUDED_PACKAGES.intersection(packages)


@pytest.mark.parametrize(
    "name", ["torch", "torchvision", "dm-tree", "tensorrt-cu13-bindings", "tensorrt-cu13-libs"]
)
def test_inference_lock_has_jetson_python312_wheels(name: str) -> None:
    lock = tomllib.loads((JETSON_DIR / "inference/uv.lock").read_text())
    package = next(package for package in lock["package"] if package["name"] == name)
    assert any(
        "aarch64" in wheel["url"] and ("cp312" in wheel["url"] or "py3-" in wheel["url"])
        for wheel in package["wheels"]
    )


def test_installer_help_does_not_install() -> None:
    result = subprocess.run(
        ["bash", str(INSTALLER), "--help"], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0
    assert "TensorRT" in result.stdout
    assert ".venv-inference" in result.stdout


@pytest.fixture
def installer_harness(tmp_path: Path) -> tuple[Path, dict[str, str], Path]:
    root = tmp_path / "repo with spaces"
    installer = root / "scripts/deployment/jetson/install_inference_deps.sh"
    installer.parent.mkdir(parents=True)
    shutil.copyfile(INSTALLER, installer)
    shutil.copyfile(
        JETSON_DIR.parent / "pypi_mirror.py", installer.parent.parent / "pypi_mirror.py"
    )
    shutil.copytree(JETSON_DIR / "inference", installer.parent / "inference")
    (root / "scripts/activate_thor.sh").write_text("true\n")
    (root / ".venv").mkdir()
    (root / ".venv/preserve").write_text("existing environment")
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    call_log = tmp_path / "calls"
    commands = {
        "uname": '#!/bin/bash\nprintf "%s\\n" "${MOCK_ARCH:-aarch64}"\n',
        "python3": f"""#!/bin/bash
if [[ "${{1:-}}" == -c ]]; then
    printf '%s\\n' "${{MOCK_PYTHON:-3.12}}"
else
    exec {sys.executable!r} "$@"
fi
""",
        "uv": """#!/bin/bash
set -eu
printf 'uv %s\\n' "$*" >> "$CALL_LOG"
if [[ "$1" == sync ]]; then
    [[ "${FAIL_SYNC:-0}" != 1 ]] || exit 1
    mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
    cp "$MOCK_PYTHON_SCRIPT" "$UV_PROJECT_ENVIRONMENT/bin/python"
    printf 'export PATH="%s/bin:$PATH"\\n' "$UV_PROJECT_ENVIRONMENT" > "$UV_PROJECT_ENVIRONMENT/bin/activate"
fi
""",
    }
    for name, content in commands.items():
        command = mock_bin / name
        command.write_text(content)
        command.chmod(0o755)
    mock_python = tmp_path / "mock-python"
    mock_python.write_text("""#!/bin/bash
printf 'python %s\\n' "$*" >> "$CALL_LOG"
if [[ "${1:-}" == - ]]; then
    cat >/dev/null
fi
""")
    mock_python.chmod(0o755)
    environment = dict(os.environ)
    environment.update(
        PATH=f"{mock_bin}:{os.environ['PATH']}",
        DOCKER_CONTAINER="1",
        CALL_LOG=str(call_log),
        MOCK_PYTHON_SCRIPT=str(mock_python),
        UV_PROJECT_ENVIRONMENT=str(root / ".venv"),
        GR00T_PYPI_INDEX="pypi",
        GR00T_GPU_WHEEL_SOURCE="official",
    )
    return installer, environment, call_log


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"MOCK_ARCH": "x86_64"}, "aarch64"), ({"MOCK_PYTHON": "3.11"}, "Python 3.12")],
)
def test_installer_checks_platform_before_installing(installer_harness, overrides, message) -> None:
    installer, environment, call_log = installer_harness
    environment.update(overrides)
    result = subprocess.run(
        ["bash", str(installer)], env=environment, capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    assert message in result.stderr
    assert not call_log.exists()


@pytest.mark.parametrize(
    ("name", "url"),
    [
        ("pypi", "https://pypi.org/simple"),
        ("aliyun", "https://mirrors.aliyun.com/pypi/simple"),
        ("tsinghua", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ],
)
def test_installer_isolates_environment_and_checks_trt_entry_points(
    installer_harness, name, url
) -> None:
    installer, environment, call_log = installer_harness
    environment["GR00T_PYPI_INDEX"] = name
    result = subprocess.run(
        ["bash", str(installer)], env=environment, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    calls = call_log.read_text()
    assert "--locked --no-dev" in calls
    assert f"--default-index {url}" in calls
    assert "--no-deps -e" in calls
    assert "--extra" not in calls
    for module in (
        "build_trt_pipeline",
        "export_onnx_n1d7",
        "build_tensorrt_engine",
        "verify_n1d7_trt",
    ):
        assert f"{module} --help" in calls
    assert "T2_GR00T_INFERENCE_MODE=tensorrt" in result.stdout
    root = installer.parents[3]
    assert (root / ".venv/preserve").read_text() == "existing environment"
    assert (root / ".venv-inference/bin/python").is_file()


def test_installer_stops_on_invalid_index_before_installing(installer_harness) -> None:
    installer, environment, call_log = installer_harness
    environment["GR00T_PYPI_INDEX"] = "typo"
    result = subprocess.run(
        ["bash", str(installer)], env=environment, capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    assert "GR00T_PYPI_INDEX" in result.stderr
    assert not call_log.exists()


def test_installer_stops_after_dependency_failure(installer_harness) -> None:
    installer, environment, call_log = installer_harness
    environment["FAIL_SYNC"] = "1"
    result = subprocess.run(
        ["bash", str(installer)], env=environment, capture_output=True, text=True, timeout=10
    )
    assert result.returncode != 0
    calls = call_log.read_text()
    assert "uv sync" in calls
    assert "uv pip" not in calls
    assert not any(line.startswith("python ") for line in calls.splitlines())
