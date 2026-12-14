#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

if [[ "${1:-}" == --help ]]; then
    echo "Usage: bash scripts/deployment/thor/install_inference_deps.sh"
    echo "Install TensorRT online inference in .venv-inference (JetPack 7.2 / Python 3.12)."
    echo "Includes PyTorch, ONNX export, TensorRT engine building, and verification."
    echo "No ModelOpt, flash-attn build, FFmpeg, CUDA toolkit installation, or dev extras."
    echo "Automatically probes PyPI, Aliyun, and Tsinghua; GR00T_PYPI_INDEX selects one explicitly."
    echo "Also probes exact GPU wheels; GR00T_GPU_WHEEL_SOURCE=official keeps locked GPU URLs."
    exit 0
fi
if (( $# != 0 )); then
    echo "Unexpected arguments. Run with --help for usage." >&2
    exit 2
fi

if [[ "$(uname -m)" != aarch64 ]]; then
    echo "ERROR: This installer requires aarch64 Jetson hardware." >&2
    exit 1
fi
if [[ "${DOCKER_CONTAINER:-0}" != 1 ]]; then
    if [[ ! -r /etc/nv_tegra_release ]]; then
        echo "ERROR: JetPack 7.2 / Jetson Linux 39.2 is required." >&2
        exit 1
    fi
    L4T_RELEASE="$(sed -n 's/^# R\([0-9]\+\).*/\1/p' /etc/nv_tegra_release | head -n1)"
    L4T_REVISION="$(sed -n 's/.*REVISION: \([0-9.]\+\).*/\1/p' /etc/nv_tegra_release | head -n1)"
    if [[ "$L4T_RELEASE" != 39 || "${L4T_REVISION%%.*}" != 2 ]]; then
        echo "ERROR: Tested target is Jetson Linux 39.2; detected R${L4T_RELEASE}.${L4T_REVISION}." >&2
        exit 1
    fi
fi
if ! command -v python3 >/dev/null 2>&1 || \
    [[ "$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != 3.12 ]]; then
    echo "ERROR: Python 3.12 is required. No system Python packages will be changed." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required. Install it, then rerun this script:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    echo '  export PATH="$HOME/.local/bin:$PATH"' >&2
    exit 1
fi

export UV_PROJECT_ENVIRONMENT="$REPO_ROOT/.venv-inference"
VENV_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
UV_DEFAULT_INDEX="$(python3 "$SCRIPT_DIR/../pypi_mirror.py" select)"
export UV_DEFAULT_INDEX
export PIP_INDEX_URL="$UV_DEFAULT_INDEX"
python3 "$SCRIPT_DIR/../pypi_mirror.py" sync --project "$SCRIPT_DIR/inference" \
    --index "$UV_DEFAULT_INDEX" -- --python "$(command -v python3)" --locked --no-dev
uv pip install --python "$VENV_PYTHON" --no-deps -e "$REPO_ROOT"

cd "$REPO_ROOT"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
source "$REPO_ROOT/scripts/activate_thor.sh"
export NO_ALBUMENTATIONS_UPDATE=1
"$VENV_PYTHON" - <<'PY'
import onnx
import onnxscript
import tensorrt
import torch
import gr00t.model
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyClient, PolicyServer

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch cannot access the GPU. Check the Jetson CUDA runtime.")
print("GPU:", torch.cuda.get_device_name(0))
print("TensorRT:", tensorrt.__version__)
print("ONNX:", onnx.__version__)
print("ONNXScript:", onnxscript.__version__)
logger = tensorrt.Logger(tensorrt.Logger.ERROR)
if not tensorrt.init_libnvinfer_plugins(logger, ""):
    raise SystemExit("ERROR: TensorRT plugins could not be initialized.")
builder = tensorrt.Builder(logger)
if builder is None:
    raise SystemExit("ERROR: TensorRT builder could not be initialized.")
print("Model registration and policy imports: OK")
PY
"$VENV_PYTHON" gr00t/eval/run_gr00t_server.py --help >/dev/null
"$VENV_PYTHON" scripts/deployment/t2_gr00t_token_adapter.py --help >/dev/null
"$VENV_PYTHON" -m scripts.deployment.build_trt_pipeline --help >/dev/null
"$VENV_PYTHON" -m scripts.deployment.trt.export_onnx_n1d7 --help >/dev/null
"$VENV_PYTHON" -m scripts.deployment.trt.build_tensorrt_engine --help >/dev/null
"$VENV_PYTHON" -m scripts.deployment.trt.verify_n1d7_trt --help >/dev/null

if ! command -v tmux >/dev/null 2>&1; then
    echo "The T2 launcher needs tmux: sudo apt-get install -y tmux"
fi
printf '\nInstall complete. In each new shell:\n'
printf '  source %q/bin/activate\n' "$UV_PROJECT_ENVIRONMENT"
printf '  source %q/scripts/activate_thor.sh\n' "$REPO_ROOT"
printf '  export T2_GR00T_PYTHON=%q\n' "$VENV_PYTHON"
echo '  export T2_GR00T_INFERENCE_MODE=tensorrt'
echo 'Do not use uv run / root uv sync with this environment; invoke python directly.'
