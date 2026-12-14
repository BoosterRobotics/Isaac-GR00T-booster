from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import threading
import tomllib
from types import SimpleNamespace
import zipfile

import pytest
from scripts.deployment import pypi_mirror as mirrors


REPO_ROOT = Path(__file__).resolve().parents[3]
GPU_HASH = "sha256:" + "a" * 64


def gpu_lock(url, checksum=GPU_HASH):
    checksum_field = f', hash = "{checksum}"' if checksum else ""
    return (
        '[[package]]\nname = "gpu-package"\nversion = "1.0"\n'
        'source = { registry = "https://pypi.nvidia.com/" }\n'
        f'wheels = [{{ url = "{url}"{checksum_field} }}]\n'
    )


@pytest.mark.parametrize("host", ["download.pytorch.org", "download-r2.pytorch.org"])
def test_torch_candidates_preserve_exact_build_architecture_and_filename(host):
    path = "/whl/cu132/torch-2.13.0%2Bcu132-cp312-cp312-manylinux_2_28_aarch64.whl"
    candidates = mirrors.gpu_wheel_candidates(f"https://{host}{path}", GPU_HASH)
    assert candidates == {
        "pytorch": "https://download.pytorch.org" + path,
        "pytorch-r2": "https://download-r2.pytorch.org" + path,
        "sjtu": "https://mirror.sjtu.edu.cn" + path.replace("/whl/", "/pytorch-wheels/"),
    }


@pytest.mark.parametrize("checksum", [None, "", "sha256:metadata-only"])
def test_unhashed_torch_never_uses_third_party_mirror(checksum):
    url = "https://download-r2.pytorch.org/whl/cu132/torch.whl"
    assert set(mirrors.gpu_wheel_candidates(url, checksum)) == {"pytorch", "pytorch-r2"}


@pytest.mark.parametrize("host", ["pypi.nvidia.com", "pypi.nvidia.cn"])
def test_nvidia_candidates_preserve_exact_wheel(host):
    path = "/tensorrt-cu13-libs/tensorrt_cu13_libs-10.16.1.11-py3-none-manylinux_2_35_aarch64.whl"
    assert mirrors.gpu_wheel_candidates(f"https://{host}{path}", GPU_HASH) == {
        "nvidia": "https://pypi.nvidia.com" + path,
        "nvidia-cn": "https://pypi.nvidia.cn" + path,
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/torch.whl",
        "http://download.pytorch.org/whl/torch.whl",
        "https://download.pytorch.org/not-whl/torch.whl",
    ],
)
def test_gpu_mapping_does_not_rewrite_unknown_or_insecure_urls(url):
    assert mirrors.gpu_wheel_candidates(url, GPU_HASH) == {}


def test_gpu_auto_probes_in_parallel_and_selects_fastest(monkeypatch, capsys):
    url = "https://pypi.nvidia.com/libs/libs-1.0-py3-none-manylinux_2_35_aarch64.whl"
    barrier = threading.Barrier(2, timeout=2)

    def probe(candidate):
        barrier.wait()
        return 0.1 if "nvidia.cn" in candidate else 0.5

    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(mirrors, "probe_wheel", probe)
    original = gpu_lock(url)
    expected = original.replace("https://pypi.nvidia.com/libs/", "https://pypi.nvidia.cn/libs/")
    assert mirrors.remap_gpu_wheels(original, "auto") == expected
    assert "Selected GPU wheel source for gpu-package: nvidia-cn" in capsys.readouterr().err


def test_gpu_auto_excludes_failed_endpoints_and_falls_back(monkeypatch):
    url = "https://pypi.nvidia.cn/libs/libs-1.0-py3-none-manylinux_2_35_aarch64.whl"

    def probe(candidate):
        if "nvidia.cn" in candidate:
            raise subprocess.TimeoutExpired("curl", 4)
        return 0.3

    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(mirrors, "probe_wheel", probe)
    assert "https://pypi.nvidia.com/libs/" in mirrors.remap_gpu_wheels(gpu_lock(url), "auto")

    def fail(candidate):
        raise ValueError("404")

    monkeypatch.setattr(mirrors, "probe_wheel", fail)
    assert mirrors.remap_gpu_wheels(gpu_lock(url), "auto") == gpu_lock(url)


def test_gpu_official_override_and_missing_curl_skip_probes(monkeypatch):
    original = gpu_lock("https://pypi.nvidia.cn/libs/libs-1.0-py3-none-manylinux_2_35_aarch64.whl")
    monkeypatch.setattr(mirrors, "probe_wheel", lambda url: pytest.fail("unexpected probe"))
    assert mirrors.remap_gpu_wheels(original, "official") == original
    monkeypatch.setattr(mirrors.shutil, "which", lambda command: None)
    assert mirrors.remap_gpu_wheels(original, "auto") == original
    with pytest.raises(ValueError, match="GR00T_GPU_WHEEL_SOURCE"):
        mirrors.remap_gpu_wheels(original, "typo")


@pytest.mark.parametrize("directory", ["jetson", "jetson/inference"])
def test_gpu_remap_retains_all_metadata_hashes_and_versions(monkeypatch, directory):
    original = (REPO_ROOT / "scripts/deployment" / directory / "uv.lock").read_text()
    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    calls = []

    def probe(url):
        calls.append(url)
        return 0.1 if ("sjtu" in url or "nvidia.cn" in url) else 0.3

    monkeypatch.setattr(mirrors, "probe_wheel", probe)
    before = tomllib.loads(original)
    after = tomllib.loads(mirrors.remap_gpu_wheels(original, "auto"))
    assert any("sjtu" in url for url in calls)
    assert not any("sjtu" in url and "/torch-" in url for url in calls)
    for old, new in zip(before["package"], after["package"], strict=True):
        for old_wheel, new_wheel in zip(old.get("wheels", []), new.get("wheels", []), strict=True):
            old_url = old_wheel["url"]
            candidates = mirrors.gpu_wheel_candidates(old_url, old_wheel.get("hash"))
            assert new_wheel["url"] in [old_url, *candidates.values()]
            new_wheel["url"] = old_url
        assert old == new


@pytest.mark.parametrize("response", [b"<html>challenge</html>", b"PK\x03\x04"])
def test_gpu_probe_rejects_invalid_wheel_samples(monkeypatch, response):
    monkeypatch.setattr(mirrors, "fetch", lambda url, sample: response)
    with pytest.raises(ValueError, match="wheel bytes"):
        mirrors.probe_wheel("https://example.com/wheel.whl")


def test_gpu_only_remap_still_uses_temporary_project_with_pypi_selected(tmp_path, monkeypatch):
    url = "https://pypi.nvidia.com/libs/libs-1.0-py3-none-manylinux_2_35_aarch64.whl"
    original = gpu_lock(url)
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text(original)
    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setenv("GR00T_GPU_WHEEL_SOURCE", "auto")
    monkeypatch.setattr(mirrors, "probe_wheel", lambda url: 0.1 if "nvidia.cn" in url else 0.3)
    temporary_paths = []

    def run(command, *, env):
        temporary = Path(command[command.index("--project") + 1])
        assert temporary != tmp_path
        assert "https://pypi.nvidia.cn/libs/" in (temporary / "uv.lock").read_text()
        temporary_paths.append(temporary)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mirrors.subprocess, "run", run)
    assert mirrors.sync_project(tmp_path, mirrors.INDEXES[0], ["--locked"]) == 0
    assert (tmp_path / "uv.lock").read_text() == original
    assert not temporary_paths[0].exists()


@pytest.mark.parametrize("installer", ["install_deps.sh", "install_inference_deps.sh"])
def test_jetson_installers_share_selection_and_export_to_uv_and_pip(installer):
    text = (REPO_ROOT / "scripts/deployment/jetson" / installer).read_text()
    assert 'UV_DEFAULT_INDEX="$(python3 "$SCRIPT_DIR/../pypi_mirror.py" select)"' in text
    assert 'export PIP_INDEX_URL="$UV_DEFAULT_INDEX"' in text
    assert '"$SCRIPT_DIR/../pypi_mirror.py" sync' in text
    assert '--index "$UV_DEFAULT_INDEX" --' in text
    assert "--locked" in text
    for alias in ("thor", "orin"):
        assert (REPO_ROOT / "scripts/deployment" / alias / installer).resolve() == (
            REPO_ROOT / "scripts/deployment/jetson" / installer
        )


@pytest.mark.parametrize("index", mirrors.INDEXES)
def test_explicit_index_skips_network(monkeypatch, capsys, index):
    monkeypatch.setattr(mirrors, "probe_index", lambda index: pytest.fail("unexpected probe"))
    assert mirrors.select_index(index.name) == index
    assert mirrors.resolve_index(index.url + "/") == index
    assert "skipping probe" in capsys.readouterr().err


def test_invalid_override_fails():
    with pytest.raises(ValueError, match="GR00T_PYPI_INDEX"):
        mirrors.select_index("typo")


def test_auto_probes_concurrently_and_selects_fastest(monkeypatch, capsys):
    barrier = threading.Barrier(3, timeout=2)

    def probe(index):
        barrier.wait()
        return {"pypi": (0.8, 1e6), "aliyun": (0.2, 3e6), "tsinghua": (0.4, 2e6)}[index.name]

    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(mirrors, "probe_index", probe)
    assert mirrors.select_index("auto").name == "aliyun"
    output = capsys.readouterr().err
    assert "200 ms" in output
    assert "Selected fastest" in output


def test_failed_sources_excluded(monkeypatch, capsys):
    def probe(index):
        if index.name == "pypi":
            raise subprocess.TimeoutExpired("curl", 4)
        if index.name == "aliyun":
            raise ValueError("HTTP 403")
        return 0.5, 1e6

    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(mirrors, "probe_index", probe)
    assert mirrors.select_index("auto").name == "tsinghua"
    assert "unavailable" in capsys.readouterr().err


def test_all_fail_falls_back_to_pypi(monkeypatch, capsys):
    def probe(index):
        raise ValueError("unreachable")

    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(mirrors, "probe_index", probe)
    assert mirrors.select_index("auto").name == "pypi"
    assert "All probes failed" in capsys.readouterr().err


def test_auto_requires_curl_but_manual_selection_does_not(monkeypatch):
    monkeypatch.setattr(mirrors.shutil, "which", lambda command: None)
    with pytest.raises(ValueError, match="curl is required"):
        mirrors.select_index("auto")
    assert mirrors.select_index("pypi").name == "pypi"


@pytest.mark.parametrize("index", mirrors.INDEXES)
def test_probe_reads_relative_or_absolute_wheel_link(monkeypatch, index):
    calls = []
    page_url = f"{index.url}/pip/"
    wheel_url = index.packages_url + "aa/bb/" + mirrors.PROBE_WHEEL
    link = wheel_url if index.name == "pypi" else "../../packages/aa/bb/" + mirrors.PROBE_WHEEL
    sample = b"PK\x03\x04" + b"x" * (mirrors.PROBE_BYTES - 4)

    def fetch(url, *, sample=False):
        calls.append((url, sample))
        return payload if sample else f'<a href="{link}#sha256=abc">wheel</a>'.encode()

    payload = sample
    clock = iter([0.0, 0.1, 0.1, 0.3])
    monkeypatch.setattr(mirrors, "fetch", fetch)
    monkeypatch.setattr(mirrors.time, "perf_counter", lambda: next(clock))
    elapsed, rate = mirrors.probe_index(index)
    assert elapsed == pytest.approx(0.3)
    assert rate == pytest.approx(mirrors.PROBE_BYTES / 0.2)
    assert calls == [(page_url, False), (wheel_url, True)]


@pytest.mark.parametrize("response", [b"<html>Access denied</html>", b"PK\x03\x04"])
def test_probe_rejects_invalid_downloads(monkeypatch, response):
    index = mirrors.INDEXES[0]
    link = index.packages_url + mirrors.PROBE_WHEEL
    monkeypatch.setattr(
        mirrors,
        "fetch",
        lambda url, sample=False: response if sample else f'<a href="{link}">'.encode(),
    )
    with pytest.raises(ValueError, match="wheel bytes"):
        mirrors.probe_index(index)


def test_probe_rejects_missing_wheel_or_wrong_download_host(monkeypatch):
    monkeypatch.setattr(mirrors, "fetch", lambda url: b"<html>Blocked</html>")
    with pytest.raises(ValueError, match="not found"):
        mirrors.probe_index(mirrors.INDEXES[1])
    monkeypatch.setattr(
        mirrors,
        "fetch",
        lambda url: (
            f'<a href="https://files.pythonhosted.org/packages/{mirrors.PROBE_WHEEL}">'.encode()
        ),
    )
    with pytest.raises(ValueError, match="download host"):
        mirrors.probe_index(mirrors.INDEXES[1])


def test_fetch_is_bounded_and_uses_verified_https(monkeypatch):
    def run(command, **kwargs):
        assert command[command.index("--max-time") + 1] == "3"
        assert command[command.index("--connect-timeout") + 1] == "2"
        assert command[command.index("--range") + 1] == "0-262143"
        assert command[command.index("--proto-redir") + 1] == "=https"
        assert "--insecure" not in command
        assert kwargs["timeout"] == 4
        return SimpleNamespace(returncode=0, stdout=b"wheel", stderr=b"")

    monkeypatch.setattr(mirrors.subprocess, "run", run)
    assert mirrors.fetch("https://example.com/wheel.whl", sample=True) == b"wheel"


@pytest.mark.parametrize("directory", ["jetson", "jetson/inference"])
@pytest.mark.parametrize("index", mirrors.INDEXES)
def test_remapping_keeps_locked_versions_hashes_and_cuda_sources(directory, index):
    original = (REPO_ROOT / "scripts/deployment" / directory / "uv.lock").read_text()
    before = tomllib.loads(original)
    after = tomllib.loads(mirrors.remap_lock(original, index))
    for previous, remapped in zip(before["package"], after["package"], strict=True):
        if previous["source"].get("registry") != mirrors.INDEXES[0].url:
            assert previous == remapped
            continue
        assert remapped["source"]["registry"] == index.url
        for artifact in remapped.get("wheels", []) + [remapped.get("sdist", {})]:
            if "url" in artifact:
                assert artifact["url"].startswith(index.packages_url)
        restored = str(remapped).replace(index.url, mirrors.INDEXES[0].url)
        restored = restored.replace(index.packages_url, mirrors.INDEXES[0].packages_url)
        assert restored == str(previous)


@pytest.mark.parametrize("returncode", [0, 7])
def test_sync_uses_temporary_lock_and_cleans_up_on_success_or_failure(
    tmp_path, monkeypatch, returncode
):
    project = tmp_path / "project with spaces"
    project.mkdir()
    manifest = "[project]\nname = 'example'\n"
    lock = '[[package]]\nsource = { registry = "https://pypi.org/simple" }\n'
    (project / "pyproject.toml").write_text(manifest)
    (project / "uv.lock").write_text(lock)
    temporary_paths = []

    def run(command, *, env):
        directory = Path(command[command.index("--project") + 1])
        temporary_paths.append(directory)
        assert directory != project
        assert (directory / "pyproject.toml").read_text() == manifest
        assert mirrors.INDEXES[1].url in (directory / "uv.lock").read_text()
        assert command[-2:] == ["--default-index", mirrors.INDEXES[1].url]
        assert "--locked" in command
        assert Path(env["UV_PROJECT_ENVIRONMENT"]).is_absolute()
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(mirrors.subprocess, "run", run)
    assert mirrors.sync_project(project, mirrors.INDEXES[1], ["--locked", "--no-dev"]) == returncode
    assert (project / "pyproject.toml").read_text() == manifest
    assert (project / "uv.lock").read_text() == lock
    assert not temporary_paths[0].exists()


def test_pypi_sync_keeps_original_project(tmp_path, monkeypatch):
    def run(command, *, env):
        assert command == [
            "uv",
            "sync",
            "--project",
            str(tmp_path),
            "--locked",
            "--default-index",
            mirrors.INDEXES[0].url,
        ]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mirrors.subprocess, "run", run)
    assert mirrors.sync_project(tmp_path, mirrors.INDEXES[0], ["--locked"]) == 0


@pytest.mark.parametrize("configured", [None, ".custom-venv"])
def test_mirror_sync_never_creates_venv_in_temporary_project(tmp_path, monkeypatch, configured):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text("")
    if configured is None:
        monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", configured)

    def run(command, *, env):
        assert env["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / (configured or ".venv"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mirrors.subprocess, "run", run)
    assert mirrors.sync_project(tmp_path, mirrors.INDEXES[1], ["--locked"]) == 0


@pytest.mark.skipif(not shutil.which("uv"), reason="uv is not installed")
@pytest.mark.parametrize("corrupt_mirror", [False, True])
def test_real_uv_installs_remapped_locked_wheel_without_external_network(
    tmp_path, monkeypatch, capfd, corrupt_mirror
):
    served = tmp_path / "server"
    packages = served / "packages"
    packages.mkdir(parents=True)
    filename = "mirror_test_package-1.0-py3-none-any.whl"
    wheel = packages / filename
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("mirror_test_package.py", "VALUE = 42\n")
        archive.writestr(
            "mirror_test_package-1.0.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: mirror-test-package\nVersion: 1.0\n",
        )
        archive.writestr(
            "mirror_test_package-1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr("mirror_test_package-1.0.dist-info/RECORD", "")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    gpu_packages = served / "gpu-packages"
    gpu_packages.mkdir()
    gpu_wheel = gpu_packages / filename
    shutil.copyfile(wheel, gpu_wheel)
    if corrupt_mirror:
        with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(gpu_wheel, "w") as target:
            for entry in source.infolist():
                payload = source.read(entry.filename)
                if entry.filename == "mirror_test_package.py":
                    payload = payload.replace(b"42", b"43")
                target.writestr(entry, payload)
        assert gpu_wheel.stat().st_size == wheel.stat().st_size
    simple = served / "simple/mirror-test-package"
    simple.mkdir(parents=True)
    (simple / "index.html").write_text(
        f'<a href="../../packages/{filename}#sha256={digest}">{filename}</a>'
    )
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(served)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "mirror-project"\nversion = "0.1.0"\nrequires-python = ">=3.12,<3.13"\n'
        'dependencies = ["mirror-test-package==1.0"]\n[tool.uv]\npackage = false\n'
    )
    base = f"http://127.0.0.1:{server.server_port}"
    index = mirrors.PackageIndex("local-test", f"{base}/simple", f"{base}/packages/")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "venv"))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("GR00T_GPU_WHEEL_SOURCE", "auto")
    monkeypatch.setattr(mirrors.shutil, "which", lambda command: "/usr/bin/curl")
    monkeypatch.setattr(
        mirrors,
        "gpu_wheel_candidates",
        lambda url, checksum: {
            "local": url,
            "local-fast": url.replace("/packages/", "/gpu-packages/"),
        },
    )
    monkeypatch.setattr(mirrors, "probe_wheel", lambda url: 0.1 if "/gpu-packages/" in url else 0.3)
    try:
        subprocess.run(
            ["uv", "lock", "--project", str(project), "--default-index", index.url],
            check=True,
            capture_output=True,
            timeout=30,
        )
        lockfile = project / "uv.lock"
        original = lockfile.read_text().replace(index.url, mirrors.INDEXES[0].url)
        original = original.replace(index.packages_url, mirrors.INDEXES[0].packages_url)
        lockfile.write_text(original)
        requests.clear()
        monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "install-cache"))
        result = mirrors.sync_project(project, index, ["--locked", "--no-dev"])
        assert f"/gpu-packages/{filename}" in requests
        assert lockfile.read_text() == original
        if corrupt_mirror:
            assert result != 0
            diagnostic = capfd.readouterr().err.lower()
            assert "hash mismatch" in diagnostic, diagnostic
            return
        assert result == 0
        subprocess.run(
            [
                str(tmp_path / "venv/bin/python"),
                "-c",
                "import mirror_test_package; assert mirror_test_package.VALUE == 42",
            ],
            check=True,
            timeout=10,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
