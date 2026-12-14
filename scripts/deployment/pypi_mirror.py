"""Probe PyPI mirrors and sync a temporary, URL-remapped copy of a locked project."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import unquote, urldefrag, urljoin, urlsplit


@dataclass(frozen=True)
class PackageIndex:
    name: str
    url: str
    packages_url: str


INDEXES = (
    PackageIndex("pypi", "https://pypi.org/simple", "https://files.pythonhosted.org/packages/"),
    PackageIndex(
        "aliyun",
        "https://mirrors.aliyun.com/pypi/simple",
        "https://mirrors.aliyun.com/pypi/packages/",
    ),
    PackageIndex(
        "tsinghua",
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://pypi.tuna.tsinghua.edu.cn/packages/",
    ),
)
PROBE_WHEEL = "pip-25.0.1-py3-none-any.whl"
PROBE_BYTES = 256 * 1024


class WheelLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = None

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href", "")
        if Path(urlsplit(href).path).name == PROBE_WHEEL:
            self.href = href


def resolve_index(value: str) -> PackageIndex:
    for index in INDEXES:
        if value == index.name or value.rstrip("/") == index.url:
            return index
    raise ValueError("GR00T_PYPI_INDEX must be auto, pypi, aliyun, or tsinghua")


def fetch(url: str, *, sample: bool = False) -> bytes:
    command = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "2",
        "--max-time",
        "3",
        "--retry",
        "0",
        "--max-filesize",
        str(2 * 1024 * 1024),
    ]
    if sample:
        command.extend(["--range", f"0-{PROBE_BYTES - 1}"])
    else:
        command.extend(["--header", "Accept: text/html"])
    result = subprocess.run(command + [url], capture_output=True, timeout=4)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip()[:200])
    return result.stdout


def probe_index(index: PackageIndex) -> tuple[float, float]:
    started = time.perf_counter()
    page_url = f"{index.url}/pip/"
    links = WheelLinks()
    links.feed(fetch(page_url).decode("utf-8"))
    if links.href is None:
        raise ValueError(f"{PROBE_WHEEL} not found in index")
    wheel_url = urldefrag(urljoin(page_url, links.href))[0]
    if not wheel_url.startswith(index.packages_url):
        raise ValueError("wheel URL does not use the expected mirror download host/path")
    index_elapsed = time.perf_counter() - started
    download_started = time.perf_counter()
    sample = fetch(wheel_url, sample=True)
    download_elapsed = max(time.perf_counter() - download_started, 1e-6)
    if len(sample) < 1024 or not sample.startswith(b"PK\x03\x04"):
        raise ValueError("download probe did not return wheel bytes")
    rate = len(sample) / download_elapsed
    return index_elapsed + PROBE_BYTES / rate, rate


def select_index(requested: str) -> PackageIndex:
    if requested != "auto":
        index = resolve_index(requested)
        print(f"PyPI index override: {index.name} ({index.url}); skipping probe", file=sys.stderr)
        return index
    if not shutil.which("curl"):
        raise ValueError(
            "curl is required for mirror probing; install curl or set GR00T_PYPI_INDEX=pypi"
        )
    print(
        "Probing PyPI / Aliyun / Tsinghua in parallel (index + 256 KiB wheel sample)...",
        file=sys.stderr,
    )
    candidates = []
    with ThreadPoolExecutor(max_workers=len(INDEXES)) as executor:
        futures = [(index, executor.submit(probe_index, index)) for index in INDEXES]
        for index, future in futures:
            try:
                elapsed, rate = future.result()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"  {index.name}: unavailable ({error})", file=sys.stderr)
            else:
                print(
                    f"  {index.name}: {elapsed * 1000:.0f} ms, {rate / 1024**2:.2f} MiB/s",
                    file=sys.stderr,
                )
                candidates.append((elapsed, index))
    if not candidates:
        print(
            "WARNING: All probes failed; falling back to PyPI (uv may still use cached packages).",
            file=sys.stderr,
        )
        return INDEXES[0]
    index = min(candidates, key=lambda candidate: candidate[0])[1]
    print(f"Selected fastest PyPI index: {index.name} ({index.url})", file=sys.stderr)
    return index


def remap_lock(text: str, index: PackageIndex) -> str:
    official = INDEXES[0]
    blocks = text.split("[[package]]")
    for position, block in enumerate(blocks):
        if f'registry = "{official.url}"' in block:
            blocks[position] = block.replace(official.packages_url, index.packages_url)
    return "[[package]]".join(blocks).replace(f'"{official.url}"', f'"{index.url}"')


def gpu_wheel_candidates(url: str, checksum: str | None) -> dict[str, str]:
    parsed = urlsplit(url)
    if parsed.scheme != "https":
        return {}
    if parsed.netloc in {"download.pytorch.org", "download-r2.pytorch.org"}:
        if not parsed.path.startswith("/whl/"):
            return {}
        candidates = {
            "pytorch": parsed._replace(netloc="download.pytorch.org").geturl(),
            "pytorch-r2": parsed._replace(netloc="download-r2.pytorch.org").geturl(),
        }
        if checksum and checksum.startswith("sha256:") and len(checksum) == 71:
            candidates["sjtu"] = parsed._replace(
                netloc="mirror.sjtu.edu.cn",
                path=parsed.path.replace("/whl/", "/pytorch-wheels/", 1),
            ).geturl()
        return candidates
    if parsed.netloc in {"pypi.nvidia.com", "pypi.nvidia.cn"}:
        return {
            "nvidia": parsed._replace(netloc="pypi.nvidia.com").geturl(),
            "nvidia-cn": parsed._replace(netloc="pypi.nvidia.cn").geturl(),
        }
    return {}


def probe_wheel(url: str) -> float:
    started = time.perf_counter()
    sample = fetch(url, sample=True)
    elapsed = max(time.perf_counter() - started, 1e-6)
    if len(sample) < 1024 or not sample.startswith(b"PK\x03\x04"):
        raise ValueError("download probe did not return wheel bytes")
    return elapsed * PROBE_BYTES / len(sample)


def remap_gpu_wheels(text: str, requested: str) -> str:
    if requested == "official":
        return text
    if requested != "auto":
        raise ValueError("GR00T_GPU_WHEEL_SOURCE must be auto or official")
    wheels = {}
    for package in tomllib.loads(text).get("package", []):
        for wheel in package.get("wheels", []):
            url = wheel["url"]
            filename = unquote(Path(urlsplit(url).path).name)
            if not (
                ("aarch64" in filename or filename.endswith("-none-any.whl"))
                and ("cp312" in filename or "-py3-" in filename)
            ):
                continue
            candidates = gpu_wheel_candidates(url, wheel.get("hash"))
            if candidates:
                wheels[url] = (package["name"], candidates)
    if not wheels:
        return text
    if not shutil.which("curl"):
        print("WARNING: curl unavailable; retaining locked GPU wheel URLs", file=sys.stderr)
        return text
    print(
        "Probing exact locked GPU wheels (256 KiB each, at most 6 concurrent requests)...",
        file=sys.stderr,
    )
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            original: [
                (label, url, executor.submit(probe_wheel, url)) for label, url in candidates.items()
            ]
            for original, (name, candidates) in wheels.items()
        }
        for original, probes in futures.items():
            name, candidates = wheels[original]
            if "pytorch" in candidates and "sjtu" not in candidates:
                print(
                    f"  {name}: no locked SHA256; only PyTorch-owned download endpoints are eligible",
                    file=sys.stderr,
                )
            available = []
            for label, url, future in probes:
                try:
                    elapsed = future.result()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    print(f"  {name}/{label}: unavailable ({error})", file=sys.stderr)
                else:
                    print(f"  {name}/{label}: {elapsed * 1000:.0f} ms", file=sys.stderr)
                    available.append((elapsed, label, url))
            if not available:
                print(
                    f"WARNING: {name}: all probes failed; retaining locked wheel URL",
                    file=sys.stderr,
                )
                continue
            elapsed, label, selected = min(available, key=lambda candidate: candidate[0])
            print(f"Selected GPU wheel source for {name}: {label}", file=sys.stderr)
            text = text.replace(f'"{original}"', f'"{selected}"')
    return text


def sync_project(project: Path, index: PackageIndex, arguments: list[str]) -> int:
    environment = os.environ.copy()
    venv_path = Path(environment.get("UV_PROJECT_ENVIRONMENT", ".venv"))
    if not venv_path.is_absolute():
        venv_path = (project / venv_path).resolve()
    environment["UV_PROJECT_ENVIRONMENT"] = str(venv_path)

    def sync(directory):
        return subprocess.run(
            ["uv", "sync", "--project", str(directory), *arguments, "--default-index", index.url],
            env=environment,
        ).returncode

    lock_path = project / "uv.lock"
    original_lock = lock_path.read_text() if lock_path.is_file() else ""
    remapped_lock = remap_gpu_wheels(
        remap_lock(original_lock, index), os.environ.get("GR00T_GPU_WHEEL_SOURCE", "auto")
    )
    if index == INDEXES[0] and remapped_lock == original_lock:
        return sync(project)
    with tempfile.TemporaryDirectory(prefix="gr00t-pypi-") as temporary:
        directory = Path(temporary)
        shutil.copyfile(project / "pyproject.toml", directory / "pyproject.toml")
        (directory / "uv.lock").write_text(remapped_lock)
        return sync(directory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("select", help="print the fastest index URL; probe details go to stderr")
    sync_parser = subparsers.add_parser(
        "sync", help="sync without rewriting the repository lockfile"
    )
    sync_parser.add_argument("--project", type=Path, required=True)
    sync_parser.add_argument("--index", required=True)
    sync_parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.command == "select":
            print(select_index(os.environ.get("GR00T_PYPI_INDEX", "auto")).url)
            return 0
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        return sync_project(args.project, resolve_index(args.index), arguments)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
