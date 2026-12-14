#!/usr/bin/env python3
"""Reviewable Qwen-first subtask interval annotation for LeRobot datasets.

Qwen proposals are written to ``meta/episode_subtask_proposals.jsonl``.  The
browser only writes human-reviewed labels to ``meta/episode_subtasks.jsonl``.
This keeps model output available for audit without treating it as ground truth.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ASSET_DIR = Path(__file__).with_suffix("")
REVIEW_FILE = "episode_subtasks.jsonl"
PROPOSAL_FILE = "episode_subtask_proposals.jsonl"
TAXONOMY_SCHEMA_VERSION = 1
MEDIA_RE = re.compile(r"^/media/episode_(\d{6})\.mp4$")
EPISODE_RE = re.compile(r"^/api/episodes/(\d+)(?:/(review))?$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        temporary_path = Path(stream.name)
    temporary_path.replace(path)


def load_taxonomy(path: Path) -> dict[str, Any]:
    """Load a closed subtask taxonomy and reject ambiguous IDs early."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid taxonomy file {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != TAXONOMY_SCHEMA_VERSION:
        raise ValueError(f"Taxonomy {path} must have schema_version {TAXONOMY_SCHEMA_VERSION}")
    subtasks = raw.get("subtasks")
    if not isinstance(subtasks, list) or not subtasks:
        raise ValueError("Taxonomy must contain a non-empty subtasks array")
    normalized = []
    identifiers = set()
    for item in subtasks:
        if not isinstance(item, dict):
            raise ValueError("Each taxonomy subtask must be an object")
        identifier = item.get("id")
        label = item.get("label")
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", identifier):
            raise ValueError(f"Invalid subtask id: {identifier!r}")
        if identifier in identifiers:
            raise ValueError(f"Duplicate subtask id: {identifier}")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Subtask {identifier} needs a non-empty label")
        identifiers.add(identifier)
        normalized.append(
            {
                "id": identifier,
                "label": label.strip(),
                "definition": str(item.get("definition", "")).strip(),
            }
        )
    return {"schema_version": TAXONOMY_SCHEMA_VERSION, "subtasks": normalized}


def _indexed_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows = {}
    for row in _read_jsonl(path):
        try:
            episode_index = int(row["episode_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid row in {path}: missing integer episode_index") from exc
        if episode_index in rows:
            raise ValueError(f"Duplicate episode_index {episode_index} in {path}")
        rows[episode_index] = row
    return rows


def _float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


class AnnotationStore:
    """Strictly separates editable reviewed labels from immutable-style model proposals."""

    def __init__(self, dataset_path: Path, taxonomy: dict[str, Any]):
        self.dataset_path = dataset_path.expanduser().resolve()
        self.taxonomy = taxonomy
        self._subtask_ids = {item["id"] for item in taxonomy["subtasks"]}
        self.review_path = self.dataset_path / "meta" / REVIEW_FILE
        self.proposal_path = self.dataset_path / "meta" / PROPOSAL_FILE
        self._episodes = self._load_episodes()
        self.fps = self._load_fps()

    def _load_episodes(self) -> dict[int, dict[str, Any]]:
        path = self.dataset_path / "meta" / "episodes.jsonl"
        rows = _indexed_rows(path)
        if not rows:
            raise ValueError(f"No episode rows found in {path}")
        return rows

    def _load_fps(self) -> float:
        info_path = self.dataset_path / "meta" / "info.json"
        with suppress(OSError, json.JSONDecodeError):
            value = json.loads(info_path.read_text(encoding="utf-8")).get("fps")
            if value is not None and _float(value, "fps") > 0:
                return _float(value, "fps")
        return 50.0

    def duration(self, episode_index: int) -> float:
        try:
            length = int(self._episodes[episode_index]["length"])
        except KeyError as exc:
            raise ValueError(f"Unknown episode {episode_index}") from exc
        if length < 1:
            raise ValueError(f"Episode {episode_index} has invalid length {length}")
        return length / self.fps

    def video_path(self, episode_index: int) -> Path:
        if episode_index not in self._episodes:
            raise ValueError(f"Unknown episode {episode_index}")
        return (
            self.dataset_path
            / "videos"
            / f"chunk-{episode_index // 1000:03d}"
            / "observation.images.ego_view"
            / f"episode_{episode_index:06d}.mp4"
        )

    def _validate_segments(
        self, episode_index: int, segments: Any, *, proposal: bool
    ) -> list[dict[str, Any]]:
        if not isinstance(segments, list):
            raise ValueError("segments must be an array")
        duration = self.duration(episode_index)
        normalized = []
        for position, segment in enumerate(segments):
            if not isinstance(segment, dict):
                raise ValueError(f"segments[{position}] must be an object")
            subtask = segment.get("subtask")
            if subtask not in self._subtask_ids:
                raise ValueError(f"Unknown subtask {subtask!r}")
            start = _float(segment.get("start_seconds"), f"segments[{position}].start_seconds")
            end = _float(segment.get("end_seconds"), f"segments[{position}].end_seconds")
            if start < 0 or end <= start:
                raise ValueError(f"Invalid interval [{start}, {end})")
            if end > duration + 1e-6:
                raise ValueError(f"Interval end {end} exceeds episode duration {duration}")
            item = {
                "subtask": subtask,
                "start_seconds": round(start, 6),
                "end_seconds": round(end, 6),
            }
            if proposal:
                confidence = _float(
                    segment.get("confidence", 0.0), f"segments[{position}].confidence"
                )
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError("Proposal confidence must be in [0, 1]")
                item["confidence"] = round(confidence, 4)
            normalized.append(item)
        normalized.sort(key=lambda item: (item["start_seconds"], item["end_seconds"]))
        for before, after in zip(normalized, normalized[1:], strict=False):
            if after["start_seconds"] < before["end_seconds"] - 1e-6:
                raise ValueError("Subtask intervals may not overlap")
        return normalized

    def list_episodes(self) -> list[dict[str, Any]]:
        reviewed = _indexed_rows(self.review_path)
        proposals = _indexed_rows(self.proposal_path)
        result = []
        for episode_index, episode in sorted(self._episodes.items()):
            review = reviewed.get(episode_index)
            result.append(
                {
                    "episode_index": episode_index,
                    "length": int(episode["length"]),
                    "duration_seconds": round(self.duration(episode_index), 6),
                    "outcome": episode.get("outcome"),
                    "review_status": review.get("review_status", "unreviewed")
                    if review
                    else "unreviewed",
                    "proposal_count": len(proposals.get(episode_index, {}).get("segments", [])),
                }
            )
        return result

    def episode(self, episode_index: int) -> dict[str, Any]:
        if episode_index not in self._episodes:
            raise ValueError(f"Unknown episode {episode_index}")
        reviewed = _indexed_rows(self.review_path).get(episode_index)
        proposal = _indexed_rows(self.proposal_path).get(episode_index)
        return {
            "episode_index": episode_index,
            "duration_seconds": round(self.duration(episode_index), 6),
            "review": reviewed
            or {"episode_index": episode_index, "segments": [], "review_status": "unreviewed"},
            "proposal": proposal,
        }

    def save_review(self, episode_index: int, body: dict[str, Any]) -> dict[str, Any]:
        if episode_index not in self._episodes:
            raise ValueError(f"Unknown episode {episode_index}")
        review_status = body.get("review_status", "reviewed")
        if review_status not in {"reviewed", "needs_attention"}:
            raise ValueError("review_status must be reviewed or needs_attention")
        row = {
            "schema_version": 1,
            "episode_index": episode_index,
            "segments": self._validate_segments(
                episode_index, body.get("segments"), proposal=False
            ),
            "review_status": review_status,
            "source": "human_review",
        }
        rows = _indexed_rows(self.review_path)
        rows[episode_index] = row
        _atomic_write_jsonl(self.review_path, [rows[index] for index in sorted(rows)])
        return row

    def save_proposal(
        self, episode_index: int, segments: Any, *, model: str, sample_count: int
    ) -> dict[str, Any]:
        if episode_index not in self._episodes:
            raise ValueError(f"Unknown episode {episode_index}")
        row = {
            "schema_version": 1,
            "episode_index": episode_index,
            "segments": self._validate_segments(episode_index, segments, proposal=True),
            "source": "qwen_auto",
            "model": model,
            "sample_count": sample_count,
            "review_status": "pending",
        }
        rows = _indexed_rows(self.proposal_path)
        rows[episode_index] = row
        _atomic_write_jsonl(self.proposal_path, [rows[index] for index in sorted(rows)])
        return row


def _jpeg_samples(
    video_path: Path, duration: float, sample_count: int
) -> list[tuple[float, bytes]]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    timestamps = [duration * (index + 0.5) / sample_count for index in range(sample_count)]
    samples = []
    for timestamp in timestamps:
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp:.4f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ]
        result = subprocess.run(command, check=False, capture_output=True)
        if result.returncode or not result.stdout:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Could not extract frame at {timestamp:.3f}s: {error}")
        samples.append((timestamp, result.stdout))
    return samples


def _json_from_model_content(content: Any) -> dict[str, Any]:
    if not isinstance(content, str):
        raise ValueError("Qwen response content was not text")
    cleaned = (
        content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Qwen did not return JSON: {content[:300]!r}") from exc
    if not isinstance(value, dict):
        raise ValueError("Qwen JSON response must be an object")
    return value


def request_qwen_proposal(
    store: AnnotationStore,
    episode_index: int,
    *,
    base_url: str,
    model: str,
    sample_count: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Ask an OpenAI-compatible local Qwen server for an auditable proposal."""
    samples = _jpeg_samples(
        store.video_path(episode_index), store.duration(episode_index), sample_count
    )
    taxonomy_text = "\n".join(
        f"- {item['id']}: {item['label']} ({item['definition'] or 'No extra definition'})"
        for item in store.taxonomy["subtasks"]
    )
    prompt = (
        "You label one robot episode using the closed subtask taxonomy below. "
        "The frames are chronological and each one includes its timestamp. "
        "Only label an interval when the visual evidence supports it. Leave uncertain gaps unlabeled. "
        "Intervals must be non-overlapping half-open [start_seconds, end_seconds). "
        'Return JSON only: {"segments":[{"subtask":id,"start_seconds":number,'
        '"end_seconds":number,"confidence":0_to_1}]}.\n\n'
        f"Episode duration: {store.duration(episode_index):.3f} seconds\nTaxonomy:\n{taxonomy_text}"
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for timestamp, image in samples:
        encoded = base64.b64encode(image).decode("ascii")
        content.append({"type": "text", "text": f"Frame timestamp: {timestamp:.3f} seconds"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
        )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    url = base_url.rstrip("/") + "/chat/completions"
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            response_body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(
            f"Qwen server returned HTTP {exc.code}: {exc.read().decode(errors='replace')[:500]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach Qwen server at {url}: {exc}") from exc
    try:
        content = response_body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected Qwen response: {response_body!r}") from exc
    parsed = _json_from_model_content(content)
    return store.save_proposal(
        episode_index, parsed.get("segments"), model=model, sample_count=sample_count
    )


class AnnotationHandler(BaseHTTPRequestHandler):
    server: "AnnotationServer"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, status: int, body: Any) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _serve_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self._error(404, "Not found")
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_video(self, path: Path) -> None:
        if not path.is_file():
            self._error(404, "Video not found")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match:
                self._error(416, "Invalid Range")
                return
            start = int(match.group(1) or 0)
            end = int(match.group(2) or end)
            if start > end or end >= size:
                self._error(416, "Range outside file")
                return
        length = end - start + 1
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if range_header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self) -> None:
        try:
            if self.path == "/" or self.path == "/index.html":
                self._serve_file(ASSET_DIR / "index.html", "text/html; charset=utf-8")
                return
            if self.path in {"/app.js", "/styles.css"}:
                self._serve_file(ASSET_DIR / self.path[1:])
                return
            if self.path == "/api/status":
                self._json(
                    200, {"taxonomy": self.server.store.taxonomy, "fps": self.server.store.fps}
                )
                return
            if self.path == "/api/episodes":
                self._json(200, {"episodes": self.server.store.list_episodes()})
                return
            match = EPISODE_RE.fullmatch(self.path)
            if match and match.group(2) is None:
                self._json(200, self.server.store.episode(int(match.group(1))))
                return
            media_match = MEDIA_RE.fullmatch(self.path)
            if media_match:
                self._serve_video(self.server.store.video_path(int(media_match.group(1))))
                return
            self._error(404, "Not found")
        except ValueError as exc:
            self._error(400, str(exc))
        except OSError as exc:
            self._error(500, str(exc))

    def do_PUT(self) -> None:
        match = EPISODE_RE.fullmatch(self.path)
        if not match or match.group(2) != "review":
            self._error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Request body must be an object")
            row = self.server.store.save_review(int(match.group(1)), body)
            self._json(200, row)
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(400, str(exc))
        except OSError as exc:
            self._error(500, str(exc))


class AnnotationServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], store: AnnotationStore):
        super().__init__(address, AnnotationHandler)
        self.store = store


def _episode_indices(value: str | None, store: AnnotationStore) -> list[int]:
    if value is None:
        return []
    if value == "all":
        return sorted(store._episodes)
    try:
        indices = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise ValueError("--episode-indices must be comma-separated integers or all") from exc
    unknown = set(indices) - set(store._episodes)
    if unknown:
        raise ValueError(f"Unknown episode indices: {sorted(unknown)}")
    return indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True, help="Closed subtask taxonomy JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument(
        "--generate-proposals", action="store_true", help="Run local Qwen then exit"
    )
    parser.add_argument(
        "--episode-indices",
        help="Comma-separated indices, or all (required for --generate-proposals)",
    )
    parser.add_argument(
        "--qwen-base-url", help="OpenAI-compatible API base, e.g. http://127.0.0.1:8000/v1"
    )
    parser.add_argument("--qwen-model", help="Model name exposed by the local Qwen server")
    parser.add_argument("--sample-count", type=int, default=12)
    parser.add_argument("--qwen-timeout-seconds", type=float, default=180.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = AnnotationStore(args.dataset_path, load_taxonomy(args.taxonomy))
    if args.generate_proposals:
        if not args.qwen_base_url or not args.qwen_model:
            raise SystemExit("--generate-proposals requires --qwen-base-url and --qwen-model")
        indices = _episode_indices(args.episode_indices, store)
        if not indices:
            raise SystemExit("--generate-proposals requires --episode-indices")
        for episode_index in indices:
            proposal = request_qwen_proposal(
                store,
                episode_index,
                base_url=args.qwen_base_url,
                model=args.qwen_model,
                sample_count=args.sample_count,
                timeout_seconds=args.qwen_timeout_seconds,
            )
            print(f"episode {episode_index}: {len(proposal['segments'])} Qwen proposal segments")
        return
    server = AnnotationServer((args.host, args.port), store)
    print(f"Serving subtask review at http://{args.host}:{args.port}")
    print(f"Reviewed labels: {store.review_path}")
    print(f"Qwen proposals:  {store.proposal_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
