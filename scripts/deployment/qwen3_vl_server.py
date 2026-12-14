#!/usr/bin/env python3
"""Small OpenAI-compatible Qwen3-VL server for local annotation proposals."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def _image_from_url(url: str) -> Image.Image:
    prefix = "data:image/jpeg;base64,"
    if not url.startswith(prefix):
        raise ValueError("Only data:image/jpeg;base64 image URLs are supported")
    return Image.open(io.BytesIO(base64.b64decode(url[len(prefix) :]))).convert("RGB")


class QwenRuntime:
    def __init__(self, model_path: Path, max_new_tokens: int):
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
        ).eval()

    def complete(self, messages: list[dict[str, Any]]) -> str:
        normalized = []
        for message in messages:
            content = []
            for item in message.get("content", []):
                if item.get("type") == "text":
                    content.append({"type": "text", "text": item.get("text", "")})
                elif item.get("type") == "image_url":
                    content.append(
                        {"type": "image", "image": _image_from_url(item["image_url"]["url"])}
                    )
                else:
                    raise ValueError(f"Unsupported content type: {item.get('type')}")
            normalized.append({"role": message["role"], "content": content})
        inputs = self.processor.apply_chat_template(
            normalized,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        prompt_length = inputs["input_ids"].shape[1]
        return self.processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[
            0
        ]


class Handler(BaseHTTPRequestHandler):
    runtime: QwenRuntime

    def log_message(self, format: str, *args: Any) -> None:
        print(format % args, flush=True)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(200, {"status": "ok", "model": "Qwen3-VL-8B-Instruct"})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            content = self.runtime.complete(payload["messages"])
            self._json(
                200,
                {
                    "id": "qwen3-vl-local",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        except Exception as exc:  # expose request errors to the caller, keep server alive
            self._json(400, {"error": str(exc)})

    def _json(self, status: int, body: Any) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    runtime = QwenRuntime(args.model_path, args.max_new_tokens)
    Handler.runtime = runtime
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Qwen3-VL server listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
