"""Ollama client for vision and text models with structured (JSON-schema) output."""

from __future__ import annotations

import base64
import json
import os

import httpx

OLLAMA_URL = os.environ.get("LABELLENS_OLLAMA_URL", "http://localhost:11434")


class ModelError(RuntimeError):
    pass


def chat_json(model: str, prompt: str, schema: dict, image: bytes | None = None, timeout: float = 300) -> dict:
    msg: dict = {"role": "user", "content": prompt}
    if image is not None:
        msg["images"] = [base64.b64encode(image).decode()]
    body = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "think": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 8192},
        "keep_alive": "10m",
    }
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    except httpx.HTTPError as e:
        raise ModelError(f"Ollama unreachable at {OLLAMA_URL}: {e}") from e
    if r.status_code != 200:
        raise ModelError(f"{model}: HTTP {r.status_code} {r.text[:200]}")
    content = r.json()["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise ModelError(f"{model} returned invalid JSON: {content[:200]}") from e


def installed_models() -> list[str]:
    try:
        return [m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]]
    except (httpx.HTTPError, KeyError):
        return []
