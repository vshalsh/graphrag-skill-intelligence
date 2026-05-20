"""HTTP client for the local Ollama server."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx


class OllamaClient:
    """Thin wrapper over Ollama's /api/generate endpoint."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.timeout = timeout

    def generate(self, prompt: str, system: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        response = httpx.post(
            f"{self.url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }
        if system:
            payload["system"] = system
        response = httpx.post(
            f"{self.url}/api/generate",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        raw = response.json().get("response", "{}")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
