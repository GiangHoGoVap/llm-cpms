"""Thin client for a local Ollama server, used as the LLM backend for
the definition-refinement module (Section 3.4). Ollama exposes an
OpenAI-ish REST API at http://localhost:11434 by default; we use the
`/api/generate` endpoint with `format="json"` so responses come back
as parseable JSON without needing function-calling support.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import requests


@dataclass
class OllamaConfig:
    model: str = "llama3.1"  # any locally-pulled Ollama model works
    host: str = "http://localhost:11434"
    temperature: float = 0.4
    timeout: float = 120.0


class OllamaClient:
    def __init__(self, config: OllamaConfig | None = None):
        self.cfg = config or OllamaConfig()

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Calls Ollama and returns the parsed JSON response body.
        Raises `RuntimeError` (with the raw text attached) if the model's
        output isn't valid JSON -- callers should catch this and fall back
        to the greedy-selector's historical best definition (Algorithm 3),
        exactly as the paper's exploitation path would."""
        url = f"{self.cfg.host}/api/generate"
        payload = {
            "model": self.cfg.model,
            "system": system_prompt,
            "prompt": user_prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": self.cfg.temperature},
        }
        resp = requests.post(url, json=payload, timeout=self.cfg.timeout)
        resp.raise_for_status()
        body = resp.json()
        raw_text = body.get("response", "")
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Ollama returned non-JSON output: {raw_text!r}") from exc

    def is_reachable(self) -> bool:
        try:
            requests.get(f"{self.cfg.host}/api/tags", timeout=3.0)
            return True
        except requests.RequestException:
            return False
