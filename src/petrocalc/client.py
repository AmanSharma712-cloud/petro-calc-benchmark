"""Minimal HTTP clients for Ollama and OpenAI-compatible LLM endpoints (stdlib only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:300]}") from exc


def query_ollama(
    model: str,
    prompt: str,
    base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
    timeout: int = 180,
) -> str:
    """Send a single prompt to a local Ollama server and return its text response."""
    url = base_url.rstrip("/") + "/api/generate"
    data = _post_json(
        url,
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=timeout,
    )
    return str(data.get("response", ""))


def query_openai_compatible(
    model: str,
    prompt: str,
    base_url: str,
    api_key: str = "",
    temperature: float = 0.0,
    timeout: int = 120,
) -> str:
    """Send a chat completion request to any OpenAI-compatible API endpoint."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    data = _post_json(
        url,
        {
            "model": model,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        },
        headers=headers,
        timeout=timeout,
    )
    choices = data.get("choices", [])
    if not choices:
        return ""
    return str(choices[0].get("message", {}).get("content", ""))
