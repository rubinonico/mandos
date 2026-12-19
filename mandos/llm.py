"""One model client. Two targets: a local llama-server, or any OpenAI-compatible API.

WHY THIS EXISTS
    hyde.py, answer.py and research.py each built their own request. None sent an
    Authorization header, so `MANDOS_LLM_URL` could only ever point at llama-server, and
    the whole model-assisted half of the engine was unreachable whenever no .gguf was on
    disk. The fix is one function, imported three times.

CONTRACT
    Local (no MANDOS_LLM_KEY):   POST to MANDOS_LLM_URL (default llama-server), no auth,
                                 keep llama's chat_template_kwargs so thinking stays off.
    Remote (MANDOS_LLM_KEY set): add `Authorization: Bearer <key>`, drop llama-only
                                 kwargs (a hosted API rejects unknown fields), and take the
                                 model name from MANDOS_LLM_MODEL (default "local").

AIR-GAP: urllib is imported INSIDE the call, so importing this module opens nothing. The
B6 probe must keep reporting zero network events with MANDOS_* unset.
"""
from __future__ import annotations

import json
import os

DEFAULT_URL = "http://127.0.0.1:8081/v1/chat/completions"
TIMEOUT = float(os.environ.get("MANDOS_LLM_TIMEOUT", "45"))


def endpoint() -> str:
    return os.environ.get("MANDOS_LLM_URL", DEFAULT_URL)


def build_request(messages: list[dict], max_tokens: int = 500,
                  temperature: float = 0.0,
                  grammar: str | None = None) -> tuple[str, dict, dict]:
    """(url, headers, payload). Pure: no I/O, no network. This is what the tests pin."""
    key = os.environ.get("MANDOS_LLM_KEY", "").strip()
    model = os.environ.get("MANDOS_LLM_MODEL", "local")
    payload: dict = {"model": model, "messages": messages,
                     "max_tokens": max_tokens, "temperature": temperature}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        # The remote equivalent of chat_template_kwargs: a reasoning model otherwise spends the
        # whole budget thinking and returns content="" (measured 2026-10-21: 220-2,203 reasoning
        # tokens, finish_reason="length", empty content — on every budget up to 2,000).
        payload["reasoning"] = {"enabled": False}
        # `grammar` is a llama.cpp extension. A hosted API rejects unknown fields, so it is
        # dropped here deliberately — the caller keeps its post-hoc citation check for this path.
    else:
        # llama-server only: keeps a thinking model from spending the budget on reasoning.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if grammar:
            payload["grammar"] = grammar
    return endpoint(), headers, payload


def complete(messages: list[dict], max_tokens: int = 500,
             temperature: float = 0.0, grammar: str | None = None) -> str:
    """The model's text, or "" on any failure. Never raises: absence is not an error.

    An outage must never look like a decision — callers that care set their own LAST_ERROR
    (see research.plan). This function only guarantees it does not lie about having text.
    """
    import urllib.error
    import urllib.request

    url, headers, payload = build_request(messages, max_tokens, temperature, grammar)
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers=headers)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            out = json.load(r)
        return (out["choices"][0]["message"].get("content") or "").strip()
    except Exception:                                  # noqa: BLE001 — optional layer
        return ""


def available() -> bool:
    """One cheap question: does anything answer at the configured endpoint?

    Not max_tokens=1: a reasoning model emits no `content` at all until its reasoning budget
    is spent, so a 1-token probe reports a healthy endpoint as dead (measured 2026-10-21).
    """
    return bool(complete([{"role": "user", "content": "ok"}], max_tokens=32))
