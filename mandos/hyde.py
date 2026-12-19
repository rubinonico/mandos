"""HyDE — search with the passage the corpus WOULD contain, not with the question.

WHY (measured 2026-10-18, holdout_v3 at section level):

    question embedding   top-3 13/20 (65%)   top-12 16/20 (80%)
    hypothetical only    top-3 16/20 (80%)   top-12 19/20 (95%)
    average of both      top-3 14/20 (70%)   top-12 19/20 (95%)

The average is WORSE than the hypothetical alone, which is the whole argument: the question
carries the asker's vocabulary, and mixing it back in partially undoes the fix. (Gao et al.
2022, "Precise Zero-Shot Dense Retrieval without Relevance Labels".)

Design notes:

* **Model-assisted, so OFF by default in the library.** `MANDOS_HYDE=1` enables it. The
  acceptance suite is meant to run with no model; HyDE would make its criteria
  model-dependent and slow. The CLI and the web UI turn it on when an endpoint answers.
* **Cached by question hash.** A hypothetical costs ~3-5 s on the local 26B. A repeated
  question must not pay it twice; the cache is a small JSON file keyed by sha1.
* **Degrades to the question.** No endpoint, no model, timeout, empty answer -> the caller
  falls back to embedding the question, so retrieval never breaks.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "hyde_cache.json"
ENDPOINT = os.environ.get("MANDOS_LLM_URL", "http://127.0.0.1:8081/v1/chat/completions")
TIMEOUT = float(os.environ.get("MANDOS_HYDE_TIMEOUT", "45"))

PROMPTS = {
    # One prompt per domain pack. A pack that ships its own prompt overrides
    # this; the default works for any prose corpus.
    "default": """Write the passage from the reference document that would answer this
question, in the document's own formal vocabulary — not the asker's phrasing. Do not
explain. Do not cite section numbers. Just the text of the passage, 60-110 words.

Question: {q}
Passage text:""",
}

# Backward-compatible alias for the default prompt.
PROMPT = PROMPTS["default"]

CACHE_MAX = 2000
_cache_lock = threading.Lock()

_mem: dict[str, str] = {}
_up: bool | None = None


def enabled() -> bool:
    return os.environ.get("MANDOS_HYDE", "0") == "1"


def endpoint_up(force: bool = False) -> bool:
    """One cheap check, cached for the process. Never raises."""
    global _up
    if _up is not None and not force:
        return _up
    base = ENDPOINT.split("/v1/")[0]
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=3):
            _up = True
    except Exception:                                  # noqa: BLE001
        _up = False
    return _up


def _key(q: str, domain: str | None = None) -> str:
    raw = f"{domain or ''}|{q.strip().lower()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_cache() -> dict:
    try:
        if CACHE.is_file():
            return json.loads(CACHE.read_text(encoding="utf-8"))
    except Exception:                                  # noqa: BLE001
        pass
    return {}


def _save_cache(cache: dict) -> None:
    """Thread-safe write via tempfile + os.replace, capped at CACHE_MAX entries."""
    if len(cache) > CACHE_MAX:
        keys = list(cache.keys())
        drop = len(keys) - CACHE_MAX
        for k in keys[:drop]:
            del cache[k]
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=CACHE.parent, suffix=".tmp")
        try:
            os.write(fd, json.dumps(cache, indent=0).encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp, str(CACHE))
    except Exception:                                  # noqa: BLE001
        try:
            os.unlink(tmp)
        except Exception:                              # noqa: BLE001
            pass


def hypothetical(question: str, domain: str | None = None, max_tokens: int = 320) -> str:
    """The hypothetical provision, or "" on any failure (caller falls back)."""
    if not question.strip():
        return ""
    k = _key(question, domain)
    if k in _mem:
        return _mem[k]
    cache = _load_cache()
    if k in cache:
        _mem[k] = cache[k]
        return cache[k]
    prompt = PROMPTS.get(domain, PROMPTS["default"])
    from mandos import llm
    # 220 is enough because llm.build_request disables reasoning on a remote endpoint; without
    # that flag this model spent 220-2,203 tokens thinking and returned content="" (2026-10-21).
    text = llm.complete([{"role": "user", "content": prompt.format(q=question)}],
                        max_tokens=220)
    text = re.sub(r"\s+", " ", text)
    if len(text) < 40:
        return ""
    _mem[k] = text
    cache[k] = text
    with _cache_lock:
        _save_cache(cache)
    return text
