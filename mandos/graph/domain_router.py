"""
domain_router.py — Mandos domain routing classifier (B03).

Takes a natural-language question, classifies it into a domain,
and returns which library to search plus which adapter/ontology to use.

Spec source: wayfinder/tickets/008-question-battery.md
Build plan: wayfinder/BUILD.md (B03)

API (imported by B09):
    route(question: str, llm_classifier: callable = None) -> dict
    route_many(questions: list[str], llm_classifier: callable = None) -> list[dict]

Layers (in order, from ticket 008):
    1. Deterministic regex pass (module-level declarative table)
    2. LLM fallback (injected callable; default POSTs to local llama.cpp)
    3. Default: domain='general', library='vault', no graph adapter
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Declarative regex table (auditable, named patterns)
# ──────────────────────────────────────────────────────────────────────────────

# Each entry is a (domain, library, adapter_config, regex, pattern_name, flag)
# Patterns are ordered by priority; first match wins.

@dataclass
class DomainPattern:
    """A single declarative routing pattern."""
    domain: str
    library: str
    adapter_config: dict
    pattern: re.Pattern
    name: str
    """Human-readable name for audit trail."""
    min_confidence: float = 1.0
    """Deterministic matches always get confidence 1.0."""


# Adapter configs (shared by patterns and LLM fallback)
# Adapter configs come from the active domain pack (routing.yaml), never from
# this file. A pack that declares no adapter gets the general one.
ADAPTER_GENERAL = {
    "adapter": None,
    "identity_resolver": None,
    "ontology": [],
}


def _load_patterns() -> list:
    """Load the deterministic regex table from the configured domain pack.

    Patterns live in <pack>/routing.yaml, so adding a domain is a YAML edit and
    not a code change. With no pack configured the table is empty and every
    question falls through to the LLM gate (off by default) or to the
    configured default library.
    """
    try:
        import yaml
    except ImportError:
        return []
    from pathlib import Path as _Path
    try:
        from mandos.paths import get as _pget
        target = _pget("domain_pack")
    except Exception:
        target = ""
    if not target:
        return []
    base = _Path(target)
    files = [base] if base.is_file() else sorted(base.glob("*/routing.yaml"))
    out: list = []
    for f in files:
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        domain = data.get("domain") or "general"
        library = data.get("library") or "default"
        adapter = data.get("adapter_config") or ADAPTER_GENERAL
        for row in sorted(data.get("patterns") or [], key=lambda r: r.get("priority", 100)):
            try:
                rx = re.compile(row["pattern"])
            except Exception:
                continue
            out.append(DomainPattern(
                domain=domain, library=library, adapter_config=adapter,
                pattern=rx, name=row.get("name", "unnamed"),
            ))
    return out


_PATTERNS = _load_patterns()
def _match_deterministic(question: str) -> Optional[dict]:
    """Run all deterministic patterns in priority order. Return first match.

    Returns results dict or None if no pattern fired.
    """
    for dp in _PATTERNS:
        m = dp.pattern.search(question)
        if m:
            return {
                "domain": dp.domain,
                "library": dp.library,
                "adapter_config": dp.adapter_config,
                "confidence": dp.min_confidence,
                "method": "deterministic",
                "matched_pattern": m.group(0),
                "reason": f"Matched deterministic pattern '{dp.name}' "
                          f"via '{m.group(0)[:80]}'",
            }
    return None


# ──────────────────────────────────────────────────────────────────────────────
# 2. LLM fallback
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_LLM_URL = "http://localhost:8081/v1/chat/completions"
_DEFAULT_LLM_TIMEOUT = 30  # seconds

# Gate for the live LLM fallback. DEFAULT OFF: route() never touches the network
# unless the operator opts in with MANDOS_LLM_ROUTER=1. Two reasons:
#   1. The GPU (RTX 5060 Ti) is shared with gaming — an unclassified question
#      must not silently start a GPU inference job.
#   2. Measured 2026-10-06: a live POST to :8081 returns a non-JSON body, so
#      resp.json() raises JSONDecodeError and the fallback always degrades to
#      'general'. The path is written but UNVERIFIED against the real endpoint.
_LLM_ROUTER_ENABLED = os.environ.get(
    "MANDOS_LLM_ROUTER", "").strip().lower() in ("1", "true", "yes", "on")

# Confidence threshold — below this, fall through to general.
CONFIDENCE_THRESHOLD = 0.6


def _build_llm_prompt(question: str) -> str:
    """Build a strict JSON-output instruction for the LLM classifier.

    The domain list comes from the configured pack, not from this file: an
    install with one pack has one domain, and a hardcoded list would ask the
    model to choose between domains that do not exist here.
    """
    try:
        from mandos.paths import get as _pget
        domain = _pget("domain") or "default"
    except Exception:
        domain = "default"
    return (
        "You are a domain classifier for a knowledge system. "
        f"Classify the following question into exactly one of these domains: "
        f"{domain}, general.\n\n"
        "Rules:\n"
        f"- {domain}: the subject matter of the corpus this install was built on\n"
        "- general: anything else — plain questions, greetings, time, weather, etc.\n\n"
        "Respond ONLY with a JSON object with these keys:\n"
        f'  {{"domain": "{domain}|general", '
        '"confidence": <float 0.0-1.0>, '
        '"reason": "<brief explanation>"}\n\n'
        "Do NOT include markdown fences, commentary, or extra text. "
        "Just the JSON object.\n\n"
        f"Question: {question}"
    )


def _default_llm_classifier(question: str) -> Optional[dict]:
    """POST to local llama.cpp server at port 8081 for LLM classification.

    KNOWN-UNVERIFIED: This function is written but deliberately NOT exercised
    in this ticket. The GPU (RTX 5060 Ti) is shared with gaming and the live
    endpoint was not invoked. Tested via STUB callable only.
    """
    import requests as _requests

    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are a precise domain classifier. "
                                          "Output only valid JSON."},
            {"role": "user", "content": _build_llm_prompt(question)},
        ],
        "temperature": 0.1,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
    }

    try:
        resp = _requests.post(
            _DEFAULT_LLM_URL,
            json=payload,
            timeout=_DEFAULT_LLM_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        parsed = json.loads(content)
        domain = parsed.get("domain", "general")
        confidence = float(parsed.get("confidence", 0.0))
        reason = parsed.get("reason", "LLM classification")
        return {
            "domain": domain or "default",
            "confidence": max(0.0, min(1.0, confidence)),
            "reason": reason,
        }
    except Exception as exc:
        logger.warning("LLM classifier failed: %s", exc)
        return None


def _apply_llm_fallback(
    question: str,
    llm_classifier: Optional[Callable[[str], Optional[dict]]] = None,
) -> dict:
    """Run LLM classifier, check confidence threshold, fall through to general.

    The live endpoint is OFF unless MANDOS_LLM_ROUTER=1 (see _LLM_ROUTER_ENABLED).
    With it off, an unmatched question resolves to 'general' with no network call,
    so route() is deterministic and offline by default.
    """
    if llm_classifier is not None:
        classifier = llm_classifier          # injected (tests, custom backends)
    elif _LLM_ROUTER_ENABLED:
        classifier = _default_llm_classifier
    else:
        return {
            "domain": "general",
            "library": "vault",
            "adapter_config": ADAPTER_GENERAL,
            "confidence": 0.0,
            "method": "default",
            "matched_pattern": None,
            "reason": "no deterministic match; LLM fallback disabled "
                      "(set MANDOS_LLM_ROUTER=1 to enable)",
        }

    try:
        result = classifier(question)
    except Exception as exc:
        logger.warning("LLM classifier raised: %s", exc)
        result = None

    if result is None or result.get("confidence", 0.0) < CONFIDENCE_THRESHOLD:
        return {
            "domain": "general",
            "library": "vault",
            "adapter_config": ADAPTER_GENERAL,
            "confidence": result.get("confidence", 0.0) if result else 0.0,
            "method": "default",
            "matched_pattern": None,
            "reason": "LLM confidence below threshold or call failed; "
                      "defaulted to general",
        }

    domain = result.get("domain", "general")
    lib, cfg = _domain_to_library_and_adapter(domain)
    return {
        "domain": domain,
        "library": lib,
        "adapter_config": cfg,
        "confidence": result.get("confidence", 0.0),
        "method": "llm",
        "matched_pattern": None,
        "reason": result.get("reason", "LLM classification"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 3. Mapping helpers
# ──────────────────────────────────────────────────────────────────────────────

def _domain_to_library_and_adapter(domain: str):
    """Map a validated domain string to (library, adapter_config).

    Every domain resolves to the one library this install is configured with.
    Domains exist to select a pack's patterns and adapter, not to switch
    databases.
    """
    try:
        from mandos.paths import LIBRARY as _LIB
        lib = _LIB()
    except Exception:
        lib = "default"
    return (lib, ADAPTER_GENERAL)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Public API
# ──────────────────────────────────────────────────────────────────────────────

def route(
    question: str,
    llm_classifier: Optional[Callable[[str], Optional[dict]]] = None,
) -> dict:
    """Classify a question into a domain and return routing instructions.

    llm_classifier is an injected fn(question) -> Optional[dict] whose dict may
    carry domain, confidence and reason; when None, _default_llm_classifier is
    used (POSTs to local llama.cpp at port 8081).

    Returns:
        dict with keys:
            domain (str): the pack's declared domain, or 'default'
            library (str): The library name this install is configured with
                          (see mandos_domains.json / config.yaml).
            adapter_config (dict): Adapter descriptor.
            confidence (float): 0.0–1.0
            method (str): 'deterministic' | 'llm' | 'default'
            matched_pattern (str | None): The matched text if deterministic.
            reason (str): Human-readable explanation.

    Raises:
        No exceptions escape for any input — empty, None, or garbage strings
        all return a general default.
    """
    # Sanitise: empty/None/garbage => general default
    if not question or not isinstance(question, str) or not question.strip():
        return {
            "domain": "general",
            "library": "vault",
            "adapter_config": ADAPTER_GENERAL,
            "confidence": 0.0,
            "method": "default",
            "matched_pattern": None,
            "reason": "Empty or non-string input defaulted to general",
        }

    # Layer 1: Deterministic regex
    deterministic = _match_deterministic(question)
    if deterministic is not None:
        return deterministic

    # Layer 2: LLM fallback
    return _apply_llm_fallback(question, llm_classifier)


def route_many(
    questions: list[str],
    llm_classifier: Optional[Callable[[str], Optional[dict]]] = None,
) -> list[dict]:
    """Classify multiple questions. Wraps route() in a list comprehension.

    Args:
        questions: List of question strings.
        llm_classifier: Same as route().

    Returns:
        List of result dicts parallel to input list.
    """
    return [route(q, llm_classifier) for q in questions]
