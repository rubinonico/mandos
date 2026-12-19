"""Answer — a question in, a grounded answer out, or an honest refusal.

THE GAP THIS CLOSES
-------------------
Everything so far returns PASSAGES. The practitioner still has to read 12 chunks and decide.
The "in my mind" version is one more step: an answer, every sentence carrying the passage it
came from, and a refusal when the passages do not contain one.

WHY THE CITATION CHECK IS MECHANICAL, NOT ASKED FOR
--------------------------------------------------
Telling a model "cite your sources" produces citations that look right. So the contract here
is enforced after generation:

  * passages are handed over NUMBERED [1]..[n]
  * the model must put [n] after a sentence that relies on passage n
  * every marker is checked against the real list — [9] when only 5 passages exist is a
    fabricated citation and is reported as such, never silently dropped
  * an answer with NO citations is not an answer. It becomes a refusal, with the reason.

That is the difference between "the model wrote a citation" and "the citation exists".

MODES
  reasoner="none"   no model call at all: passages only, and it says so
  reasoner="local"  any OpenAI-compatible endpoint (llama.cpp by default)
"""
from __future__ import annotations

import json
import os
import re

from mandos import tools as T

REFUSAL = "NOT IN PASSAGES"

SYSTEM = """You answer questions for a professional who will check every citation.

Rules, all mandatory:
1. Use ONLY the numbered passages given. No outside knowledge, ever.
2. After every sentence that relies on a passage, put its number in square brackets: [2].
   A sentence may carry several: [1][3].
3. Quote exact figures, percentages and section numbers as the passages state them.
4. If the passages do not answer the question, reply with exactly:
NOT IN PASSAGES — <one short line saying what is missing>
5. Never cite a number that is not in the list. Never guess."""


def _passages(question: str, domain: str, k: int, as_of: str | None) -> list[dict]:
    res = T.search(question, k=k, domain=domain, as_of=as_of)
    return [p for p in (res.get("passages") or []) if (p.get("text") or "").strip()]


def _block(passages: list[dict]) -> str:
    lines = []
    for i, p in enumerate(passages, 1):
        head = p.get("handle") or p.get("path")
        cur = p.get("currency")
        cur_s = f" | currency: {cur}" if isinstance(cur, str) and cur else ""
        lines.append(f"[{i}] {head}{cur_s}\n{(p.get('text') or '').strip()[:1800]}")
    return "\n\n".join(lines)


def _call(messages: list[dict], max_tokens: int = 500,
          grammar: str | None = None) -> str:
    from mandos import llm
    return llm.complete(messages, max_tokens, grammar=grammar)


def _check(text: str, n: int) -> dict:
    """Which passages were cited, and were any of them invented?"""
    marks = [int(m) for m in re.findall(r"\[(\d{1,3})\]", text)]
    valid = sorted({m for m in marks if 1 <= m <= n})
    invented = sorted({m for m in marks if m < 1 or m > n})
    return {"cited": valid, "invented": invented, "count": len(marks)}


def answer(question: str, domain: str = "default", k: int = 8,
           as_of: str | None = None, reasoner: str = "local",
           constrained: bool = True) -> dict:
    """-> {ok, outcome: answered|refused|passages_only|error, answer, citations, ...}"""
    passages = _passages(question, domain, k, as_of)
    base = {"question": question, "domain": domain, "reasoner": reasoner,
            "passage_count": len(passages), "constrained": None}
    if not passages:
        return {**base, "ok": False, "outcome": "refused",
                "answer": None, "reason": "no passages retrieved for this question",
                "citations": []}
    if reasoner == "none":
        return {**base, "ok": True, "outcome": "passages_only", "answer": None,
                "reason": "reasoner=none: passages returned, nothing synthesised",
                "passages": passages}

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"PASSAGES:\n{_block(passages)}\n\nQUESTION: {question}"}]
    # CONSTRAINED CITATION (2026-10-28). The post-hoc check below catches an invented marker;
    # it does not prevent one. A grammar over the real passage handles makes [9]-with-8-passages
    # ungrammatical, so the fabricated citation cannot be generated at all. Measured reason to
    # trust the lever: the same local model followed a free-form format instruction 13% of the
    # time and a grammar-forced one 57% of the time.
    # Form is guaranteed here; TRUTH is not — [2] can still be the wrong passage, which is what
    # the check and the anchors are for. Falls back to free form once if the endpoint ignores
    # `grammar` (a hosted API rejects the field, see mandos/llm.py).
    gram = None
    stage1_refused = False
    if constrained:
        try:
            from mandos.citations import DECIDE_GRAMMAR, grammar as _grammar
            # Stage 1: one token of judgment, no prose allowed. Separate from the answer
            # grammar because a refusal alternative inside it made the model refuse 8/8
            # questions that free form answered 2/8 (measured 2026-10-28, n=8).
            verdict_txt = _call(
                messages + [{"role": "user", "content":
                             "Can these passages answer the question? Reply ANSWER or REFUSE."}],
                max_tokens=4, grammar=DECIDE_GRAMMAR)
            if verdict_txt.strip().upper().startswith("REFUSE"):
                stage1_refused = True
            else:
                gram = _grammar(len(passages))
        except Exception:                              # noqa: BLE001 — optional layer
            gram = None
    if stage1_refused:
        return {**base, "ok": True, "outcome": "refused", "answer": None,
                "reason": "the model judged the passages insufficient (constrained decide)",
                "citations": [], "constrained": True, "passages": passages}
    text = _call(messages, grammar=gram) if gram else _call(messages)
    constrained_used = bool(gram and text)
    if gram and not text:                              # endpoint ignored the grammar → free form
        text = _call(messages)
    base["constrained"] = constrained_used
    if not text:
        # llm.complete never raises — empty means the endpoint produced nothing. Report it as
        # an outage, never as the model deciding the passages are insufficient.
        return {**base, "ok": False, "outcome": "error", "answer": None,
                "reason": "model returned nothing (endpoint down, timed out, or empty reply)",
                "citations": [], "passages": passages}

    check = _check(text, len(passages))
    if text.upper().startswith(REFUSAL):
        return {**base, "ok": True, "outcome": "refused", "answer": text,
                "reason": "model judged the passages insufficient",
                "citations": [], "passages": passages}
    if not check["cited"]:
        # an uncited answer is not an answer — this is the rule, not a suggestion
        return {**base, "ok": True, "outcome": "refused", "answer": text,
                "reason": "answer carried no valid citation; treated as unsupported",
                "citations": [], "unverified_citations": check["invented"],
                "passages": passages}

    cites = [{"n": n, "handle": passages[n - 1].get("handle"),
              "path": passages[n - 1].get("path"),
              "tier": passages[n - 1].get("tier"),
              "currency": passages[n - 1].get("currency")}
             for n in check["cited"]]
    result = {**base, "ok": True, "outcome": "answered", "answer": text,
              "citations": cites, "invented_citations": check["invented"],
              "grounded": not check["invented"], "passages": passages}
    # A cited sentence can still be superseded by its own section (see mandos.amendments).
    try:
        from mandos.amendments import annotate
        from mandos.playbook import domain_db
        result = annotate(result, domain_db(domain))
    except Exception:                                  # noqa: BLE001 — never fail an answer
        pass
    return result


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "what is the child tax credit"
    out = answer(q, reasoner=os.environ.get("MANDOS_REASONER", "local"))
    print(json.dumps({k: v for k, v in out.items() if k != "passages"}, indent=1))
