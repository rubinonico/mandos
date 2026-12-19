"""Qualifiers — the sentence in the same provision that limits the sentence you returned.

THE DEFECT THIS EXISTS FOR
    Ask a question whose answer is § 162(a) and the engine returns § 162(a), cited, with
    currency=current. Three chunks later the same section says "except as provided in
    subsection (h)". Nothing in the old pipeline ever read it. The reader gets a citation
    that is true and an answer that is wrong — the exact failure mode this product claims
    to be immune to.

WHY THIS IS NOT A TAX FIX
    Every corpus of rules has the shape:
        statutes      "except as provided in subsection (c)", "shall not apply to"
        regulations   "unless the taxpayer elects under", "other than as provided in"
        contracts     "notwithstanding Section 4", "subject to Section 9"
        policies      "this does not apply where"
    Nothing here knows what a statute is.

THE RULE
    Report, never resolve. The qualifier is attached to the passage with its own chunk and
    its own anchor, so the professional sees both and decides. The engine has no facts.

ATTACHED TO PASSAGES, NOT TO ANSWER TEXT — the default reasoner is `none`, so there is no
answer string to annotate. Passage-level works in every mode.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

# Every pattern is anchored on language that appears verbatim in the source text.
_PATTERNS = [
    re.compile(r"except\s+(?:as\s+provided|as\s+otherwise\s+provided|to\s+the\s+extent)", re.I),
    re.compile(r"(?:shall|does)\s+not\s+apply\s+to", re.I),
    re.compile(r"other\s+than\s+as\s+provided", re.I),
    re.compile(r"unless\s+the\s+taxpayer\s+(?:elects|consents)", re.I),
    re.compile(r"notwithstanding\s+(?:subsection|paragraph|section)", re.I),
    re.compile(r"subject\s+to\s+(?:subsection|section)\s+\d", re.I),
]
SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")


def section_key(path: str) -> str:
    return re.sub(r"_chunk\d+$", "", path or "")


def _sentences(body: str) -> list[str]:
    flat = " ".join((body or "").split())
    return [s.strip() for s in SENTENCE_SPLIT.split(flat) if s.strip()]


def qualifiers(conn: sqlite3.Connection | Path | str, section: str,
               limit: int = 6) -> list[dict]:
    """Every qualifying sentence inside one section, with the chunk that states it."""
    own = not isinstance(conn, (sqlite3.Connection,))
    c = sqlite3.connect(str(conn)) if own else conn
    try:
        rows = c.execute(
            "SELECT d.path, f.body FROM fts f JOIN docs d ON d.rowid = f.rowid "
            "WHERE d.path LIKE ? ORDER BY d.path", (section + "%",)).fetchall()
    finally:
        if own:
            c.close()
    out: list[dict] = []
    for path, body in rows:
        for s in _sentences(body):
            if any(p.search(s) for p in _PATTERNS):
                # The chunk path doubles as the anchor source: playbook already renders
                # through the same convention, so no second anchor scheme is invented here.
                out.append({"kind": "qualifier", "chunk": path, "sentence": s[:400]})
                if len(out) >= limit:
                    return out
    return out


def annotate(result: dict, db: sqlite3.Connection | Path | str) -> dict:
    """Attach qualifiers to every passage. Nothing found -> the result is unchanged."""
    passages = result.get("passages") or []
    if not passages:
        return result
    hit = False
    for p in passages:
        sec = section_key(p.get("path") or "")
        if not sec:
            continue
        found = qualifiers(db, sec)
        if found:
            p["qualifiers"] = found
            hit = True
    if hit:
        result["qualifiers_found"] = True
        result["qualifier_note"] = (
            "The same provision contains language that limits or excepts this text. It is "
            "attached with its own chunk; deciding which applies is a judgment about facts "
            "and dates the engine does not have.")
    return result
