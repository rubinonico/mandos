"""Amendments — the figure the base text states is often not the figure that applies.

THE DEFECT THIS EXISTS FOR (measured 2026-10-20)
-----------------------------------------------
Asked "how much is the child tax credit", the engine retrieved § 24 chunk 0, which says
"...an amount equal to $1,000", answered $1,000, cited it correctly, and reported
currency=current. The same section, one chunk later, says:

    "Subsection (a) shall be applied by substituting '$2,000' for '$1,000'."

So the answer was faithful to a sentence that the same provision supersedes, and every
layer in the system said it was fine. A confident wrong answer with a real citation is the
worst possible output for this product.

WHY THIS IS NOT A TAX FIX
-------------------------
Every corpus of rules has the same shape:
    statutes      "shall be applied by substituting X for Y"
    regulations   "as amended by T.D. 9999"
    contracts     "as amended by Amendment No. 2", "Section 4 is replaced in its entirety"
    policies      "this policy supersedes the 2024 guidance"
Nothing here knows what a statute is. It finds a substitution relation between two strings
in the same document and reports it. Domain packs supply nothing.

THE RULE: report the conflict, never silently pick a side
--------------------------------------------------------
An answer that used the superseded figure is not rewritten — it is ANNOTATED with both
figures and both chunks, so the professional sees the base text, the substitution, and the
citation for each. Deciding which applies is a judgment about dates and facts the engine
does not have.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

# "substituting X for Y" / "substituted X for Y" — quotes are optional and may be curly.
_SUB = re.compile(
    r"substitut(?:ing|ed|es|e)\s+[\"“'‘]?([^\"”'’]{1,60}?)[\"”'’]?\s+for\s+[\"“'‘]?([^\"”'’]{1,60}?)[\"”'’]?(?=[\s.;:)\]\"]|$)",
    re.I)
# "as amended by ...", "is replaced in its entirety", "supersedes ..."
_SUPERSEDE = re.compile(
    r"(as\s+amended\s+by[^.;]{0,80}|is\s+replaced\s+in\s+its\s+entirety[^.;]{0,40}|"
    r"supersedes?\s+[^.;]{0,60})", re.I)


def section_key(path: str) -> str:
    return re.sub(r"_chunk\d+$", "", path or "")


def substitutions(conn: sqlite3.Connection, section: str) -> list[dict]:
    """Every substitution rule inside one section, with the chunk that states it."""
    rows = conn.execute(
        "SELECT d.path, f.body FROM fts f JOIN docs d ON d.rowid = f.rowid "
        "WHERE d.path LIKE ? ORDER BY d.path", (section + "%",)).fetchall()
    out = []
    for path, body in rows:
        flat = " ".join((body or "").split())
        for m in _SUB.finditer(flat):
            new, old = m.group(1).strip(), m.group(2).strip()
            if not new or not old or new.lower() == old.lower():
                continue
            # Only NUMERIC literals are actionable: an answer that says "$1,000" can be
            # checked against "$2,000 for $1,000". Phrases ('section' for 'sections 23 and
            # 25B') also appear in editorial amendment histories and would flag every answer.
            if not (re.search(r"\d", old) and re.search(r"\d", new)):
                continue
            out.append({"kind": "substitution", "new": new, "old": old,
                        "chunk": path,
                        "sentence": flat[max(0, m.start() - 90):m.end() + 60].strip()})
        for m in _SUPERSEDE.finditer(flat):
            out.append({"kind": "supersession", "new": None, "old": None,
                        "chunk": path, "sentence": m.group(0).strip()})
    return out


def conflicts(answer_text: str, passages: list[dict], db: Path) -> list[dict]:
    """Which substitutions does this answer contradict? Empty list = nothing to flag."""
    text = (answer_text or "")
    seen, found = set(), []
    sections = {section_key(p.get("path") or "") for p in passages if p.get("path")}
    if not sections:
        return []
    try:
        conn = sqlite3.connect(str(db))
    except Exception:                                  # noqa: BLE001
        return []
    try:
        for sec in sections:
            for s in substitutions(conn, sec):
                old, new = s.get("old"), s.get("new")
                if not old or not new:
                    continue
                # the answer used the superseded figure and not the current one
                hit_old = re.search(rf"(?<![\w$]){re.escape(old)}(?![\w])", text) is not None
                hit_new = re.search(rf"(?<![\w$]){re.escape(new)}(?![\w])", text) is not None
                if hit_old and not hit_new:
                    key = (sec, old, new)
                    if key in seen:
                        continue
                    seen.add(key)
                    found.append({**s, "section": sec})
    finally:
        conn.close()
    return found


def annotate(result: dict, db: Path) -> dict:
    """Attach amendment conflicts to an answer result. No conflicts -> unchanged."""
    if result.get("outcome") != "answered":
        return result
    conf = conflicts(result.get("answer") or "", result.get("passages") or [], db)
    if not conf:
        return result
    result["outcome"] = "answered_with_amendment_conflict"
    result["amendment_conflicts"] = conf
    result["warning"] = (
        "The answer used a figure that the same provision later substitutes. Both are shown "
        "with their chunks; which applies depends on the date, which this engine does not "
        "decide for you.")
    return result
