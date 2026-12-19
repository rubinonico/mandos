"""Title index — the corpus's own section headings as a candidate source.

WHY THIS EXISTS
---------------
`tax_index.db` stores 25,443 chunks whose `title` column is a sanitized identifier
("irc 61"), never the heading a human or a statute uses ("Gross income defined"). So the
one vocabulary bridge the corpus already contains — 7,509 official section titles in
`data/section_titles.json` — was invisible to retrieval. Measured 2026-10-28: those titles
recall the answering section at 46% in the top 10, and every one of the 94 holdout
questions that has any title at all is inside the top 200.

This module is a plain BM25 over those titles. No model, no embeddings, no GPU. It returns
SECTION IDENTIFIERS in the same shape `playbook.named_sections()` returns, so the caller can
hand them to `_fetch_named_sections` and inject them like a named section.

WHY NOT PUT THEM IN THE FTS TABLE
---------------------------------
The FTS index is the frozen measurement surface (`A1`: 25,443 chunks, fixed tier histogram).
Rebuilding it to add a title column changes every number at once and makes the diff
uninterpretable. This is additive: it can only add candidates, marked, never remove one.

AIR-GAP: reads one JSON file. Imports urllib nowhere.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = ROOT / "data" / "section_titles.json"

STOP = set("""a an the of to in for on by or as at be is are from with under this that
such other certain general special rules rule provisions provision""".split())

_CACHE: dict[str, tuple[list[str], list[list[str]], Counter, float, Counter]] = {}


def _tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        out.append(w)          # no stemming: the caller's BM25 is porter-stemmed, titles are not
    return out


def ident_of(path: str) -> str:
    """'docs/irc/sec61.txt' -> '61';  'docs/cfr/part1/sec1.166-1.txt' -> '1.166-1'."""
    base = Path(path).stem
    return base[3:] if base.startswith("sec") else base


def _load(json_path: Path | None = None):
    p = json_path or Path(os.environ.get("MANDOS_TITLES_JSON", DEFAULT_JSON))
    key = str(p)
    if key in _CACHE:
        return _CACHE[key]
    if not p.exists():
        _CACHE[key] = ([], [], Counter(), 1.0, Counter())
        return _CACHE[key]
    raw = json.loads(p.read_text(encoding="utf-8"))
    idents, docs = [], []
    for path, title in raw.items():
        title = (title or "").strip()
        if len(title) < 4:
            continue
        if not (path.startswith("docs/irc/") or path.startswith("docs/cfr/")):
            continue
        toks = _tokens(title)
        if not toks:
            continue
        idents.append(ident_of(path))
        docs.append(toks)
    df: Counter = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    avg = sum(len(d) for d in docs) / max(1, len(docs))
    tfs = [Counter(d) for d in docs]
    _CACHE[key] = (idents, docs, df, avg, tfs)
    return _CACHE[key]


def declared_json(domain: str | None) -> Path | None:
    """The title file a domain's pack declares, or None.

    A pack opts in with a `titles:` key in its own corpus.yaml. Without it a domain has no
    title index — which is the point: the tax headings must never be searched on behalf of a
    canon query. Measured 2026-10-29: `search(..., domain='canon')` was running the tax title
    BM25 and fetching its idents against the canon index on every call. It found nothing that
    time only because the two corpora name their documents differently; that is luck, not a
    boundary.
    """
    if not domain:
        return None
    cfg = ROOT / "domain_packs" / domain / "corpus.yaml"
    if not cfg.exists():
        return None
    try:
        for line in cfg.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("titles:"):
                val = s.split(":", 1)[1].strip().strip('"').strip("'")
                if not val:
                    return None
                p = Path(val)
                return p if p.is_absolute() else (ROOT / p)
    except Exception:                                  # noqa: BLE001
        return None
    return None


def match(query: str, limit: int = 3, min_ratio: float = 0.55,
          json_path: Path | None = None, domain: str | None = None) -> list[str]:
    """Section identifiers whose TITLE best matches the query, best first.

    `min_ratio` keeps only candidates scoring within that fraction of the best match, so a
    question that matches nothing strongly injects nothing rather than one arbitrary title.
    """
    if json_path is None and domain is not None:
        json_path = declared_json(domain)
        if json_path is None:
            return []                                  # this domain has no title index
    idents, docs, df, avg, tfs = _load(json_path)
    if not idents:
        return []
    q = _tokens(query)
    if not q:
        return []
    n = len(docs)
    k1, b = 1.2, 0.5
    scored: list[tuple[float, int]] = []
    for i, tf in enumerate(tfs):
        dl = len(docs[i])
        s = 0.0
        for w in q:
            f = tf.get(w)
            if not f:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg))
        if s > 0:
            scored.append((s, i))
    if not scored:
        return []
    scored.sort(reverse=True)
    best = scored[0][0]
    out: list[str] = []
    for s, i in scored:
        if s < best * min_ratio:
            break
        if idents[i] not in out:
            out.append(idents[i])
        if len(out) >= limit:
            break
    return out


def census(json_path: Path | None = None) -> dict:
    idents, docs, df, avg, _ = _load(json_path)
    return {"titles": len(idents), "vocabulary": len(df), "avg_tokens": round(avg, 2)}
