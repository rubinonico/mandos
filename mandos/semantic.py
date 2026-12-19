"""Semantic section recall — the vocabulary bridge BM25 cannot cross.

WHY THIS EXISTS (measured 2026-10-18)
-------------------------------------
Tax retrieval was BM25-only. Two frozen holdouts showed ~82% of its misses were
vocabulary gaps, not ranking errors: a practitioner asks "how do I depreciate a
machine used in my business", and § 168's text says "accelerated cost recovery
system". No amount of BM25 tuning bridges that; hand-authored concept aliases do, one
topic at a time.

Section-level embeddings bridge it generally. On `.scratch/holdout_v2.json` — a set
nobody tuned — collapsing chunks to sections and fusing BM25 with bge-small recall by
reciprocal rank moved:

    top-3   45% (BM25)  ->  65% (semantic)  ->  70% (hybrid)
    top-12  70% (BM25)  ->  90% (semantic)  ->  95% (hybrid)

Design notes that matter:

* **Section granularity, not chunk.** 8,155 sections embed in ~171 s on CPU; 25,443
  chunks took >38 min and were abandoned. A citation engine routes a question to a
  section and then returns that section's passage anyway.
* **Optional and offline.** `sentence_transformers` is imported lazily. If the package
  or the cache is missing, every function here returns empty and retrieval falls back
  to BM25 with no error — a client install without the extra must still work.
* **Cache is a file, not a service.** `.scratch/section_emb.npz` holds the keys and the
  matrix; rebuild with `python -m mandos.semantic --build`.
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The embedding model is a CONFIG VALUE, not a constant: the cache is keyed by model so
# two models can coexist and be A/B'd on the same holdout without rebuilding each other.
import os as _os
MODEL = _os.environ.get("MANDOS_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
_SLUG = MODEL.rsplit("/", 1)[-1]
CACHE = ROOT / "data" / f"section_emb_{_SLUG}.npz"
MAX_SECTION_CHARS = 420

_model = None
_cache: tuple[list[str], np.ndarray] | None = None
_load_failed = False


def section_key(path: str) -> str:
    return re.sub(r"_chunk\d+$", "", path or "")


def _clean_lines(body: str) -> list[str]:
    """Drop the indexer preamble (title tokens x3 + path tokens) from a chunk."""
    out: list[str] = []
    for ln in (body or "").split("\n"):
        toks = ln.split()
        repeated = len(toks) >= 3 and len(set(t.lower() for t in toks)) <= max(1, len(toks) // 3)
        if not out and (repeated or (toks and toks[0].lower().startswith("docs"))):
            continue
        out.append(ln)
    return out


def build_cache(db_path: Path | str, out: Path = CACHE, verbose: bool = True) -> int:
    """Embed one representative text per SECTION and save (keys, matrix)."""
    from sentence_transformers import SentenceTransformer

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT d.path, f.body FROM fts f JOIN docs d ON d.rowid = f.rowid").fetchall()
    conn.close()

    texts: dict[str, str] = {}
    for path, body in rows:
        k = section_key(path)
        if k in texts:
            continue
        lines = _clean_lines(body)
        title = ""
        for ln in lines[:6]:
            s = ln.strip().lstrip("#").strip()
            if "—" in s:
                title = s.split("—", 1)[1].strip()
                break
        if not title:
            title = (lines[0].strip().lstrip("#").strip() if lines else k.rsplit("/", 1)[-1])[:120]
        opening = " ".join(ln.strip() for ln in lines[1:4])[:260]
        texts[k] = (title + ". " + opening).strip()[:MAX_SECTION_CHARS]

    keys = list(texts)
    m = SentenceTransformer(MODEL, device="cpu")
    m.max_seq_length = 128
    vecs = m.encode([texts[k] for k in keys], batch_size=128, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, keys=np.array(keys, dtype=object), vecs=vecs.astype(np.float32))
    if verbose:
        print(f"semantic cache: {len(keys)} sections -> {out}")
    return len(keys)


def _load() -> tuple[list[str], np.ndarray] | None:
    """(keys, matrix) or None. Never raises: absence means 'no semantic layer'."""
    global _cache, _load_failed
    if _cache is not None or _load_failed:
        return _cache
    try:
        if not CACHE.is_file():
            _load_failed = True
            return None
        z = np.load(CACHE, allow_pickle=True)
        _cache = (list(z["keys"]), z["vecs"])
    except Exception:                                  # noqa: BLE001 — optional layer
        _load_failed = True
        return None
    return _cache


def _encoder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL, device="cpu")
        _model.max_seq_length = 128
    return _model


def available() -> bool:
    return _load() is not None


def section_scores(query: str, top: int = 50, domain: str | None = None) -> list[tuple[str, float]]:
    """Top-N (section_key, cosine) for a question. Empty if the layer is unavailable.

    HYDE (2026-10-18): when `MANDOS_HYDE=1` and a model endpoint answers, the query is
    embedded as a HYPOTHETICAL PROVISION rather than as the question. Measured on
    holdout_v3 at section level: question 65% top-3 / 80% top-12 -> hypothetical
    80% / 95%. Averaging the two was worse (70%), because the question vector carries
    the asker's vocabulary back in. Falls back to the question on any failure.
    """
    loaded = _load()
    if not loaded:
        return []
    keys, vecs = loaded
    text = query
    try:
        from mandos import hyde as _hyde
        if _hyde.enabled():
            d = domain
            if d is None:
                try:
                    from mandos.playbook import current_domain as _cd  # noqa: F811
                    d = _cd
                except Exception:                                # noqa: BLE001
                    d = None
            h = _hyde.hypothetical(query, domain=d)
            if h:
                text = h
    except Exception:                                  # noqa: BLE001 — optional layer
        text = query
    try:
        qv = _encoder().encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    except Exception:                                  # noqa: BLE001
        return []
    sims = vecs @ qv
    top = min(top, len(keys))
    idx = np.argpartition(-sims, top - 1)[:top]
    idx = idx[np.argsort(-sims[idx])]
    return [(keys[i], float(sims[i])) for i in idx]


def first_chunk_paths(conn: sqlite3.Connection, sections: list[str]) -> dict[str, str]:
    """section key -> its first chunk path (chunk0 preferred)."""
    out: dict[str, str] = {}
    if not sections:
        return out
    for k in sections:
        row = conn.execute(
            "SELECT path FROM docs WHERE path LIKE ? ORDER BY path LIMIT 1", (k + "%",)).fetchone()
        if row:
            out[k] = row[0]
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mandos.semantic")
    ap.add_argument("--build", action="store_true", help="build the section embedding cache")
    from mandos.paths import BM25_DB
    ap.add_argument("--db", default=str(BM25_DB()))
    ap.add_argument("--query", help="show the top sections for a question")
    a = ap.parse_args(argv)
    if a.build:
        n = build_cache(a.db)
        print(f"done: {n} sections")
    if a.query:
        for k, s in section_scores(a.query, top=5):
            print(f"  {s:.3f}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
