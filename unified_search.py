"""
Unified search — 3-tier hybrid retrieval over one corpus.

Tier 1: BM25/FTS5 (exact identifiers, codes, entities)
Tier 2: ChromaDB semantic search (conceptual queries, fallback)
Tier 3: session transcripts, only when explicitly requested

Re-ranks results and returns the top-k with source paths and page spans.

Usage:
  python unified_search.py "some question"
  python unified_search.py --bm25-only "some question"
  python unified_search.py --db path/to/index.db "some question"
"""
import os, sys, re, math, json, time, asyncio
from pathlib import Path
from typing import Optional

import sqlite3

import mandos_cfg as _mcfg
BM25_DB = _mcfg.BM25_DB()
CHROMA_DIR = _mcfg.CHROMA_DIR()

# ── Library ─────────────────────────────────────────────────────────────
# One library per install: the corpus the user pointed Mandos at, indexed into
# index.db. The value is still a LIST of sources so a single install can
# federate several databases if the user configures it; weights encode
# authority, not size. Cross-DB scores are heuristic — each source's top hit is
# normalized to 1.0, so only within-source ordering is trustworthy.
LIBRARY_NAME = _mcfg.LIBRARY()
LIBRARIES = {
    LIBRARY_NAME: [
        (LIBRARY_NAME, BM25_DB, None, 1.0),
    ],
}


def resolve_library(argv=None) -> tuple[str, list]:
    """Resolve which BM25 sources this invocation searches.

    --db PATH   explicit database file, single source
    default     the configured library
    """
    argv = sys.argv if argv is None else argv
    if "--db" in argv:
        i = argv.index("--db")
        if i + 1 < len(argv):
            return "custom", [("custom", Path(argv[i + 1]), None, 1.0)]
    return LIBRARY_NAME, LIBRARIES[LIBRARY_NAME]

# BM25 params (same as indexer)
K1, B = 1.5, 0.75

# Title-column weight for bm25(fts, TITLE_WEIGHT, 1.0). Sourced from the
# indexer so the two can't drift.
try:                                   # optional: read the indexer's own weight
    from bm25_index import TITLE_WEIGHT
except Exception:
    TITLE_WEIGHT = 8.0



_LINK_DENSITY = {}


def _link_density(path: str) -> float:
    """Fraction of non-blank lines in a note that contain a wikilink."""
    if path in _LINK_DENSITY:
        return _LINK_DENSITY[path]
    fp = Path(_mcfg.CORPUS_ROOT()) / path
    ratio = 0.0
    try:
        if fp.exists():
            lines = [l for l in fp.read_text(encoding="utf-8", errors="replace").splitlines()
                     if l.strip()]
            if lines:
                ratio = sum(1 for l in lines if "[[" in l) / len(lines)
    except Exception:
        ratio = 0.0
    _LINK_DENSITY[path] = ratio
    return ratio


def _apply_hub_penalty(result: dict, query: str) -> dict:
    """Down-weight link-dense navigation notes.

    Index hubs (_MOC, README, *Hub, project-registry) link to every project, so
    they match nearly any query and outrank the real target. Demote them unless
    the query actually names the hub.
    """
    stem = Path(result["path"]).stem.lower()
    q_words = set(re.findall(r'\b[a-z]{3,}\b', query.lower()))
    name_words = set(re.findall(r'\b[a-z]{3,}\b', re.sub(r'[-_]', ' ', stem)))
    if q_words & name_words:
        return result  # query names this hub — leave it alone

    ratio = _link_density(result["path"])
    if ratio > 0.5:
        result["score"] = round(result["score"] * 0.35, 4)
        result["_hub_penalized"] = True
    elif ratio > 0.3:
        result["score"] = round(result["score"] * 0.65, 4)
        result["_hub_penalized"] = True
    return result


# ═══════════════════════════════════════════════════════════════
# TIER 1: BM25 / FTS5 (exact match — primary)
# ═══════════════════════════════════════════════════════════════

class BM25Search:
    """Lightweight BM25 over the FTS5 index."""

    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row

    def tokenize(self, text: str) -> list[str]:
        ids = re.findall(r'[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*', text)
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        codes = re.findall(r'\b\d+\.?\d*[a-zA-Z]?\b', text)
        seen = set()
        result = []
        for t in ids + words + codes:
            t = t.lower()
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result[:25]

    @staticmethod
    def _build_fts_queries(text: str) -> tuple[str, str]:
        """Build (strict_AND, loose_OR) FTS5 queries. Delegates to bm25_index
        so the indexer and the searcher can never drift apart."""
        try:
            import sys as _sys
            import mandos_cfg as _mcfg_v2
            _rag = str(_mcfg_v2.RAG_ROOT())
            if _rag not in _sys.path:
                _sys.path.insert(0, _rag)
            from bm25_index import build_fts_queries
            return build_fts_queries(text)
        except Exception:
            # Fallback: minimal OR query
            words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
            if not words:
                return "", ""
            q = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
            return q, q

    def search(self, query: str, k: int = 10) -> list[dict]:
        if not query.strip():
            return []

        terms = self.tokenize(query)
        if not terms:
            return []

        strict, loose = self._build_fts_queries(query)
        if not strict:
            return []

        # ── Retrieval ────────────────────────────────────────────────
        # Use FTS5's native bm25() so the OVERALL index is ranked, not an
        # arbitrary insertion-ordered slice. (The old code used
        # `WHERE fts MATCH ? LIMIT k*3` with no ORDER BY, so the candidate
        # pool was "first N docs by rowid" — the true best match was usually
        # never a candidate, then manual BM25 re-ranked the wrong pool.)
        # bm25() returns NEGATIVE values; more negative = better.
        #
        # Two-stage: strict AND for precision, OR fallback for recall.
        rows = []
        for fts_query in (strict, loose):
            try:
                cand = self.conn.execute(
                    "SELECT d.id, d.title, d.path, d.headings, "
                    "       bm25(fts, ?, 1.0) AS rank "
                    "FROM fts JOIN docs d ON d.rowid = fts.rowid "
                    "WHERE fts MATCH ? "
                    "ORDER BY rank "
                    "LIMIT ?",
                    (TITLE_WEIGHT, fts_query, k),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            if cand:
                rows = cand
                break  # precision pass won; only fall through on empty

        if not rows:
            return []

        # Flip to positive, scaled against the weakest hit in this result set
        # so scores stay comparable within a query (larger = better).
        weakest = abs(rows[-1][4]) or 1.0

        results = []
        seen_ids = set()
        for doc_id, title, path, headings, rank in rows:
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            results.append({
                "source": "bm25",
                "id": doc_id,
                "title": title,
                "path": path,
                "score": round(-rank / weakest, 4),
                "preview": (headings or path),
            })

        results.sort(key=lambda r: r["score"], reverse=True)
        results = results[:k]

        # Title/path exact match for compound identifiers (ER-MOM-001, COPULA_LP).
        # The FTS content column holds headings + body only — NOT the filename —
        # so a note identifiable solely by its name needs this lookup.
        ident_terms = [m for m in re.findall(
            r'[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+', query)]
        if ident_terms:
            have = {r["path"] for r in results}
            boosts = []
            for c in ident_terms:
                like_pat = f"%{c}%"
                for row in self.conn.execute(
                    "SELECT id, title, path, headings FROM docs "
                    "WHERE lower(title) LIKE lower(?) OR lower(path) LIKE lower(?) LIMIT 5",
                    (like_pat, like_pat),
                ).fetchall():
                    if row[2] in have:
                        continue
                    have.add(row[2])
                    boosts.append({
                        "source": "bm25",
                        "id": row[0], "title": row[1], "path": row[2],
                        "score": 1.5,  # exact identifier match outranks fuzzy hits
                        "preview": (row[3] or row[2]),
                    })
            if boosts:
                results = boosts + results

        # Collapse chunks back onto their parent file. Long notes are indexed as
        # X.md_chunk0/1/2..., so without this the SAME note appears several times
        # and pushes other results out of the top-k. Keep its best-scoring chunk.
        best = {}
        for r in results:
            doc = re.sub(r'_chunk\d+$', '', r["path"])
            r["path"] = doc
            r["id"] = doc
            prev = best.get(doc)
            if prev is None or r["score"] > prev["score"]:
                best[doc] = r
        results = sorted(best.values(), key=lambda r: r["score"], reverse=True)

        # Navigation notes (_MOC, README, *Hub) link to everything, so they match
        # almost any query and crowd out real content. Down-weight dense link
        # lists unless the query actually names that hub.
        results = [_apply_hub_penalty(r, query) for r in results]
        results.sort(key=lambda r: r["score"], reverse=True)

        return results[:k]

    def _count(self, doc_id: Optional[str], term: str) -> int:
        # Strip hyphens — FTS5 treats - as NOT operator
        safe_term = term.replace('-', ' ')
        if doc_id:
            rows = self.conn.execute(
                "SELECT COUNT(*) FROM fts WHERE fts MATCH ? AND rowid = "
                "(SELECT rowid FROM docs WHERE id = ?)",
                (safe_term, doc_id),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT COUNT(*) FROM fts WHERE fts MATCH ?", (safe_term,)
            ).fetchall()
        return rows[0][0] if rows else 0

    def stats(self) -> dict:
        row = self.conn.execute("SELECT * FROM bm25_stats").fetchone()
        return {"total_docs": row["total_docs"], "avg_dl": round(row["avg_dl"], 1)} if row else {}

    def close(self):
        self.conn.close()


# ═══════════════════════════════════════════════════════════════
# TIER 2: ChromaDB (semantic — fallback)
# ═══════════════════════════════════════════════════════════════

class ChromaSearch:
    def __init__(self, chroma_dir: Path, collection: str = "vault"):
        self.available = False
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
            self.client = chromadb.PersistentClient(path=str(chroma_dir))
            self.collection = self.client.get_collection(collection)
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.available = True
        except Exception:
            pass

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not self.available:
            return []
        try:
            embedding = self.model.encode(query).tolist()
            res = self.collection.query(
                query_embeddings=[embedding], n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            results = []
            for i in range(len(res["ids"][0])):
                meta = res["metadatas"][0][i]
                results.append({
                    "source": "chroma",
                    "id": res["ids"][0][i],
                    "title": meta.get("title", ""),
                    "path": meta.get("path", ""),
                    "score": round(1 - res["distances"][0][i], 4),
                    "preview": (res["documents"][0][i] or "")[:200],
                })
            return results
        except Exception:
            return []


# ═══════════════════════════════════════════════════════════════
# TIER 3: Session search (Hermes session DB)
# ═══════════════════════════════════════════════════════════════

def session_search(query: str, k: int = 5) -> list[dict]:
    """Search Hermes session DB via sqlite3."""
    session_dbs = list(Path(os.path.expanduser(
        "~/.hermes/sessions"
    )).glob("*.db")) if os.path.exists(os.path.expanduser("~/.hermes/sessions")) else []

    if not session_dbs:
        # Fallback: try AppData
        alt = Path(os.environ.get("LOCALAPPDATA", "")) / "hermes/sessions"
        session_dbs = list(alt.glob("*.db")) if alt.exists() else []

    if not session_dbs:
        return []

    # Use the most recent session DB
    latest = max(session_dbs, key=lambda p: p.stat().st_mtime)
    results = []
    try:
        conn = sqlite3.connect(str(latest))
        conn.row_factory = sqlite3.Row
        # Hermes session DB stores messages in a 'messages' table
        rows = conn.execute(
            "SELECT role, content, created_at FROM messages "
            "WHERE content LIKE ? ORDER BY created_at DESC LIMIT ?",
            (f"%{query}%", k),
        ).fetchall()
        for row in rows:
            results.append({
                "source": "session",
                "id": f"session:{row['created_at']}",
                "title": row["role"],
                "path": f"@session:{latest.stem}",
                "score": 0.5,
                "preview": (row["content"] or "")[:200],
            })
        conn.close()
    except Exception:
        pass
    return results


# ═══════════════════════════════════════════════════════════════
# UNIFIED SEARCH
# ═══════════════════════════════════════════════════════════════

def unified_search(
    query: str,
    k: int = 5,
    bm25_only: bool = False,
    all_sources: bool = False,
    board: str = None,
    substance: str = None,
    procedural: bool = False,
) -> dict:
    """Three-tier search with BM25-first strategy."""
    t0 = time.time()
    results = {}

    lib_name, sources = resolve_library()
    results["library"] = lib_name
    facets = {"board": board, "substance": substance, "procedural": procedural}
    if any(v for v in facets.values()):
        results["facets"] = {k2: v for k2, v in facets.items() if v}

    # Tier 1: BM25 across every source in the library (federated). Each
    # source's top hit is 1.0 by construction, so apply the source weight
    # and merge; within-source ordering stays intact.
    # Faceted queries over-fetch: the facet filter runs after retrieval, so a
    # k*2 pool would often be emptied before the good matches surface.
    fetch = k * 8 if any(v for v in facets.values()) else k * 2
    bm25_results = []
    per_source = {}
    for label, db_path, prefix, weight in sources:
        if not Path(db_path).exists():
            per_source[label] = 0
            continue
        b = BM25Search(db_path)
        hits = b.search(query, k=fetch)
        b.close()
        hits = _apply_thread_facets(hits, db_path, board, substance, procedural)
        kept = 0
        for h in hits:
            if prefix and not h["path"].startswith(prefix):
                continue
            h["library"] = label
            h["_rank"] = kept + 1          # rank WITHIN this source, for RRF fusion
            if weight != 1.0:
                h["score"] = round(h["score"] * weight, 4)
            bm25_results.append(h)
            kept += 1
        per_source[label] = kept

    seen_paths = set()
    merged = []
    for h in sorted(bm25_results, key=lambda r: r["score"], reverse=True):
        if h["path"] in seen_paths:
            continue
        seen_paths.add(h["path"])
        merged.append(h)
    bm25_results = merged

    results["bm25_sources"] = per_source
    results["bm25"] = bm25_results
    results["bm25_hit"] = len(bm25_results) > 0

    # Tier 2/3: vectors and session transcripts. A library with no vector store
    # degrades to BM25-only rather than failing.
    lib_chroma = (CHROMA_DIR, LIBRARY_NAME) if lib_name == LIBRARY_NAME else None
    if lib_chroma is None:
        bm25_only = True
        all_sources = False          # session search is vault-scoped

    # Tier 2: ChromaDB (runs if BM25 has <3 results or --all)
    chroma_results = []
    if lib_chroma and not bm25_only and (len(bm25_results) < 3 or all_sources):
        cs = ChromaSearch(lib_chroma[0], lib_chroma[1])
        chroma_results = cs.search(query, k=k)
        for h in chroma_results:
            h["library"] = lib_name
    results["chroma"] = chroma_results

    # Tier 3: Session search (runs if --all)
    session_results = []
    if all_sources:
        session_results = session_search(query, k=k)
    results["session"] = session_results

    # Merge + dedup by path
    seen = set()
    merged = []
    for r in bm25_results + chroma_results + session_results:
        key = r["path"]
        if key not in seen:
            seen.add(key)
            merged.append(r)

    # Normalize scores to 0-1 range per source
    for source in ["bm25", "chroma", "session"]:
        src_results = [r for r in merged if r["source"] == source]
        if src_results:
            max_s = max(r["score"] for r in src_results) or 1
            for r in src_results:
                r["norm_score"] = round(r["score"] / max_s, 3)
        else:
            for r in merged:
                if r["source"] == source:
                    r["norm_score"] = 0

    # Sort: BM25 results first (higher weight), then Chroma, then session
    source_weight = {"bm25": 1.0, "chroma": 0.8, "session": 0.6}
    # Federation mode. Default "weights" = each source's own best hit rescaled to
    # 1.0, then min-max per source and sorted by norm_score * weight — which makes
    # a source's leader score exactly its weight, so a federated top-1 is decided
    # by source ORDER rather than match quality (measured: hit@1 10.1% vs 88.4%
    # for the BM25 layer underneath; see mandos_rerank_eval.py).
    # MANDOS_FUSION=rrf switches to reciprocal-rank fusion: score = weight/(60+rank)
    # over the WITHIN-source rank, which is scale-free and keeps the cross-source
    # comparison meaningful (measured: hit@1 47.8%, hit@5 95.7%).
    fusion = os.environ.get("MANDOS_FUSION", "rrf").strip().lower()
    if fusion == "rrf":
        wmap = {label: w for label, _p, _pre, w in sources}
        for r in merged:
            w = wmap.get(r.get("library"), source_weight.get(r["source"], 0.5))
            r["rrf_score"] = round(w / (60.0 + min(r.get("_rank", 999), 100)), 8)
        merged.sort(key=lambda r: r["rrf_score"], reverse=True)
    else:
        merged.sort(
            key=lambda r: r.get("norm_score", 0) * source_weight.get(r["source"], 0.5),
            reverse=True,
        )

    results["merged"] = merged[:k]
    results["elapsed_ms"] = round((time.time() - t0) * 1000)
    results["total_sources"] = len(set(r["source"] for r in merged))

    return results


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("Usage: python unified_search.py <query> [--bm25-only] [--all] [--json]")
        print("       python unified_search.py --stats")
        print("       python unified_search.py --stats")
        print(f"       Library: {LIBRARY_NAME}")
        sys.exit(1)

    lib_name, sources = resolve_library()

    def _val(flag):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
        return None

    if "--stats" in sys.argv:
        print(f"Library: {lib_name}")
        for label, db_path, prefix, weight in sources:
            if not Path(db_path).exists():
                print(f"  {label:9s} MISSING {db_path}")
                continue
            bm25 = BM25Search(db_path)
            s = bm25.stats()
            bm25.close()
            scope = f" (path prefix {prefix})" if prefix else ""
            print(f"  {label:9s} {s.get('total_docs', 0):>6d} docs, "
                  f"avg {s.get('avg_dl', 0):.0f} tok, weight {weight}{scope}")
        if lib_name != LIBRARY_NAME:
            return
        try:
            import chromadb
            c = chromadb.PersistentClient(path=str(CHROMA_DIR))
            col = c.get_collection(LIBRARY_NAME)
            print(f"  chroma    {col.count():>6d} vectors")
        except Exception:
            print("  chroma    not available")
        return

    # Strip flags AND their values, or a library name/number becomes a query term.
    skip = set()
    for flag in ("--lib", "--db", "--k", "--board", "--substance"):
        if flag in sys.argv:
            skip.add(sys.argv.index(flag))
            skip.add(sys.argv.index(flag) + 1)
    query = " ".join(
        a for i, a in enumerate(sys.argv[1:], start=1)
        if not a.startswith("--") and i not in skip
    )
    bm25_only = "--bm25-only" in sys.argv
    all_sources = "--all" in sys.argv
    as_json = "--json" in sys.argv
    k = 5
    if "--k" in sys.argv:
        i = sys.argv.index("--k")
        if i + 1 < len(sys.argv) and sys.argv[i + 1].isdigit():
            k = int(sys.argv[i + 1])

    results = unified_search(
        query, k=k, bm25_only=bm25_only, all_sources=all_sources,
        board=_val("--board"), substance=_val("--substance"),
        procedural="--procedural" in sys.argv,
    )

    if as_json:
        print(json.dumps(results, indent=2, default=str))
        return

    print(f"Query: '{query}'  [library: {results.get('library', 'vault')}]")
    if results.get("bm25_sources"):
        breakdown = ", ".join(f"{k}:{v}" for k, v in results["bm25_sources"].items())
        print(f"BM25 hits per source: {breakdown}")
    print(f"BM25 hits: {results['bm25_hit']} | "
          f"Chroma: {len(results['chroma'])} | "
          f"Session: {len(results['session'])}")
    print(f"Elapsed: {results['elapsed_ms']}ms")
    print("─" * 60)

    for i, r in enumerate(results["merged"]):
        tag = {"bm25": "🔍", "chroma": "🧠", "session": "💬"}.get(r["source"], "?")
        lib = f" [{r['library']}]" if r.get("library") else ""
        print(f"\n#{i+1} {tag}{lib} [{r['source']}] {r['title']}")
        print(f"    Path: {r['path']}")
        print(f"    Score: {r.get('norm_score', r['score']):.3f}"
              + (f"  (rrf {r['rrf_score']:.5f})" if r.get("rrf_score") is not None else ""))
        if r.get("preview"):
            preview = r["preview"].replace("<b>", "").replace("</b>", "")[:150]
            print(f"    {preview}...")


if __name__ == "__main__":
    main()