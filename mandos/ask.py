"""ask.py — Unified query surface for Mandos (B09).

One entry point replaces the manual two-step (unified_search.py + graph_context.py).

API::
    ask(question: str, k: int = 5, use_graph: bool = True) -> dict
    ask_many(questions: list[str], k: int = 5) -> list[dict]

CLI::
    python -m mandos.ask "what produces MDA?" [--json] [-k N] [--no-graph]

Components wired (read-only, never modified)::
    retrieval  -> unified_search.py            (BM25 + Chroma + session)
    graph      -> mandos/graph/graph_context.py (Kuzu 1-hop)
    routing    -> mandos/graph/domain_router.py (regex classifier)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

# ── Path setup ─────────────────────────────────────────────────────
# The repo root must be importable before any internal import. There is no
# external engine to point at: unified_search.py ships in this repo.
_MANDOS_PROJECT = str(Path(__file__).resolve().parent.parent)

if _MANDOS_PROJECT not in sys.path:
    sys.path.insert(0, _MANDOS_PROJECT)

import unified_search as us                      # noqa: E402
from mandos.graph.domain_router import (          # noqa: E402
    route as _route,
    route_many as _route_many,
)


# ── Lazy-loaded graph-context ──────────────────────────────────────
# graph_context.py imports kuzu at module level, which is an optional
# dependency. Lazy-load so the module is importable without it (the graph
# layer degrades gracefully to retrieval-only).
_GRAPH_CTX = None

# ── Edge confidence model (v1.2.0) ──────────────────────────────────
# The Kuzu LINK table stores no per-edge semantic score. What it DOES store is
# a grounding tier (set by build_graph.py) and a verbatim quote per edge. So the
# score exposed here is defined as follows, and nothing else:
#
#   grounding  — evidence tier, per build_graph.py's own definition:
#                  A_verbatim    quote appears verbatim in the file   -> 1.00
#                  B_both_nodes  paraphrase, but both names in file   -> 0.66
#                  C_one_node    only one node name occurs in file    -> 0.33
#   confidence — grounding x generous-class precision (v1.1.0 measurement).
#                This is an EVIDENCE score. It is NOT semantic correctness.
#   status     — "suggested" for every edge. Measured strict precision is 34.7%,
#                far below any "asserted fact" bar, so nothing is ever "asserted".
EDGE_PR_STICT = 0.347      # v1.1.0 final, n=49 blind edges (CI 22.9-48.7%)
EDGE_PR_GENEROUS = 0.837   # v1.1.0 final, n=49 blind edges (CI 71.0-91.5%)
GROUNDING_WEIGHT = {"A_verbatim": 1.00, "B_both_nodes": 0.66, "C_one_node": 0.33}
GROUNDING_DEFAULT = 0.33
EDGE_STATUS = "suggested"


def edge_confidence(tier: str) -> float:
    """Confidence for an edge = its evidence-tier weight x generous class precision."""
    return round(GROUNDING_WEIGHT.get(tier, GROUNDING_DEFAULT) * EDGE_PR_GENEROUS, 3)


def edge_grounding(tier: str) -> float:
    return GROUNDING_WEIGHT.get(tier, GROUNDING_DEFAULT)


def _get_graph_ctx():
    global _GRAPH_CTX
    if _GRAPH_CTX is None:
        from mandos.graph import graph_context as _gc  # noqa: E402
        _GRAPH_CTX = _gc
    return _GRAPH_CTX


# ── Citation-anchor extraction ─────────────────────────────────────
# The BM25 index stores anchors in `docs.headings`:
#   p.4-6        for PDFs
#   L.128-170    for markdown/text
#   rec N/row N  for data records
_ANCHOR_RE = re.compile(
    r"(?:p(?:age)?[s.]?\s*\d+(?:[-\u2013]\d+)?"
    r"|L\.?\s*\d+(?:[-\u2013]\d+)?"
    r"|(?:rec|row)\s+\d+)",
    re.IGNORECASE,
)


def _extract_anchor(preview: str) -> Optional[str]:
    """Return the citation anchor substring, or None."""
    if not preview:
        return None
    m = _ANCHOR_RE.search(str(preview))
    return m.group(0) if m else None


# ── Retrieval ──────────────────────────────────────────────────────
def _run_search(query: str, k: int, lib: str) -> dict:
    """Call unified_search with the given library."""
    old_argv = list(sys.argv)
    try:
        sys.argv = ["ask.py", "--lib", lib]
        return us.unified_search(query, k=k)
    finally:
        sys.argv = old_argv


# ── Graph ──────────────────────────────────────────────────────────
def _query_graph(question: str, hits: list[dict]) -> dict:
    """Return 1-hop neighbourhood for entities mentioned in question + hits.

    Gracefully degrades when kuzu or the DB is unavailable.
    Every edge is tagged `status='suggested'` with an evidence-tier confidence score
    (see edge_confidence()) — never presented as an asserted fact.
    """
    result: dict = {
        "available": False,
        "seeds": [],
        "neighbourhoods": {},
        "edges": [],
        "total_edges": 0,
        "elapsed_ms": 0,
        "note": "",
    }

    try:
        import kuzu                                         # noqa: E402
    except ImportError:
        result["note"] = "kuzu package not available; graph query skipped"
        return result

    gc = _get_graph_ctx()
    dbpath = gc.DBPATH
    if not dbpath.exists():
        result["note"] = f"Graph DB not found at {dbpath}; graph query skipped"
        return result

    t0 = time.time()
    try:
        db = kuzu.Database(str(dbpath))
        conn = kuzu.Connection(db)

        ents = gc.entities(conn)
        seed_text = question + " " + " ".join(
            f"{h.get('title', '')} {h.get('path', '')}" for h in hits
        )
        seeds = gc.seeds_for(seed_text, ents)

        graph_seeds: list[dict] = []
        neighbourhoods: dict[str, list[dict]] = {}
        all_edges: list[dict] = []

        for name, ntype in seeds:
            edge_list: list[dict] = []
            for a, rel, b, src, ln, tier in gc.neighbourhood(conn, name):
                if a == name:
                    direction = "outbound"
                    other = b
                else:
                    direction = "inbound"
                    other = a
                edge_list.append({
                    "subject": a,
                    "relation": rel,
                    "object": b,
                    "other_end": other,
                    "direction": direction,
                    "source_path": src,
                    "line": ln,
                    "tier": tier,
                    "unverified": True,
                    "status": EDGE_STATUS,
                    "grounding": edge_grounding(tier),
                    "confidence": edge_confidence(tier),
                    "note": (f"{EDGE_STATUS}: evidence-tier score, NOT semantic "
                             f"correctness (edge class measured "
                             f"{EDGE_PR_STICT:.1%} strict / {EDGE_PR_GENEROUS:.1%} generous)"),
                })
            if edge_list:
                neighbourhoods[name] = edge_list
                all_edges.extend(edge_list)
            graph_seeds.append({"name": name, "type": ntype})

        conn.close()

        result.update({
            "available": True,
            "seeds": graph_seeds,
            "neighbourhoods": neighbourhoods,
            "edges": all_edges,
            "total_edges": len(all_edges),
            "elapsed_ms": round((time.time() - t0) * 1000),
        })

        if not graph_seeds:
            result["note"] = (
                "No entities from the question matched the graph; "
                "graph contributed nothing for this query"
            )
        elif not all_edges:
            result["note"] = (
                f"Matched {len(graph_seeds)} seed(s) "
                f"({', '.join(s['name'] for s in graph_seeds)}) "
                "but no 1-hop edges were found in the graph"
            )
        else:
            result["note"] = (
                f"Graph returned {len(all_edges)} edge(s) from "
                f"{len(graph_seeds)} seed(s). ALL edges are status='suggested': "
                f"the edge class measured {EDGE_PR_STICT:.1%} strict / "
                f"{EDGE_PR_GENEROUS:.1%} generous precision (v1.1.0, n=49). "
                "confidence = evidence-tier weight x generous precision, NOT "
                "semantic correctness. Do not treat as asserted fact."
            )

    except Exception as exc:
        result.update({
            "note": f"Graph query failed: {exc}; retrieval-only result returned",
            "elapsed_ms": round((time.time() - t0) * 1000),
        })

    return result


# ── Citations ──────────────────────────────────────────────────────
def _build_citations(
    retrieval_hits: list[dict],
    graph_edges: list[dict],
) -> list[dict]:
    """Flat, de-duplicated citation list keyed on file+anchor."""
    seen: set = set()
    out: list[dict] = []

    for h in retrieval_hits:
        path = h.get("path", "")
        anchor = h.get("citation_anchor") or ""
        key = f"{path}|{anchor}"
        if key not in seen:
            seen.add(key)
            out.append({
                "file": path,
                "anchor": anchor,
                "type": "retrieval",
            })

    for e in graph_edges:
        src = e.get("source_path", "")
        line = e.get("line", "")
        anchor = f"L.{line}" if line else ""
        key = f"{src}|{anchor}|graph"
        if key not in seen:
            seen.add(key)
            out.append({
                "file": src,
                "anchor": anchor,
                "type": "graph_edge",
                "unverified": True,
            })

    return out


# ── Public API ─────────────────────────────────────────────────────
def ask(question: str, k: int = 5, use_graph: bool = True) -> dict:
    """One-entry query surface: route → retrieve → graph → merge.

    Args:
        question:  Natural-language question string.
        k:         Number of retrieval results to return (default 5).
        use_graph: Query the knowledge graph (default True).

    Returns:
        Structured dict with keys: question, domain, library,
        adapter_config, routing, retrieval, graph, citations, notes,
        elapsed_ms.

    Never raises: empty or None questions return a structured result
    with a note.
    """
    t0 = time.time()

    # ── Empty guard ──────────────────────────────────────────
    if not question or not isinstance(question, str) or not question.strip():
        return {
            "question": question,
            "domain": "general",
            "library": "vault",
            "adapter_config": {"adapter": None, "ontology": []},
            "routing": {
                "domain": "general",
                "library": "vault",
                "adapter_config": {"adapter": None, "ontology": []},
                "confidence": 0.0,
                "method": "default",
                "matched_pattern": None,
                "reason": "Empty or non-string input defaulted to general",
            },
            "retrieval": {
                "hits": [],
                "total_hits": 0,
                "elapsed_ms": 0,
                "bm25_hit": False,
                "chroma_hits": 0,
                "session_hits": 0,
            },
            "graph": {
                "available": False,
                "seeds": [],
                "neighbourhoods": {},
                "edges": [],
                "total_edges": 0,
                "elapsed_ms": 0,
                "note": "No query provided; graph not queried",
            },
            "citations": [],
            "notes": ["Empty or non-string question — no results returned"],
            "elapsed_ms": 0,
        }

    # ── 1. Route ─────────────────────────────────────────────
    route_result: dict = _route(question)
    library: str = route_result["library"]
    domain: str = route_result["domain"]
    adapter_config: dict = route_result["adapter_config"]

    # ── 2. Retrieval ──────────────────────────────────────────
    retrieval_raw: dict = _run_search(question, k, library)
    hits: list[dict] = retrieval_raw.get("merged", [])

    retrieval_hits: list[dict] = []
    for h in hits:
        preview: str = h.get("preview", "")
        retrieval_hits.append({
            "title": h.get("title", ""),
            "path": h.get("path", ""),
            "preview": preview,
            "citation_anchor": _extract_anchor(preview),
            "score": h.get("norm_score") or h.get("score", 0),
            "source": h.get("source", "bm25"),
            "library": h.get("library", library),
        })

    retrieval_result: dict = {
        "hits": retrieval_hits,
        "total_hits": len(retrieval_hits),
        "elapsed_ms": retrieval_raw.get("elapsed_ms", 0),
        "bm25_hit": retrieval_raw.get("bm25_hit", False),
        "chroma_hits": len(retrieval_raw.get("chroma", [])),
        "session_hits": len(retrieval_raw.get("session", [])),
    }

    # ── 3. Graph ─────────────────────────────────────────────
    graph_result: dict = {
        "available": False,
        "seeds": [],
        "neighbourhoods": {},
        "edges": [],
        "total_edges": 0,
        "elapsed_ms": 0,
        "note": (
            "Graph query disabled by caller (use_graph=False)"
            if not use_graph
            else ""
        ),
    }

    if use_graph:
        graph_result = _query_graph(question, hits)

    # ── 4. Citations ──────────────────────────────────────────
    citations: list[dict] = _build_citations(
        retrieval_hits, graph_result.get("edges", [])
    )

    # ── 5. Notes ──────────────────────────────────────────────
    notes: list[str] = []
    notes.append(
        f"Routed to domain='{domain}' via {route_result['method']} "
        f"(library='{library}')"
    )

    retrieval_note: str = f"Retrieval: {len(retrieval_hits)} hit(s)"
    if retrieval_raw.get("chroma_hits", 0) > 0:
        retrieval_note += f" (incl. {retrieval_raw['chroma_hits']} semantic)"
    if retrieval_raw.get("session_hits", 0) > 0:
        retrieval_note += f" (incl. {retrieval_raw['session_hits']} session)"
    notes.append(retrieval_note)

    if not use_graph:
        notes.append("Graph query disabled by caller (use_graph=False)")
    elif graph_result.get("note"):
        notes.append(graph_result["note"])


    # ── Assemble ──────────────────────────────────────────────
    return {
        "question": question,
        "domain": domain,
        "library": library,
        "adapter_config": adapter_config,
        "routing": route_result,
        "retrieval": retrieval_result,
        "graph": graph_result,
        "citations": citations,
        "notes": notes,
        "elapsed_ms": round((time.time() - t0) * 1000),
    }


def ask_many(questions: list[str], k: int = 5) -> list[dict]:
    """Batch version — wraps ask() in a list comprehension."""
    return [ask(q, k=k) for q in questions]


# ── CLI ────────────────────────────────────────────────────────────
def _pprint(result: dict) -> None:
    """Pretty-print an ask() result dict."""
    sep: str = "\u2500" * 72  # ─

    print(f"Question: {result['question']}")
    print(f"Domain:   {result['domain']}  |  Library: {result['library']}")
    route_detail: str = (
        f"{result['routing']['method']}  "
        f"({result['routing'].get('reason', '')[:90]})"
    )
    print(f"Route:    {route_detail}")
    print(sep)

    # Retrieval
    rh = result["retrieval"]
    print(
        f"RETRIEVAL \u2014 {rh['total_hits']} hit(s)  "
        f"[BM25:{rh['bm25_hit']}  "
        f"Chroma:{rh['chroma_hits']}  "
        f"Session:{rh['session_hits']}]"
    )
    for i, h in enumerate(rh["hits"], 1):
        anc = h.get("citation_anchor") or "\u2014"
        print(f"  #{i} [{h['library']}] {h['title']}")
        print(
            f"      path: {h['path']}  "
            f"anchor: {anc}  "
            f"score: {h['score']:.3f}"
        )
    print(sep)

    # Graph
    g = result["graph"]
    if g.get("available") and g.get("seeds"):
        print(
            f"GRAPH \u2014 {g['total_edges']} edge(s) "
            f"from {len(g['seeds'])} seed(s):"
        )
        print(
            f"  (all SUGGESTED, not asserted: conf = evidence-tier weight x "
            f"{EDGE_PR_GENEROUS:.3f} generous class precision; "
            f"strict {EDGE_PR_STICT:.3f}. "
            "A_verbatim=1.00 B_both_nodes=0.66 C_one_node=0.33)"
        )
        for s in g["seeds"]:
            print(f"  seed: {s['name']} ({s['type']})")
            nbrs = g.get("neighbourhoods", {}).get(s["name"], [])
            for e in nbrs[:4]:
                arrow = "\u2500\u2500\u27a4" if e["direction"] == "outbound" else "\u27a4\u2500\u2500"
                print(f"    {e['subject']} {arrow} {e['object']}")
                print(
                    f"      rel={e['relation']}  "
                    f"src={e['source_path']}:{e['line']}  "
                    f"[{e['tier']} conf={e.get('confidence')}]  "
                    f"{str(e.get('status', 'suggested')).upper()}"
                )
            if len(nbrs) > 4:
                print(f"    ... and {len(nbrs) - 4} more")
    elif g.get("available"):
        print("GRAPH \u2014 no entity from this query is in the graph")
    else:
        print(f"GRAPH \u2014 {g.get('note', 'not available')}")
    print(sep)

    # Citations
    cit = result.get("citations", [])
    print(f"CITATIONS \u2014 {len(cit)} total")
    for c in cit[:8]:
        tag = " [UNVERIFIED]" if c.get("unverified") else ""
        print(f"  {c['file']}  anchor={c['anchor']}{tag}")
    if len(cit) > 8:
        print(f"  ... and {len(cit) - 8} more")
    print(sep)

    for n in result.get("notes", []):
        print(f"  NOTE: {n}")

    g_elapsed = g.get("elapsed_ms", 0) if g.get("available") else 0
    print(
        f"\nElapsed: {result['elapsed_ms']}ms  "
        f"(retrieval: {rh['elapsed_ms']}ms"
        + (f", graph: {g_elapsed}ms)" if g.get("available") else ")")
    )
    print(sep)


def main() -> None:
    """CLI entry point: python -m mandos.ask <question> [--json] [-k N] [--no-graph]"""
    import argparse

    ap = argparse.ArgumentParser(description="Mandos unified query surface")
    ap.add_argument("question", nargs="+", help="Natural-language question")
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    ap.add_argument("-k", type=int, default=5, help="Number of retrieval results")
    ap.add_argument("--no-graph", action="store_true", help="Skip graph query")
    args = ap.parse_args()

    question = " ".join(args.question)
    result = ask(question, k=args.k, use_graph=not args.no_graph)

    if args.json:
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    else:
        _pprint(result)


if __name__ == "__main__":
    main()