"""Domain onboarding — take a corpus you know nothing about and make it answerable.

The client's problem is never "index my files". It is: *"we have the statute and we have
our own contracts, and they use the same words — can you tell them apart, cite them, and
refuse when neither answers?"* This command establishes that, and produces the honest
report a client in an unfamiliar domain actually needs.

Two corpora, declared separately and never merged (see mandos/corpora.py):
  --authority DIR   the law/standards corpus — legal ladder (statute > reg > guidance)
  --entity DIR      the firm's own documents — fact ladder (executed > draft)

What it produces:
  domain_packs/<name>/manifest.json   the two corpora, the ladders, the mode, the limit
  build/ONBOARD-<name>.md             measured report: coverage, mode, holdout results
  <vault>/entity_index_<name>.db       entity index (if --entity given)

Mode rule (measured, not asserted):
  The canon corpus is 24.6k tokens and fit entirely in a 64k window — with no retrieval at
  all it answered 5/7 with zero fabricated citations. Below ~150k tokens a corpus does not
  need BM25, embeddings, concepts or a catalog; it needs to be IN CONTEXT. Above that, the
  retrieval stack earns its keep. The rule is printed with the token count that triggered it.

Usage:
  python -m mandos.onboard --name canon --authority <canon dir> [--holdout q.json]
  python -m mandos.onboard --name acme-tax --authority <dir> --entity <firm dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAG_LIMIT = 150_000          # tokens; above this, retrieval is required


def corpus_stats(d: Path) -> dict:
    supported, unsupported, chars = [], [], 0
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".txt", ".md"}:
            try:
                t = p.read_text(encoding="utf-8", errors="replace")
            except Exception:                          # noqa: BLE001
                continue
            supported.append(p)
            chars += len(t)
        else:
            unsupported.append(p)
    return {"documents": len(supported), "chars": chars,
            "tokens_est": int(chars / 4),              # ~4 chars/token, stated as an estimate
            "unsupported": len(unsupported)}


def decide_mode(tokens: int) -> tuple[str, str]:
    if tokens <= CAG_LIMIT:
        return "cag", (f"{tokens:,} tokens <= {CAG_LIMIT:,} — the whole corpus fits in a "
                       f"context window; retrieval is optional, so skip it")
    return "retrieval", (f"{tokens:,} tokens > {CAG_LIMIT:,} — cannot fit in context; "
                         f"BM25 + section embeddings + reranker required")


def run_holdout(path: Path, scope: str) -> list[dict]:
    from mandos import tools
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        q, expect = r["question"], r.get("expect") or []
        try:
            res = tools.search(q, k=12, scope=scope)
            passages = res.get("passages") or []
            if scope == "both":
                passages = (res["lanes"]["authority"]["passages"] +
                            res["lanes"]["entity"]["passages"])
        except Exception as exc:                       # noqa: BLE001
            out.append({"question": q, "hit": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        top3 = passages[:3]
        hit = any(any(x.lower() in (p.get("path", "") + p.get("handle", "") + p.get("title", "")).lower()
                      for x in expect) for p in top3) if expect else None
        out.append({"question": q, "hit": hit,
                    "top3": [p.get("handle") or p.get("path") for p in top3]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mandos.onboard")
    ap.add_argument("--name", required=True)
    ap.add_argument("--authority", required=True)
    ap.add_argument("--entity")
    ap.add_argument("--holdout", help="JSON list of {question, expect[]} — the CLIENT's questions")
    ap.add_argument("--scope", default="authority", choices=["authority", "entity", "both"])
    ap.add_argument("--tenant", default="default",
                    help="which client owns --entity; one index per (domain, tenant)")
    ap.add_argument("--ingest", action="store_true",
                    help="convert PDF/docx under --authority to markdown first (mandos.ingest), "
                         "then measure and index the converted tree")
    a = ap.parse_args(argv)

    auth_dir = Path(a.authority).expanduser()
    if not auth_dir.is_dir():
        print(f"error: --authority is not a directory: {auth_dir}", file=sys.stderr)
        return 2

    ingested = None
    source_dir = auth_dir
    if a.ingest:
        from mandos import ingest as _ing
        ingested = _ing.convert_tree(auth_dir, auth_dir / "_converted")
        print(f"ingest: {ingested['files']} files, {ingested['converted']} converted, "
              f"{ingested['failed']} failed, {ingested['scanned_pages']} scanned pages")
        # measure and index what we can actually read: the converted tree
        auth_dir = auth_dir / "_converted"

    st = corpus_stats(auth_dir)
    total_files = st["documents"] + st["unsupported"]
    if st["unsupported"] and st["unsupported"] >= total_files / 2:
        print(f"error: cannot measure the authority corpus: {st['unsupported']} unsupported "
              f"files. Re-run with --ingest to convert PDF/docx first.", file=sys.stderr)
        return 2
    mode, why = decide_mode(st["tokens_est"])
    entity = None
    if a.entity:
        from mandos import corpora
        from mandos.corpora import index_path
        edir = Path(a.entity).expanduser()
        entity = corpora.build_index(edir, index_path(a.name, a.tenant))
        entity["source"] = str(edir)

    pack = ROOT / "domain_packs" / a.name
    pack.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": a.name,
        "onboarded": date.today().isoformat(),
        "corpora": {
            "authority": {"source": str(source_dir),
                          "measured_from": str(auth_dir), **st, "ladder": "statute > regulation > guidance",
                          "citation": "path + line anchor"},
            "entity": ({"source": entity["source"], "documents": entity["documents"],
                        "chunks": entity["chunks"],
                        "ladder": "executed copy > draft; amendment > original",
                        "citation": "FIRM/<doc-id> L.<start>-<end>",
                        "authority": "none — an instrument is a fact, never law"}
                       if entity else None),
        },
        "ingested": ({"files": ingested["files"], "converted": ingested["converted"],
                      "failed": ingested["failed"], "scanned_pages": ingested["scanned_pages"]}
                     if ingested else None),
        "retrieval_mode": mode,
        "retrieval_reason": why,
        "separation_rule": "authority and entity are retrieved into separate lanes and are "
                           "never ranked against each other; an instrument cannot outrank a statute",
        "limitations": [
            "entity index supports .txt/.md only; .docx/.pdf need an extractor first",
            "entity dates are read from ISO dates in the text, never inferred",
            "no clause parser: entity citations are line ranges, not clause numbers",
        ],
    }
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    hold = run_holdout(Path(a.holdout), a.scope) if a.holdout else []
    scored = [h for h in hold if h.get("hit") is not None]
    hits = sum(1 for h in scored if h["hit"])

    lines = [f"# Onboarding report — {a.name}", "",
             (f"Authority corpus: **{st['documents']} documents**, {st['chars']:,} chars, "
              f"~{st['tokens_est']:,} tokens"
              + (f" ({st['unsupported']} unsupported files skipped)" if st['unsupported'] else "")),
             "",
             f"Mode: **{mode}** — {why}", ""]
    if entity:
        lines += [f"Entity corpus: **{entity['documents']} documents**, "
                  f"{entity['chunks']} chunks indexed", ""]
    if scored:
        lines += [f"Client-authored holdout: **{hits}/{len(scored)} top-3** "
                  f"({100*hits/len(scored):.0f}%)", ""]
        for h in hold:
            mark = "hit " if h.get("hit") else "MISS" if h.get("hit") is False else "?   "
            lines.append(f"- `{mark}` {h['question'][:84]}")
            if h.get("error"):
                lines.append(f"        error: {h['error']}")
    else:
        lines += ["Client-authored holdout: **not run** — no --holdout supplied. "
                  "Without the client's own questions there is no coverage number, only a claim.", ""]
    report = ROOT / "build" / f"ONBOARD-{a.name}.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nmanifest: {pack / 'manifest.json'}\nreport:   {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
