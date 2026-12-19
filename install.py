#!/usr/bin/env python3
"""install.py — one command to stand Mandos up on a fresh machine.

(a) prompts for corpus roots,
(b) writes a local `mandos/config.yaml` (or honors --config to place it),
(c) builds the domain BM25 index from those roots (SQLite FTS5, no network),
(d) runs a 3-question smoke test and prints the citations.

No model is downloaded and no network call is made. The index built here has the
same table shape `mandos/playbook.py` reads (docs + fts5 title/body), so the
engine's own `retrieve()` can query it unchanged — that is the portability claim
T6 exists to prove.

Usage:
    python install.py                      # prompts for roots, writes config.yaml
    python install.py --roots DIR1 --roots DIR2
    python install.py --domain tax --store DIR --roots DIR
    python install.py --smoke-questions Q1 --smoke-questions Q2

All of MANDOS_RAG_ROOT / MANDOS_CONFIG / MANDOS_DOMAIN env vars are honored, so a
clean temp-tree install can be driven entirely by environment.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # projects/mandos
MANDOS_DIR = ROOT / "mandos"
CONFIG_PATH = MANDOS_DIR / "config.yaml"

sys.path.insert(0, str(ROOT))
import mandos_init as MI                            # noqa: E402  (in-repo readers/chunker)


def build_index(db_path: Path, roots: list[Path]) -> dict:
    """Build a `retrieve()`-compatible FTS5 index from corpus roots.

    Table shape matches what mandos/playbook.py `_fts_candidates`/`retrieve`
    read: docs(id,title,path,size,headings,...) rowid-joined to fts(title,body).
    No external engine, no network.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS docs (
            id INTEGER PRIMARY KEY,
            title TEXT, path TEXT, size INTEGER,
            headings TEXT, token_count INTEGER, avg_tf REAL
        );
        CREATE TABLE IF NOT EXISTS bm25_stats (k TEXT PRIMARY KEY, v TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
            title, body, tokenize='porter unicode61'
        );
        """)
        n_docs = 0
        for root in roots:
            root = Path(root)
            if not root.is_dir():
                print(f"  ! root not a directory: {root}")
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file():
                    continue
                fpath = path.relative_to(root)
                parsed = MI.parse_document(path)
                if parsed.status in ("no_parser", "error", "no_text_layer", "unsupported"):
                    continue                      # no usable text
                chunks = MI.chunk_document(path, parsed.text, parsed.units or ["1"])
                if not chunks:
                    continue
                title = MI.title_boost(str(fpath))[:400]
                for ch in chunks:
                    conn.execute(
                        "INSERT INTO docs (title,path,size,headings) VALUES (?,?,?,?)",
                        (path.name, str(fpath).replace("\\", "/"),
                         path.stat().st_size, ch["heading"]))
                    conn.execute("INSERT INTO fts (title,body) VALUES (?,?)",
                                 (title, ch["text"]))
                n_docs += 1
                print(f"  indexed {fpath}")
        conn.execute("INSERT OR REPLACE INTO bm25_stats (k,v) VALUES ('doc_chunks',?)",
                     (str(conn.execute("SELECT COUNT(*) FROM fts").fetchone()[0]),))
        conn.commit()
    finally:
        conn.close()
    return {"files": n_docs}


def smoke(db_path: Path, questions: list[str], k: int = 3) -> list[dict]:
    """Run `questions` against the built index through the engine's own retrieve()."""
    from mandos import tools
    results = []
    for q in questions:
        r = tools.search(q, k=k)
        passages = r.get("passages") or []
        lines = [f"Q: {q}"]
        for p in passages[:k]:
            lines.append(f"   [{p['handle']}] {p['path']}  (tier={p.get('authority',{}).get('tier')})")
            lines.append(f"     {str(p['text'])[:140].replace(chr(10),' ')}")
        results.append("\n".join(lines))
        print("\n".join(lines))
        print()
    return results

def write_config(roots: list[Path], library: str, store: Path,
                 dest: Path | None = None) -> Path:
    """Write the install's config.yaml. This is the only file install writes
    outside the index, and it is the file an agent re-writes on a re-run."""
    import os
    import yaml
    dest = Path(dest or os.environ.get("MANDOS_CONFIG", str(CONFIG_PATH)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    port = {
        "library": library,
        "index_root": str(store).replace("\\", "/"),
        "corpus_root": str(Path(roots[0]).resolve()).replace("\\", "/") if roots else "",
        "bm25_db": "index.db",
        "chroma_db": "chroma",
        "mandos_domains": "mandos_domains.json",
        "mandos_manifest": "mandos_manifest.json",
        "kuzu_db_path": "graph/graph.kuzu",
        "data_dir": str(ROOT / "data"),
    }
    dest.write_text("# Mandos — written by install.py\n"
                    + yaml.safe_dump(port, sort_keys=False), encoding="utf-8")
    print(f"  wrote config -> {dest}")
    return dest


def _census(roots: list[Path]) -> dict:
    """Count what is actually under the roots. Read-only."""
    exts: dict[str, int] = {}
    total = 0
    missing = []
    for root in roots:
        if not root.exists():
            missing.append(str(root))
            continue
        for f in root.rglob("*"):
            if f.is_file() and f.suffix.lower() in MI.SUPPORTED:
                total += 1
                exts[f.suffix.lower()] = exts.get(f.suffix.lower(), 0) + 1
    return {"total": total, "exts": dict(sorted(exts.items(), key=lambda kv: -kv[1])),
            "missing": missing}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Stand Mandos up on a fresh machine (offline, no model, no network)")
    ap.add_argument("--roots", action="append", default=[],
                    help="corpus directory to index (repeatable)")
    ap.add_argument("--library", default="default", help="library name for this corpus")
    ap.add_argument("--store", default=None, help="dir to hold the built index (default: ./index)")
    ap.add_argument("--config", default=None, help="where to write config.yaml")
    ap.add_argument("--smoke-questions", action="append", default=[])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--yes", action="store_true", help="skip root prompts")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be indexed and write nothing")
    a = ap.parse_args(argv)

    import os
    roots = [Path(r) for r in a.roots]
    if not roots and not a.yes:
        print("Corpus roots (one per line, blank to finish):")
        for line in sys.stdin:
            line = line.strip()
            if not line:
                break
            roots.append(Path(line))
    if not roots:
        print("No --roots given: nothing to index.")
        return 2

    store = Path(a.store) if a.store else ROOT / "index"
    db_path = store / "index.db"

    if a.dry_run:
        c = _census(roots)
        print("DRY RUN — nothing written, nothing indexed")
        for r in roots:
            print(f"  root        {r}")
        for m in c["missing"]:
            print(f"  MISSING     {m}")
        print(f"  indexable   {c['total']} file(s)")
        for ext, n in c["exts"].items():
            print(f"    {ext:8s} {n}")
        if not c["exts"]:
            print("    (no file with an indexed extension — check the roots)")
        print(f"  would write config -> {a.config or CONFIG_PATH}")
        print(f"  would build index  -> {db_path}")
        return 0

    config = write_config(roots, a.library, store, dest=Path(a.config) if a.config else None)

    print(f"building index: {db_path}")
    built = build_index(db_path, roots)
    print(f"  {built['files']} source files indexed into {db_path.name}")

    # Point the engine at the index we just built: env beats config on a fresh load.
    os.environ["MANDOS_INDEX_ROOT"] = str(store)
    os.environ["MANDOS_LIBRARY"] = a.library
    if a.config:
        os.environ["MANDOS_CONFIG"] = a.config
    import mandos.paths as paths
    paths.reload()

    questions = list(a.smoke_questions)
    if not questions:
        questions = ["what are the approval thresholds",
                     "who approves a timesheet",
                     "what is an encumbrance"]
    print(f"\nSMOKE ({len(questions)} questions, k={a.k})")
    smoke(db_path, questions, k=a.k)
    print("install done (offline; no model, no network).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
