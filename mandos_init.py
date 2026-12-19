# -*- coding: utf-8 -*-
"""
mandos_init.py — the sweep.  §2.6 Session 2, deliverable 1.

    A stranger's computer  ->  a usable Mandos corpus.

    python mandos_init.py                          # offer default roots, print the plan, wait
    python mandos_init.py --roots "C:/path/a,C:/path/b"
    python mandos_init.py --yes                     # non-interactive (skips consent)
    python mandos_init.py --stats                   # what is in the store now
    python mandos_init.py --search "query" -k 5     # prove the corpus is usable

WHAT IT DOES
  1. SCOUT   walk the roots, skip junk, detect format, hash, find duplicates
  2. PLAN    print roots / file count / size / formats / estimated time
  3. CONSENT touch nothing until the user confirms — per root, one keystroke
  4. INGEST  parse, chunk with citation anchors, write to the store

DESIGN CONSTRAINTS (non-negotiable — see 2026-10-14_parallel-run-contract.md)
  * Writes ONLY under this project's own data directory (`data/sweep/`).
    No external engine is imported or written to. A shipped tool must never
    write outside its own store, and that is also the correct product
    behaviour.
  * Registers no library. `mandos_domains.json` is not touched: the nightly
    03:20 cron owns everything under its `libraries` block (single-writer rule).
  * No GPU. No embeddings. No model. BM25 term vectors only.
  * Zero network calls. The init path makes none, by construction — see
    `data/sweep/airgap_probe.py` for the audit-hook proof.
  * Idempotent: a second run inserts zero duplicate rows and zero orphaned rows.

Exit codes: 0 ok · 2 usage/config error · 3 refused (store outside data dir)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── PYTHONPATH guard (house rule: manual Python calls inherit Hermes' PYTHONPATH) ──
if "PYTHONPATH" in os.environ:
    del os.environ["PYTHONPATH"]

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STORE = DATA_DIR / "sweep"

# ── Scan policy ────────────────────────────────────────────────────────────
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".obsidian", ".trash", ".ds_store",
             "venv", ".venv", "dist", "build", ".cache", "$recycle.bin",
             "system volume information", "appdata", "windows", "onedrive"}
SKIP_FILES = {"thumbs.db", "desktop.ini", ".ds_store", "hermes-context.md",
              "~$default.rdp", ".gitignore"}
MIN_FILE_KB = 0.5
MAX_FILE_MB = 200.0          # a 500 MB video is not a document

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json",
             ".jsonl", ".yaml", ".yml", ".xml", ".html", ".htm", ".ini", ".cfg",
             ".py", ".sh", ".bat", ".ps1", ".sql", ".tex", ".bib", ".srt", ".vtt"}
DOCX_EXT, PDF_EXT, PPTX_EXT, XLSX_EXT = ".docx", ".pdf", ".pptx", ".xlsx"
SUPPORTED = TEXT_EXTS | {DOCX_EXT, PDF_EXT, PPTX_EXT, XLSX_EXT}

# Formats we deliberately decline, with the reason shown in the plan.
KNOWN_UNSUPPORTED = {
    ".zip": "archive — never decompressed (a 8 GB zip is not a document)",
    ".rar": "archive", ".7z": "archive", ".gz": "archive", ".tar": "archive",
    ".jpg": "image — no text extractor on the init path", ".jpeg": "image",
    ".png": "image", ".gif": "image", ".webp": "image", ".tif": "image", ".tiff": "image",
    ".mp4": "video", ".mov": "video", ".mkv": "video", ".avi": "video", ".wav": "audio",
    ".mp3": "audio", ".m4a": "audio",
    ".exe": "executable", ".msi": "installer", ".dll": "library",
    ".stl": "3D model", ".obj": "3D model", ".3mf": "3D model", ".step": "CAD",
    ".pptx": "",  # placeholder, replaced below
    ".ttf": "font", ".otf": "font", ".woff": "font", ".woff2": "font",
    ".db": "database — index, not corpus", ".sqlite": "database",
    ".tiktoken": "tokenizer vocab, not a document", ".skill": "packaged skill bundle",
    ".lnk": "shortcut", ".ico": "icon", ".psd": "design file",
    ".bin": "binary", ".iso": "disk image", ".torrent": "torrent",
}
KNOWN_UNSUPPORTED.pop(".pptx", None)

ANCHOR_UNIT = {PDF_EXT: "p.", DOCX_EXT: "¶", PPTX_EXT: "slide ",
               **{e: "L." for e in TEXT_EXTS}}
for _e in (".csv", ".tsv", ".json", ".jsonl"):
    ANCHOR_UNIT[_e] = "rec "

# Rough per-format throughput, MB/s of *source file* on this machine. Used only
# for the pre-flight estimate; the run log carries the measured time.
RATE_MBPS = {PDF_EXT: 1.6, DOCX_EXT: 18.0, PPTX_EXT: 12.0, XLSX_EXT: 8.0}
RATE_MBPS_DEFAULT = 25.0
CHUNK_CHARS = 5000

# Bump whenever parsing/chunking changes shape. Without this, "unchanged" is judged
# on (size, mtime) alone and a parser improvement never reaches already-indexed
# files — the index silently keeps the old, worse extraction forever.
PARSER_VERSION = 2

# ── Network guard: this module must make zero network calls ───────────────
_NET_MODULES = ("urllib", "http", "socket", "requests", "httpx", "ftplib", "smtplib")


def assert_no_network_modules() -> list[str]:
    """Anything that could open a socket, if it got imported. Should stay empty."""
    return [m for m in _NET_MODULES
            if m in sys.modules and sys.modules[m] is not None]


# ═══════════════════════════════════════════════════════════════════════════
#  Tokenizer — self-contained, so this tool has no dependency on an external
#  indexer being installed.
# ═══════════════════════════════════════════════════════════════════════════
_TOKEN_ID = re.compile(r"[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*")
_TOKEN_WORD = re.compile(r"\b[a-zA-Z]{3,}\b")
_TOKEN_NUM = re.compile(r"\b\d+\.?\d*[a-zA-Z]?\b")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in
            _TOKEN_ID.findall(text) + _TOKEN_WORD.findall(text) + _TOKEN_NUM.findall(text)]


def sha256_file(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
            read += len(block)
            if limit and read >= limit:
                break
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════════════════
#  Step 1 — SCOUT
# ═══════════════════════════════════════════════════════════════════════════
def default_roots() -> list[Path]:
    home = Path.home()
    cands = [home / "Documents", home / "Desktop", home / "Downloads", home / "OneDrive"]
    return [c for c in cands if c.is_dir()]


def scout_root(root: Path) -> dict:
    """Walk one root. Read-only. Returns files, skipped buckets, duplicate map."""
    root = root.resolve()
    files, skipped, too_big = [], defaultdict(list), []
    dirs_seen = 0

    for r, dirs, names in os.walk(root):
        dirs_seen += 1
        dirs[:] = [d for d in dirs
                   if d.lower() not in SKIP_DIRS and not d.startswith(".")]
        if dirs_seen > 60000:
            break
        for name in names:
            low = name.lower()
            p = Path(r) / name
            if low in SKIP_FILES or name.startswith("~$"):
                skipped["junk file"].append(str(p))
                continue
            try:
                st = p.stat()
            except OSError as e:
                skipped["unreadable"].append(f"{p}: {e}")
                continue
            ext = p.suffix.lower()
            if ext not in SUPPORTED:
                skipped[KNOWN_UNSUPPORTED.get(ext, f"unsupported ({ext or 'no extension'})")].append(str(p))
                continue
            kb = st.st_size / 1024
            if kb < MIN_FILE_KB:
                skipped["empty / stub (<%.1f KB)" % MIN_FILE_KB].append(str(p))
                continue
            if st.st_size > MAX_FILE_MB * 1e6:
                too_big.append({"path": str(p), "mb": round(st.st_size / 1e6, 1)})
                continue
            files.append({
                "path": str(p), "rel": str(p.relative_to(root)), "root": str(root),
                "ext": ext, "bytes": st.st_size, "mtime": int(st.st_mtime),
            })

    for f in files:
        f["sha256"] = sha256_file(Path(f["path"]))

    by_hash = defaultdict(list)
    for f in files:
        by_hash[f["sha256"]].append(f["path"])

    return {"root": str(root), "files": files, "skipped": dict(skipped),
            "too_big": too_big, "by_hash": dict(by_hash)}


def plan_summary(scouts: list[dict]) -> dict:
    files = [f for s in scouts for f in s["files"]]
    by_ext = defaultdict(lambda: {"n": 0, "bytes": 0})
    for f in files:
        by_ext[f["ext"]]["n"] += 1
        by_ext[f["ext"]]["bytes"] += f["bytes"]

    est_s = 0.0
    for ext, d in by_ext.items():
        rate = RATE_MBPS.get(ext, RATE_MBPS_DEFAULT)
        est_s += (d["bytes"] / 1e6) / rate

    dup_groups = [v for s in scouts for v in s["by_hash"].values() if len(v) > 1]
    dup_files = sum(len(g) - 1 for g in dup_groups)

    return {
        "files": len(files),
        "bytes": sum(f["bytes"] for f in files),
        "by_ext": {k: dict(v) for k, v in sorted(by_ext.items(), key=lambda kv: -kv[1]["n"])},
        "est_seconds": est_s,
        "duplicate_groups": len(dup_groups),
        "duplicate_extra_copies": dup_files,
        "duplicate_examples": [g for g in dup_groups[:5]],
        "skipped_total": sum(len(v) for s in scouts for v in s["skipped"].values()),
        "skipped_kinds": {k: len(v) for s in scouts for k, v in s["skipped"].items()},
        "too_big": [t for s in scouts for t in s["too_big"]],
    }


def print_plan(scouts: list[dict], summary: dict, store: Path, assumed_yes: bool) -> None:
    def h(n): return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"
    print("\n" + "=" * 74)
    print("  MANDOS SWEEP — PLAN  (nothing has been touched yet)")
    print("=" * 74)
    print(f"  store     : {store}")
    print(f"  files     : {summary['files']}  ({h(summary['bytes'])})")
    print(f"  est. time : {summary['est_seconds'] / 60:.1f} min  "
          f"(constant-based estimate; the real time is written to the run log)")
    print(f"  duplicates: {summary['duplicate_groups']} identical-content groups "
          f"({summary['duplicate_extra_copies']} redundant copies; all are indexed, "
          f"neither is moved or deleted)")
    print(f"  skipped   : {summary['skipped_total']} files not indexed")
    print("\n  ROOTS")
    for s in scouts:
        n, b = len(s["files"]), sum(f["bytes"] for f in s["files"])
        print(f"    {s['root']}\n      {n} documents, {h(b)}")
    print("\n  FORMATS TO INDEX")
    for ext, d in summary["by_ext"].items():
        print(f"    {ext:<8} {d['n']:>5} files   {h(d['bytes']):>10}")
    if summary["skipped_kinds"]:
        print("\n  SKIPPED (nothing moved or deleted)")
        for kind, n in sorted(summary["skipped_kinds"].items(), key=lambda kv: -kv[1]):
            print(f"    {n:>5}  {kind}")
    if summary["too_big"]:
        print("\n  TOO LARGE TO INDEX")
        for t in summary["too_big"][:10]:
            print(f"    {t['mb']:>8.1f} MB  {t['path']}")
    print("\n" + "-" * 74)
    if assumed_yes:
        print("  --yes given: proceeding without consent.")
    else:
        print("  Nothing is written until you confirm below. Ctrl-C exits.")
    print("-" * 74)


def ask_consent(scouts: list[dict]) -> list[dict]:
    """Per-root consent, one keystroke. Blank/EOF = decline."""
    keep = []
    for s in scouts:
        n = len(s["files"])
        try:
            ans = input(f"  index {s['root']}  ({n} documents)?  [y/N] ").strip().lower()
        except EOFError:
            ans = "n"
        if ans.startswith("y"):
            keep.append(s)
            print("      -> yes")
        else:
            print("      -> declined, skipped")
    return keep


# ═══════════════════════════════════════════════════════════════════════════
#  Step 2 — parse + chunk (citation anchors)
# ═══════════════════════════════════════════════════════════════════════════

class ParseResult:
    def __init__(self, text: str = "", status: str = "ok", note: str = "",
                 units: list[str] | None = None):
        self.text, self.status, self.note = text, status, note
        self.units = units or []      # per-chunk source anchor labels


_TAG_RE = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
_TAG_RE2 = re.compile(r"<[^>]+>")
_ENTITIES = {"&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"',
             "&#39;": "'", "&#x27;": "'", "&hellip;": "…", "&mdash;": "—", "&ndash;": "–"}


def strip_markup_line(line: str) -> str:
    """Drop tags from one line of HTML/XML, keeping the line's own number valid.

    Anchors must point at real lines in the user's file, so the markup is stripped
    per line rather than by re-serialising the document.
    """
    s = _TAG_RE2.sub("", line)
    for k, v in _ENTITIES.items():
        s = s.replace(k, v)
    return re.sub(r"[ \t]+", " ", s).strip()


def parse_document(path: Path) -> ParseResult:
    ext = path.suffix.lower()
    if ext in TEXT_EXTS:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return ParseResult(status="error", note=str(e))
        markup = ext in (".html", ".htm", ".xml")
        if markup:
            raw = _TAG_RE.sub(" ", raw)
        kept = []
        for n, line in enumerate(raw.splitlines(), 1):
            s = strip_markup_line(line) if markup else line
            if markup and not s:
                continue
            kept.append((n, s))
        return ParseResult(text="\n".join(s for _, s in kept),
                           units=[f"L.{n}" for n, _ in kept])
    if ext == PDF_EXT:
        try:
            import fitz
        except ImportError:
            return ParseResult(status="no_parser", note="pymupdf not installed")
        try:
            doc = fitz.open(str(path))
        except Exception as e:
            return ParseResult(status="error", note=str(e))
        parts, units, blank = [], [], 0
        for i, page in enumerate(doc):
            t = page.get_text()
            parts.append(t)
            units.append(f"p.{i + 1}")
            if not t.strip():
                blank += 1
        doc.close()
        text = "\n".join(parts)
        if not text.strip():
            return ParseResult(status="no_text_layer",
                               note=f"{len(units)} page(s), 0 chars extracted — image-only scan")
        return ParseResult(text=text, units=units,
                           note=f"{blank}/{len(units)} pages had no text")
    if ext == DOCX_EXT:
        try:
            import docx
        except ImportError:
            return ParseResult(status="no_parser", note="python-docx not installed")
        try:
            d = docx.Document(str(path))
        except Exception as e:
            return ParseResult(status="error", note=str(e))
        paras = [p.text for p in d.paragraphs]
        for tbl in d.tables:
            for row in tbl.rows:
                paras.append(" | ".join(c.text for c in row.cells))
        return ParseResult(text="\n".join(paras),
                           units=[f"¶{i + 1}" for i in range(len(paras))])
    if ext == PPTX_EXT:
        try:
            from pptx import Presentation
        except ImportError:
            return ParseResult(status="no_parser", note="python-pptx not installed")
        try:
            prs = Presentation(str(path))
        except Exception as e:
            return ParseResult(status="error", note=str(e))
        parts, units = [], []
        for i, slide in enumerate(prs.slides):
            buf = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    buf.append(shape.text_frame.text)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                buf.append(slide.notes_slide.notes_text_frame.text)
            parts.append("\n".join(buf))
            units.append(f"slide {i + 1}")
        return ParseResult(text="\n\n".join(parts), units=units)
    if ext == XLSX_EXT:
        try:
            import openpyxl
        except ImportError:
            return ParseResult(status="no_parser", note="openpyxl not installed")
        try:
            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        except Exception as e:
            return ParseResult(status="error", note=str(e))
        rows = []
        for ws in wb.worksheets:
            for r in ws.iter_rows(values_only=True):
                if r and any(c is not None for c in r):
                    rows.append(f"[{ws.title}] " + " | ".join("" if c is None else str(c) for c in r))
        wb.close()
        return ParseResult(text="\n".join(rows),
                           units=[f"rec {i + 1}" for i in range(len(rows))])
    return ParseResult(status="unsupported", note=f"no parser for {ext}")


def title_boost(source_path: str, repeats: int = 3) -> str:
    stem = Path(source_path).stem
    title = re.sub(r"[-_]", " ", stem)
    words = re.sub(r"[-_]", " ", " ".join(Path(p).stem
                                           for p in re.split(r"[/\\]", source_path) if p))
    return (f"{title} " * repeats).strip() + "\n" + words


def chunk_document(path: Path, content: str, units: list[str]) -> list[dict]:
    boost = title_boost(str(path))
    unit = ANCHOR_UNIT.get(path.suffix.lower(), "part ")
    body = content.strip()
    if not body:
        return []

    if len(body) <= CHUNK_CHARS:
        anchor = units[0] if units else "1"
        last = units[-1] if units else "1"
        span = anchor if anchor == last else f"{anchor}-{last.split('.')[-1].rjust(len(anchor.split('.')[-1]))}"
        return [{"ordinal": 0, "heading": span, "text": boost + "\n" + body}]

    chunks, current, cur_start, cur_end, idx = [], "", None, None, 0
    for para in body.split("\n\n"):
        if len(current) + len(para) > CHUNK_CHARS and current:
            chunks.append({"ordinal": idx, "heading": _span(unit, cur_start, cur_end, idx),
                           "text": boost + "\n" + current.strip()})
            idx += 1
            current = para
        else:
            current += ("\n\n" + para) if current else para
        cur_start, cur_end = None, None
    if current.strip():
        chunks.append({"ordinal": idx, "heading": f"{unit}{idx + 1}",
                       "text": boost + "\n" + current.strip()})
    return chunks


def _span(unit: str, start, end, idx) -> str:
    if start is None:
        return f"{unit}{idx + 1}"
    return f"{unit}{start}-{idx + 1}"


# ═══════════════════════════════════════════════════════════════════════════
#  Step 3 — STORE (own SQLite + FTS5, under data/sweep/)
# ═══════════════════════════════════════════════════════════════════════════
SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    id       TEXT PRIMARY KEY,
    path     TEXT NOT NULL,
    root     TEXT NOT NULL,
    rel      TEXT NOT NULL,
    ext      TEXT NOT NULL,
    bytes    INTEGER,
    mtime    INTEGER,
    sha256   TEXT,
    ord      INTEGER,
    heading  TEXT,
    text     TEXT
);
CREATE INDEX IF NOT EXISTS idx_docs_path ON docs(path);
CREATE INDEX IF NOT EXISTS idx_docs_sha  ON docs(sha256);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    doc_id UNINDEXED,
    title,
    body,
    tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


class Store:
    def __init__(self, store_dir: Path):
        self.dir = store_dir.resolve()
        _assert_store_location(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "sweep_index.db"
        self.manifest_path = self.dir / "sweep_manifest.json"
        self.log_path = self.dir / "sweep_log.jsonl"
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.executescript(SCHEMA)
        self.manifest = (json.loads(self.manifest_path.read_text(encoding="utf-8"))
                         if self.manifest_path.is_file() else {})

    def save_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1, sort_keys=True),
                                      encoding="utf-8")

    def delete_path(self, path: str) -> int:
        ids = [r[0] for r in self.conn.execute("SELECT id FROM docs WHERE path=?", (path,))]
        for did in ids:
            self.conn.execute("DELETE FROM fts WHERE doc_id=?", (did,))
        self.conn.execute("DELETE FROM docs WHERE path=?", (path,))
        self.conn.execute("DELETE FROM fts WHERE doc_id LIKE ?", (path + "#%",))
        return len(ids)

    def insert_chunks(self, doc: dict, chunks: list[dict]) -> None:
        for ch in chunks:
            did = doc["path"] if ch["ordinal"] == 0 else f"{doc['path']}#{ch['ordinal']}"
            self.conn.execute(
                "INSERT INTO docs (id,path,root,rel,ext,bytes,mtime,sha256,ord,heading,text) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (did, doc["path"], doc["root"], doc["rel"], doc["ext"], doc["bytes"],
                 doc["mtime"], doc["sha256"], ch["ordinal"], ch["heading"], ch["text"]))
            self.conn.execute("INSERT INTO fts (doc_id,title,body) VALUES (?,?,?)",
                              (did, title_boost(doc["path"]), ch["text"]))

    def counts(self) -> dict:
        docs = self.conn.execute("SELECT COUNT(DISTINCT path) FROM docs").fetchone()[0]
        rows = self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        fts = self.conn.execute("SELECT COUNT(*) FROM fts").fetchone()[0]
        return {"docs": docs, "rows": rows, "fts_rows": fts, "manifest": len(self.manifest)}

    def search(self, query: str, k: int = 5) -> list[dict]:
        terms = tokenize(query)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms[:40])
        rows = self.conn.execute(
            "SELECT f.doc_id, d.path, d.heading, snippet(fts,2,'[',']','…',12), "
            "       bm25(fts, 0.0, 8.0, 1.0) AS score "
            "FROM fts f JOIN docs d ON d.id = f.doc_id "
            "WHERE fts MATCH ? ORDER BY score LIMIT ?", (match, k)).fetchall()
        return [{"id": r[0], "path": r[1], "anchor": r[2], "snippet": r[3],
                 "score": round(-r[4], 3)} for r in rows]

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


def _assert_store_location(store_dir: Path) -> None:
    """B4: the store must live under this project's own data directory."""
    try:
        store_dir.relative_to(DATA_DIR.resolve())
    except ValueError:
        sys.exit(f"REFUSED: store {store_dir} is outside {DATA_DIR} — B4 says the sweep\n"
                 f"writes only under the project's own data directory. Nothing was written.")


# ═══════════════════════════════════════════════════════════════════════════
#  Ingest driver
# ═══════════════════════════════════════════════════════════════════════════
def ingest(scouts: list[dict], store: Store, verbose: bool = True) -> dict:
    files = [f for s in scouts for f in s["files"]]
    files.sort(key=lambda f: f["path"])
    known = set(store.manifest.keys())
    seen = set()
    stats = defaultdict(int)
    notes = defaultdict(list)
    t0 = time.time()

    for i, f in enumerate(files, 1):
        path = f["path"]
        seen.add(path)
        prev = store.manifest.get(path)
        unchanged = (prev and prev.get("size") == f["bytes"] and prev.get("mtime") == f["mtime"]
                     and prev.get("sha256") == f["sha256"] and prev.get("status") == "ok"
                     and prev.get("parser_version") == PARSER_VERSION)
        if unchanged:
            stats["unchanged"] += 1
            continue

        if prev:
            store.delete_path(path)

        res = parse_document(Path(path))
        if res.status != "ok" or not res.text.strip():
            stats["not_indexed"] += 1
            notes[res.status].append(f"{path} — {res.note}")
            store.manifest[path] = {"size": f["bytes"], "mtime": f["mtime"],
                                    "sha256": f["sha256"], "status": res.status,
                                    "chunks": 0, "note": res.note,
                                    "parser_version": PARSER_VERSION}
            stats["new" if not prev else "changed"] += 0
            continue

        chunks = chunk_document(Path(path), res.text, res.units)
        if not chunks:
            stats["not_indexed"] += 1
            notes["empty_after_chunking"].append(path)
            store.manifest[path] = {"size": f["bytes"], "mtime": f["mtime"],
                                    "sha256": f["sha256"], "status": "empty", "chunks": 0,
                                    "parser_version": PARSER_VERSION}
            continue

        store.insert_chunks(f, chunks)
        store.manifest[path] = {"size": f["bytes"], "mtime": f["mtime"], "sha256": f["sha256"],
                                "status": "ok", "chunks": len(chunks), "note": res.note,
                                "parser_version": PARSER_VERSION}
        stats["new" if prev is None else "changed"] += 1
        stats["chunks"] += len(chunks)
        if verbose and i % 25 == 0:
            print(f"    … {i}/{len(files)}")

    # prune: indexed rows whose file is gone or now excluded
    pruned = 0
    for path in sorted(known - seen):
        if store.manifest.get(path, {}).get("status") == "ok":
            store.delete_path(path)
            pruned += 1
        store.manifest.pop(path, None)

    store.conn.commit()
    store.save_manifest()
    elapsed = time.time() - t0

    run = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "roots": [s["root"] for s in scouts],
        "files_seen": len(files),
        "new": stats["new"], "changed": stats["changed"], "unchanged": stats["unchanged"],
        "not_indexed": stats["not_indexed"], "chunks_written": stats["chunks"],
        "pruned": pruned, "seconds": round(elapsed, 2),
        "network_calls": 0,
        "not_indexed_reasons": {k: len(v) for k, v in notes.items()},
        "not_indexed_detail": {k: v[:20] for k, v in notes.items()},
    }
    with store.log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run) + "\n")
    return run


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════
def cmd_stats(store: Store) -> int:
    c = store.counts()
    orphans = []
    for path, m in store.manifest.items():
        if m.get("status") == "ok" and not Path(path).exists():
            orphans.append(path)
    dup = store.conn.execute(
        "SELECT sha256, COUNT(DISTINCT path) n FROM docs GROUP BY sha256 HAVING n>1 "
        "ORDER BY n DESC LIMIT 5").fetchall()
    print(json.dumps({**c, "orphaned_manifest_entries": len(orphans),
                      "top_duplicate_groups": [{"sha256": d[0][:12], "copies": d[1]} for d in dup]},
                     indent=2))
    if store.log_path.is_file():
        runs = [json.loads(l) for l in store.log_path.read_text(encoding="utf-8").splitlines() if l]
        print(f"runs logged: {len(runs)}  (last: {runs[-1]['at']}, "
              f"new={runs[-1]['new']} changed={runs[-1]['changed']} unchanged={runs[-1]['unchanged']})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Mandos sweep — a stranger's folder to a usable corpus.")
    ap.add_argument("--roots", help="comma-separated roots; default = Documents, Desktop, Downloads, OneDrive")
    ap.add_argument("--store", default=str(DEFAULT_STORE), help=f"store dir (default {DEFAULT_STORE})")
    ap.add_argument("--yes", action="store_true", help="skip consent (non-interactive)")
    ap.add_argument("--stats", action="store_true", help="print store stats and exit")
    ap.add_argument("--search", metavar="QUERY", help="query the swept corpus and exit")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="machine-readable plan")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit; writes nothing")
    args = ap.parse_args(argv)

    store = None
    if args.stats or args.search:
        store = Store(Path(args.store))
    if args.stats or args.search:
        if args.stats:
            return cmd_stats(store)
        for hit in store.search(args.search, args.k):
            print(f"{hit['score']:>7.3f}  {hit['path']}  [{hit['anchor']}]\n         {hit['snippet']}")
        return 0

    roots = ([Path(p.strip()) for p in args.roots.split(",") if p.strip()]
             if args.roots else default_roots())
    bad = [r for r in roots if not r.is_dir()]
    if bad:
        print(f"not a directory: {', '.join(str(b) for b in bad)}", file=sys.stderr)
        return 2
    if not roots:
        print("no roots to scan (no Documents/Desktop/Downloads/OneDrive found)", file=sys.stderr)
        return 2

    t0 = time.time()
    print(f"scouting {len(roots)} root(s)…")
    scouts = [scout_root(r) for r in roots]
    summary = plan_summary(scouts)

    if args.json or args.dry_run:
        print(json.dumps({"roots": [s["root"] for s in scouts], **summary}, indent=2))
    if not args.json:
        print_plan(scouts, summary, store.dir if store else Path(args.store).resolve(), args.yes)
    if args.dry_run:
        print("\n  --dry-run: nothing written.")
        return 0

    if summary["files"] == 0:
        print("nothing to index.")
        return 0

    if not args.yes:
        scouts = ask_consent(scouts)
        if not scouts:
            print("all roots declined — nothing written.")
            return 0
        try:
            if not input("  confirm ingest?  [y/N] ").strip().lower().startswith("y"):
                print("  not confirmed — nothing written.")
                return 0
        except EOFError:
            print("  no confirmation — nothing written.")
            return 0

    print(f"\ningesting…")
    store = Store(Path(args.store))
    run = ingest(scouts, store)
    net = assert_no_network_modules()
    after = store.counts()

    print("\n" + "=" * 74)
    print("  SWEEP RESULT")
    print("=" * 74)
    print(f"  new {run['new']} · changed {run['changed']} · unchanged {run['unchanged']} · "
          f"not indexed {run['not_indexed']} · pruned {run['pruned']}")
    print(f"  chunks written: {run['chunks_written']}   rows now: {after['rows']}   "
          f"docs now: {after['docs']}")
    print(f"  elapsed: {run['seconds']}s  (plan total {time.time() - t0:.1f}s)")
    if run["not_indexed_reasons"]:
        print("  not indexed, by reason:")
        for k, n in run["not_indexed_reasons"].items():
            print(f"    {n:>5}  {k}")
        for k, v in run["not_indexed_detail"].items():
            for line in v[:3]:
                print(f"           e.g. {line}")
    print(f"  network-triggering modules imported: {net or 'none'}")
    print(f"  store: {store.dir}")
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
