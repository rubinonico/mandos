"""Entity corpus — a firm's OWN documents, deliberately on a different ladder.

WHY THIS IS NOT "MORE CORPUS"
-----------------------------
A solo tax firm needs two things that look identical to a search index and are nothing
alike to a practitioner:

  * **authority corpus** — the Code, regulations, guidance. Ordered by legal weight.
    A regulation loses to a statute; guidance loses to both.
  * **entity corpus** — NDAs, engagement letters, leases, memos, client correspondence.
    Ordered by *fact*: an executed copy beats a draft, an amendment beats the original.
    None of it is law, and no amount of it can outrank a statute.

Merging them into one index with one "authority tier" field is a category error. It would
let an engagement letter rank as "authority", bury § 6694 under a firm's own boilerplate,
and — worst — let the system present a contract clause as if it were the law. That is the
exact confident-wrong-answer failure this product exists to prevent.

So: separate indexes (separate term statistics, no contamination), separate handles,
separate citation format, and `search(scope=...)` never interleaves the two. `scope="both"`
returns two LANES with the ladder stated for each.

Entity hits carry:
  corpus_class = "entity"
  instrument   = nda | engagement_letter | policy | lease | memo | document
  executed     = date found in the text, or null  (never guessed)
  handle       = FIRM/<doc-id> L.<start>-<end>
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path

SUPPORTED = {".txt", ".md"}
CHUNK = 1200
OVERLAP = 150

ISO_DATE = re.compile(r"\b(19|20)\d{2}-\d{2}-\d{2}\b")
DOCTYPE_HINTS = [
    ("nda", ("nda", "non-disclosure", "nondisclosure", "confidentiality agreement")),
    ("engagement_letter", ("engagement letter", "letter of engagement")),
    ("lease", ("lease", "tenancy")),
    ("policy", ("policy", "procedure", "sop")),
    ("memo", ("memo", "memorandum")),
]


def front_matter(text: str) -> dict:
    """The small `key: value` block mandos.ingest writes at the top of a converted file.

    It names the ORIGINAL artifact, because a citation must point at what the client holds
    (their PDF page, their contract clause), never at our markdown.
    """
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    out = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def doc_id(path: Path) -> str:
    stem = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    return stem


def guess_doctype(path: Path, text: str) -> str:
    """Filename first, then the title line, then the body.

    MEASURED (2026-10-19): scanning 600 chars of body first classified an internal memo as
    an `engagement_letter`, because the memo *mentioned* engagement letters. A document's
    kind comes from what it IS (name, title), never from what it talks about.
    """
    # Separators are normalised before matching: the hints are phrases ("engagement
    # letter") while filenames are usually joined ("engagement_letter_jones"). Without
    # this, a file with no title line fell through to 'document'.
    stem = re.sub(r"[\s_\-]+", " ", path.stem.lower())
    for kind, hints in DOCTYPE_HINTS:
        if any(h in stem for h in hints):
            return kind
    title = " ".join(text.strip().splitlines()[0].split()).lower() if text.strip() else ""
    for kind, hints in DOCTYPE_HINTS:
        if any(h in title for h in hints):
            return kind
    head = text[:300].lower()
    for kind, hints in DOCTYPE_HINTS:
        if any(h in head for h in hints):
            return kind
    return "document"


def find_date(text: str) -> str | None:
    m = ISO_DATE.search(text)
    return m.group(0) if m else None      # never inferred from "last spring" etc.


def _chunks(text: str):
    """Paragraph-aware chunks with an overlap, and the 1-based line range of each."""
    lines = text.split("\n")
    buf, start, size, out = [], 1, 0, []
    for i, line in enumerate(lines, 1):
        buf.append(line)
        size += len(line) + 1
        if size >= CHUNK:
            out.append((start, i, "\n".join(buf)))
            # keep an overlap tail so a clause split across the boundary survives
            tail, acc, j = [], 0, len(buf) - 1
            while j > 0 and acc < OVERLAP:
                acc += len(buf[j]) + 1
                tail.insert(0, buf[j])
                j -= 1
            buf, start, size = tail, max(1, i - len(tail) + 1), acc
    if buf:
        out.append((start, len(lines), "\n".join(buf)))
    return out


def index_path(domain: str, tenant: str = "default") -> Path:
    """The entity index for ONE domain. Two clients must never share this file.

    MEASURED BUG (2026-10-20 audit): the first version wrote every client's documents to
    `<vault>/entity_index.db`. A second onboarding overwrote the first, so `scope="entity"`
    for the canon client returned the tax firm's NDAs. One file per DOMAIN fixed that.
    TENANCY (same day): a domain can hold several clients — one law firm's NDAs must never
    reach another's — so the file is per (domain, tenant). The double underscore keeps the
    two parts separable when parsing a path back.
    """
    safe = re.sub(r"[^a-z0-9_-]+", "-", (domain or "default").lower()).strip("-") or "default"
    who = re.sub(r"[^a-z0-9_-]+", "-", (tenant or "default").lower()).strip("-") or "default"
    from mandos.paths import VAULT_PATH
    return VAULT_PATH() / f"entity_index_{safe}__{who}.db"


def build_index(src: Path, db: Path) -> dict:
    """(Re)build the entity index. Deterministic, stdlib, no model, no network."""
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    conn = sqlite3.connect(str(tmp))
    conn.executescript("""
        CREATE TABLE docs (id INTEGER PRIMARY KEY, path TEXT UNIQUE, docid TEXT, name TEXT,
                           instrument TEXT, executed TEXT, chars INTEGER, sha TEXT, mtime REAL);
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(docid UNINDEXED, name, body, tokenize='unicode61');
    """)
    total = 0
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:                              # noqa: BLE001
            continue
        # A converted file declares its original in front matter; that is what is cited.
        fm = front_matter(text)
        source = fm.get("source") or str(p.relative_to(src)).replace("\\", "/")
        src_name = Path(source)
        did = doc_id(src_name)
        mtime = p.stat().st_mtime
        conn.execute("INSERT OR REPLACE INTO docs(path, docid, name, instrument, executed, chars, sha, mtime)"
                     " VALUES (?,?,?,?,?,?,?,?)",
                     (source, did, src_name.stem,
                      guess_doctype(src_name, text), find_date(text), len(text),
                      hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16], mtime))
        for a, b, body in _chunks(text):
            conn.execute("INSERT INTO fts(docid, name, body) VALUES (?,?,?)",
                         (did, f"{src_name.stem} L.{a}-{b}", body))
            total += 1
    from datetime import datetime, timezone
    built_at = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("built_at", built_at))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("documents", str(len(files))))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", ("chunks", str(total)))
    conn.commit()
    conn.close()
    tmp.replace(db)
    return {"documents": len(files), "chunks": total, "db": str(db), "built_at": built_at}


def search(db: Path, question: str, k: int = 8) -> list[dict]:
    """BM25 over the firm's own documents. Returns entity-class hits only."""
    if not db.exists():
        return []
    terms = [t for t in re.findall(r"[a-z0-9§\.\-]+", question.lower()) if len(t) > 2]
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in terms[:12])
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT f.docid, f.name, snippet(f.fts, 2, '[', ']', '…', 22) AS snip,"
            "       bm25(f.fts) AS score, d.instrument, d.executed, d.path"
            "  FROM fts f LEFT JOIN docs d ON d.docid = f.docid"
            " WHERE fts MATCH ? ORDER BY score LIMIT ?", (match, k)).fetchall()
    except Exception:                                  # noqa: BLE001 — never fail a query
        rows = []
    finally:
        conn.close()
    out = []
    for r in rows:
        span = r["name"].split(" L.")[-1]
        out.append({
            "handle": f"FIRM/{r['docid']} L.{span}",
            "corpus_class": "entity",
            "instrument": r["instrument"] or "document",
            "executed": r["executed"],
            "path": r["path"], "title": r["name"],
            "score": round(-float(r["score"]), 4),
            "snippet": r["snip"],
            "anchor": f"L.{span}",
            # an instrument is a FACT, not an authority: it has no tier and no rank,
            # and it can never outrank a statute.
            "tier": None, "class": "instrument", "rank": None,
        })
    return out


def index_meta(db: Path) -> dict:
    """Read metadata from an entity index db. Returns {} if db doesn't exist."""
    if not db.exists():
        return {}
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT key, value FROM meta").fetchall()
        meta = {r["key"]: r["value"] for r in rows}
    except Exception:
        meta = {}
    finally:
        conn.close()
    from datetime import datetime, timezone
    built_at = meta.get("built_at")
    age = None
    if built_at:
        try:
            bt = datetime.fromisoformat(built_at)
            age = (datetime.now(timezone.utc) - bt).days
        except Exception:
            pass
    return {
        "index_built_at": built_at,
        "index_age_days": age,
        "documents": int(meta.get("documents", 0)),
        "chunks": int(meta.get("chunks", 0)),
    }
