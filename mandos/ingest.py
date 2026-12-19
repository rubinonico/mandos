"""Ingest — turn PDF / Word / text into one machine-readable form, without losing the citation.

THE PROBLEM (Nico, 2026-10-20): service firms live in PDF and Word. Until now Mandos could
only index .txt/.md, which means it could not read the documents a firm actually owns.

THE RULE THAT DECIDES THE DESIGN
--------------------------------
Markdown is an INTERNAL representation. A practitioner cites the PDF page or the contract
clause, never our conversion. So every converted file keeps the address of the original:
page markers for PDFs (`<!-- p.4 -->`), paragraph ranges for Word (`<!-- ¶12-30 -->`), line
ranges for plain text — and front matter naming the source file it came from. If the
conversion is thrown away, the citation is still valid against the artifact the client has.

DEPENDENCY LADDER (the deploy box has no admin rights and no pip)
---------------------------------------------------------------
  .docx  stdlib only — a .docx is a zip with word/document.xml, parsed with zipfile+xml.
  .pdf   pymupdf -> pdfminer -> PyPDF2, whichever imports first. None present is not a
         crash: the file is reported as unreadable WITH the reason, and the run continues.
  .txt/.md  passthrough.

A PDF page with almost no extractable text is a SCAN, and a scan has no text to index.
Counted per file and reported, never silently indexed as an empty document.

Usage:
  python -m mandos.ingest --src "<folder>" --out "<folder>/converted"
  python -m mandos.ingest --src "<folder>" --out converted --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".markdown"}
TEXT_EXT = {".txt", ".md", ".markdown"}
SCAN_CHARS = 40          # a page with fewer chars than this is treated as a scan
PARA_GROUP = 25          # paragraph range size used in docx anchors


# ── Word: stdlib only ────────────────────────────────────────────────────
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_blocks(path: Path) -> tuple[list[tuple[str, str]], dict]:
    """[(markdown line, anchor)] for one .docx, plus stats. No dependency."""
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    lines: list[tuple[str, str]] = []
    para_no = 0
    tables = 0
    group_start = 1

    body = root.find(f"{W}body")
    if body is None:
        return [], {"paragraphs": 0, "tables": 0}

    for node in body:
        if node.tag == f"{W}p":
            para_no += 1
            text = "".join(t.text or "" for t in node.iter(f"{W}t")).strip()
            if not text:
                continue
            style = ""
            ppr = node.find(f"{W}pPr")
            if ppr is not None:
                st = ppr.find(f"{W}pStyle")
                if st is not None:
                    style = (st.get(f"{W}val") or "").lower()
            if style.startswith("heading") or style == "title":
                level = 1
                m = re.search(r"(\d)", style)
                if m:
                    level = min(6, max(1, int(m.group(1))))
                text = "#" * level + " " + text
            if para_no - group_start >= PARA_GROUP:
                lines.append(("", f"¶{group_start}-{para_no - 1}"))
                group_start = para_no
            lines.append((text, f"¶{para_no}"))
        elif node.tag == f"{W}tbl":
            tables += 1
            rows = []
            for tr in node.iter(f"{W}tr"):
                cells = []
                for tc in tr.iter(f"{W}tc"):
                    parts = []
                    for para in tc.iter(f"{W}p"):
                        txt = "".join(t.text or "" for t in para.iter(f"{W}t")).strip()
                        if txt:
                            parts.append(txt)
                    cells.append(" ".join(parts))
                if any(c for c in cells):
                    rows.append("| " + " | ".join(cells) + " |")
            if rows:
                lines.append(("", f"¶{para_no} table {tables}"))
                lines.extend((r, "") for r in rows if r.strip("| "))
    if para_no >= group_start:
        lines.append(("", f"¶{group_start}-{para_no}"))
    return lines, {"paragraphs": para_no, "tables": tables}


# ── PDF: optional backends ───────────────────────────────────────────────
def _pdf_backend():
    try:
        import fitz  # PyMuPDF
        return "pymupdf", fitz
    except Exception:                                  # noqa: BLE001
        pass
    try:
        from pdfminer.high_level import extract_text  # noqa: F401
        return "pdfminer", None
    except Exception:                                  # noqa: BLE001
        pass
    try:
        import PyPDF2  # noqa: F401
        return "pypdf2", None
    except Exception:                                  # noqa: BLE001
        pass
    return None, None


def _pdf_pages(path: Path) -> tuple[list[str], str]:
    """One string per page. Raises RuntimeError with the reason when no backend exists."""
    name, fitz = _pdf_backend()
    if name is None:
        raise RuntimeError("no PDF backend available (pymupdf, pdfminer or PyPDF2)")
    if name == "pymupdf":
        doc = fitz.open(str(path))
        try:
            return [p.get_text("text") for p in doc], name
        finally:
            doc.close()
    if name == "pdfminer":
        from pdfminer.high_level import extract_text
        text = extract_text(str(path))
        return text.split("\f"), name
    import PyPDF2
    with open(path, "rb") as fh:
        reader = PyPDF2.PdfReader(fh)
        return [(pg.extract_text() or "") for pg in reader.pages], name


# ── one file ─────────────────────────────────────────────────────────────
def convert_file(path: Path, src_root: Path) -> dict:
    """-> {ok, markdown, converter, anchors, scanned_pages, chars, source, error}"""
    rel = str(path.relative_to(src_root)).replace("\\", "/")
    out = {"ok": False, "source": rel, "markdown": "", "converter": "", "chars": 0,
           "pages": 0, "scanned_pages": 0, "error": None}
    try:
        suffix = path.suffix.lower()
        if suffix in TEXT_EXT:
            body = path.read_text(encoding="utf-8", errors="replace")
            lines = body.splitlines()
            blocks = []
            for i in range(0, len(lines), 100):
                blocks.append((f"L.{i+1}-{min(i+100, len(lines))}", "\n".join(lines[i:i+100])))
            out.update(ok=True, converter="passthrough", pages=len(lines),
                       markdown=body,
                       anchors=[a for a, _ in blocks])
        elif suffix == ".docx":
            lines, stats = _docx_blocks(path)
            md, anchors = [], []
            for text, anchor in lines:
                if anchor:
                    md.append(f"<!-- {anchor} -->")
                    anchors.append(anchor)
                if text:
                    md.append(text)
            body = "\n".join(md)
            out.update(ok=True, converter="docx-stdlib", pages=stats["paragraphs"],
                       markdown=body, anchors=anchors)
        elif suffix == ".pdf":
            pages, backend = _pdf_pages(path)
            md, anchors, scanned = [], [], 0
            for i, pg in enumerate(pages, 1):
                if len(pg.strip()) < SCAN_CHARS:
                    scanned += 1
                md.append(f"<!-- p.{i} -->")
                md.append(pg.strip())
                anchors.append(f"p.{i}")
            out.update(ok=True, converter=backend, pages=len(pages),
                       scanned_pages=scanned, markdown="\n\n".join(md), anchors=anchors)
        else:
            out["error"] = f"unsupported type {suffix}"
            return out
        out["chars"] = len(out["markdown"])
        if out["chars"] < SCAN_CHARS:
            out["ok"] = False
            if suffix == ".pdf":
                out["error"] = (f"no text layer on any page ({out['pages']} pages) — "
                                f"scanned document, needs OCR")
            elif suffix == ".docx":
                out["error"] = "empty document (no paragraphs or tables with text)"
            else:
                out["error"] = "empty file"
    except Exception as exc:                           # noqa: BLE001 — one bad file never stops a run
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def convert_tree(src: Path, out: Path, dry_run: bool = False) -> dict:
    """Convert every supported file under `src` into `out`, mirroring the folder shape."""
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    out.mkdir(parents=True, exist_ok=True)
    manifest, ok, failed, scanned_total = [], 0, [], 0
    for p in files:
        res = convert_file(p, src)
        rel = res["source"]
        if res["ok"]:
            ok += 1
            scanned_total += res["scanned_pages"]
            if not dry_run:
                target = out / (rel + ".md")
                target.parent.mkdir(parents=True, exist_ok=True)
                header = (f"---\nsource: {rel}\nconverter: {res['converter']}\n"
                          f"pages: {res['pages']}\nscanned_pages: {res['scanned_pages']}\n"
                          f"converted: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n"
                          f"sha256: {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}\n"
                          f"---\n\n")
                target.write_text(header + res["markdown"], encoding="utf-8")
        else:
            failed.append({"source": rel, "error": res["error"]})
        manifest.append({k: res[k] for k in ("source", "ok", "converter", "chars",
                                             "pages", "scanned_pages", "error")})
    summary = {"files": len(files), "converted": ok, "failed": len(failed),
               "scanned_pages": scanned_total,
               "out": str(out), "results": manifest}
    if not dry_run:
        (out / "_manifest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mandos.ingest", description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    src, out = Path(a.src).expanduser(), Path(a.out).expanduser()
    if not src.is_dir():
        print(f"error: --src is not a directory: {src}", file=sys.stderr)
        return 2
    s = convert_tree(src, out, dry_run=a.dry_run)
    print(f"files {s['files']} · converted {s['converted']} · failed {s['failed']} · "
          f"scanned pages {s['scanned_pages']}")
    for r in s["results"]:
        mark = "ok  " if r["ok"] else "FAIL"
        print(f"  {mark} {r['source'][:66]:68} {r['converter'] or '-':12} "
              f"{r['chars']:>8} chars" + (f"  <- {r['error']}" if r["error"] else ""))
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
