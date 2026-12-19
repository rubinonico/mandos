"""Append-only record of every answer the engine gave.

WHY
    Two different questions, one file. A professional asks "prove what it told me and
    when"; an engineer asks "did the corpus move under this claim?" Both are answered by
    one line: the question, the passages and their anchors, the corpus vintage, the
    timestamp, and a sha256 over the passages.

RULES
    * Append-only. Nothing rewrites a past record.
    * One file per (domain, tenant). Tenant isolation is structural here too: a mismatch
      between the tenant argument and the target path is an error, never a merge.
    * The hash covers path+anchor+SORTED text, so a reordered result is the same evidence
      while a changed passage is not.
    * Failures are silent to the caller but never silent in the file: a record is written
      even when the engine refused, because 'it refused' is also evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "evidence"


def default_path(domain: str, tenant: str) -> Path:
    return BASE / domain / f"{tenant}.jsonl"


def _hash(passages: list[dict]) -> str:
    blob = "\n".join(
        f"{p.get('path','')}|{p.get('anchor','')}|{' '.join((p.get('text') or '').split())}"
        for p in sorted(passages, key=lambda x: (x.get("path") or "", x.get("anchor") or "")))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def record(question: str, result: dict, tenant: str = "default", *,
           path: Path | None = None, vintage: str | None = None,
           outcome: str | None = None,
           purpose: str | None = None, run_id: str | None = None) -> dict:
    """Append one record. Returns it. Raises ValueError on a tenant/path mismatch.

    `purpose` resolves to the MANDOS_EVIDENCE_PURPOSE environment variable when not passed
    explicitly, else to "query". Probe and evaluation runs MUST set that variable: without it their
    rows are labelled "query", and `--purpose query` then returns evaluation traffic as if it were
    real user queries — which is worse than having no field at all, because the filter's answer
    looks authoritative and is wrong.
    """
    purpose = purpose or os.environ.get("MANDOS_EVIDENCE_PURPOSE") or "query"
    domain = result.get("domain") or "default"
    path = Path(path) if path else default_path(domain, tenant)
    stem = path.stem
    if stem != tenant:
        raise ValueError(f"tenant {tenant!r} does not match record file {path.name!r} — "
                         "refusing to write one client's evidence into another's file")
    passages = result.get("passages") or []
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": question,
        "domain": domain,
        "tenant": tenant,
        "vintage": vintage,
        "outcome": outcome or ("refused" if not passages else "returned"),
        "count": len(passages),
        "purpose": purpose,
        "run_id": run_id,
        "anchors": [p.get("anchor") for p in passages],
        "paths": [p.get("path") for p in passages],
        "passages_sha256": _hash(passages),
        "engine_tier": result.get("tier"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return rec


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mandos.evidence")
    ap.add_argument("--domain", default="default")
    ap.add_argument("--tenant", default="default")
    ap.add_argument("--out", help="write a JSON array here instead of printing")
    ap.add_argument("--purpose", default=None,
                    help="filter rows by purpose; rows with no purpose key are excluded "
                         "and counted separately as 'unknown'")
    a = ap.parse_args(argv)
    f = default_path(a.domain, a.tenant)
    if not f.is_file():
        print(f"no record at {f}")
        return 1
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.purpose:
        filtered = [r for r in rows if r.get("purpose") == a.purpose]
        unknown = [r for r in rows if "purpose" not in r]
        blob = json.dumps(filtered, indent=1, ensure_ascii=False)
        note = f"# {len(filtered)} {a.purpose} rows · {len(unknown)} pre-boundary rows excluded (no purpose key)"
        if a.out:
            Path(a.out).write_text(blob, encoding="utf-8")
            print(f"{len(filtered)} records -> {a.out}")
            print(note)
        else:
            print(blob)
            print(note)
        return 0
    blob = json.dumps(rows, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(blob, encoding="utf-8")
        print(f"{len(rows)} records -> {a.out}")
    else:
        print(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
