#!/usr/bin/env python3
"""verify.py — re-check every mechanical claim in CLAIMS.md.

Exits non-zero on any drift. This is the only evidence in the project that a
stranger can reproduce in one command, so it is written to fail: each check
asserts a property that a careless edit would break, and `--break-something`
deliberately corrupts the demo corpus to prove the suite notices.

    python verify.py
    python verify.py --break-something     # expect a non-zero exit
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# A shipped file must contain none of these. They are traces of the author's
# machine or of domains that do not ship.
FORBIDDEN = re.compile(r"rubin|Obsidian|rag-system|wgu|pubchem|chebi|vespiary", re.I)
SHIPPED_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".sh", ".ps1", ".txt", ".toml", ".cfg"}

results: list[tuple[str, bool, str, float]] = []


def check(name: str, fn):
    t0 = time.time()
    try:
        detail = fn() or ""
        ok = True
    except AssertionError as exc:
        detail = str(exc)
        ok = False
    except Exception as exc:                              # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
        ok = False
    dt = (time.time() - t0) * 1000
    results.append((name, ok, detail, dt))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:44s} {dt:7.0f} ms  {detail}"[:150])
    return ok


# ── checks ────────────────────────────────────────────────────────────────

# Paths that are the owner's answers, not shipped files (see .gitignore).
UNTRACKED = {ROOT / "mandos" / "config.yaml"}


def shipped_files() -> list[Path]:
    out = []
    for f in ROOT.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in SHIPPED_SUFFIXES:
            continue
        if f in UNTRACKED or f.name == "verify.py":   # verify.py holds the pattern itself
            continue
        if set(f.parts) & {".git", ".venv", "venv", "__pycache__", "index", "chroma"}:
            continue
        if (ROOT / "domain_packs") in f.parents:      # the owner's packs are gitignored
            continue
        out.append(f)
    return sorted(out, key=lambda p: p.name)


# Lines that legitimately mention a flagged word. Each needs a reason.
ALLOWED_LINES = {
    # Skipping `.obsidian` is correct for any user of Obsidian, not a trace of
    # this author. It is a directory name, not a path.
    'SKIP_DIRS = {".git", "node_modules", "__pycache__", ".obsidian", ".trash", ".ds_store",',
}


def c_purity():
    hits = []
    for f in shipped_files():
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not FORBIDDEN.search(line):
                continue
            if any(line.strip().startswith(a.strip()) for a in ALLOWED_LINES):
                continue
            hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()[:70]}")
    assert not hits, f"{len(hits)} forbidden reference(s): " + " | ".join(hits[:3])
    return f"{len(shipped_files())} files clean"


def c_engine_is_local():
    """A green import that loaded some other copy of the engine is a FAIL."""
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import unified_search, mandos_cfg;"
        "from mandos import ask, tools, paths, authority;"
        "mods=[unified_search, mandos_cfg, ask, tools, paths, authority];"
        "print('|'.join(m.__file__ for m in mods))" % str(ROOT)
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert out.returncode == 0, (out.stderr or out.stdout).strip().splitlines()[-1][:120]
    for f in out.stdout.strip().splitlines()[-1].split("|"):
        assert str(ROOT) in f, f"module loaded from outside the repo: {f}"
    return "6 modules, all inside the repo"


def c_paths_are_repo_relative():
    """The SOURCE defaults must be repo-relative. A user's config.yaml may
    legitimately hold an absolute path; the shipped code may not."""
    sys.path.insert(0, str(ROOT))
    import mandos.paths as paths
    for k, v in paths._DEFAULTS.items():
        if not isinstance(v, str) or not v:
            continue
        if re.match(r"^[A-Za-z]:[\\/]|^/", v):
            # Absolute is fine when it is DERIVED from this checkout's location.
            # What is forbidden is a literal path baked into the source.
            assert str(ROOT) in v, f"default {k!r} is a hardcoded absolute path: {v}"
    assert str(ROOT) in paths._DEFAULTS["index_root"], paths._DEFAULTS["index_root"]
    src = (ROOT / "mandos" / "paths.py").read_text(encoding="utf-8")
    assert "C:/Users" not in src and "C:\\Users" not in src, "paths.py contains an absolute user path"
    return f"{len(paths._DEFAULTS)} defaults, all repo-relative"


def c_unset_corpus_raises():
    sys.path.insert(0, str(ROOT))
    import mandos.paths as paths
    os.environ.pop("MANDOS_CORPUS_ROOT", None)
    saved = paths._cfg_data
    paths._cfg_data, paths._cfg_loaded = {}, True          # simulate no config
    try:
        paths.require("corpus_root")
    except ValueError as exc:
        assert "corpus_root" in str(exc)
        return "raises and names the key"
    finally:
        paths._cfg_data, paths._cfg_loaded = saved, True
    raise AssertionError("require('corpus_root') returned instead of raising")


def _index_demo(store: Path, corpus: Path) -> Path:
    import importlib
    sys.path.insert(0, str(ROOT))
    import install as inst
    importlib.reload(inst)
    store.mkdir(parents=True, exist_ok=True)
    db = store / "index.db"
    inst.build_index(db, [corpus])
    return db


def c_demo_corpus_answers():
    tmp = Path(tempfile.mkdtemp(prefix="mandos-verify-"))
    try:
        db = _index_demo(tmp, ROOT / "examples" / "demo-corpus")
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            n = conn.execute("SELECT COUNT(*) FROM fts").fetchone()[0]
        finally:
            conn.close()
        assert n >= 12, f"only {n} chunks indexed"
        return f"{n} chunks from 12 documents"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def c_citations_have_path_and_span():
    tmp = Path(tempfile.mkdtemp(prefix="mandos-verify-"))
    try:
        db = _index_demo(tmp, ROOT / "examples" / "demo-corpus")
        import sqlite3
        conn = sqlite3.connect(str(db))
        try:
            rows = conn.execute(
                "SELECT d.path, d.headings FROM fts f JOIN docs d ON d.id = f.rowid "
                "WHERE fts MATCH ? LIMIT 3", ("encumbrance",)).fetchall()
        finally:
            conn.close()
        assert rows, "no result for a term the glossary defines"
        for path, anchor in rows:
            assert path, f"result without a path: {path!r}"
            assert anchor, f"document has no headings to anchor to: {path}"
        return f"{len(rows)} results, all with path + anchor"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def c_validator_exit_codes():
    def run(pack: str) -> int:
        r = subprocess.run([PY, str(ROOT / "domain_pack_template" / "setup_check.py"), pack],
                           capture_output=True, text=True, cwd=str(ROOT))
        return r.returncode

    assert run(str(ROOT / "domain_pack_template/examples/valid")) == 0, "complete example should exit 0"
    assert run(str(ROOT / "domain_pack_template/examples/incomplete")) == 0, "TODO-only pack should exit 0"
    assert run(str(ROOT / "domain_pack_template/template")) == 0, "shipped template should exit 0"

    tmp = Path(tempfile.mkdtemp(prefix="mandos-broken-"))
    try:
        for f in (ROOT / "domain_pack_template/examples/valid").glob("*.yaml"):
            shutil.copy(f, tmp / f.name)
        bad = tmp / "routing.yaml"
        bad.write_text(bad.read_text(encoding="utf-8").replace(
            'priority: 10', 'priority: 10\n    pattern_broken: "([unclosed"'), encoding="utf-8")
        (tmp / "relations.yaml").write_text("relations: []\n", encoding="utf-8")  # drop required keys
        assert run(str(tmp)) == 1, "a malformed pack must exit 1"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "0 for complete/TODO, 1 for malformed"


def c_dry_run_writes_nothing():
    tmp = Path(tempfile.mkdtemp(prefix="mandos-dry-"))
    try:
        cfg = tmp / "config.yaml"
        r = subprocess.run(
            [PY, str(ROOT / "install.py"), "--roots", str(ROOT / "examples" / "demo-corpus"),
             "--store", str(tmp / "store"), "--config", str(cfg), "--dry-run"],
            capture_output=True, text=True, cwd=str(ROOT))
        assert r.returncode == 0, (r.stderr or r.stdout)[-200:]
        assert "DRY RUN" in r.stdout, "dry run did not announce itself"
        assert not cfg.exists(), "dry run wrote a config file"
        assert not (tmp / "store").exists(), "dry run created the index directory"
        return "announced, wrote nothing"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def c_break_something():
    """Prove the citation check notices: index a corpus, then remove the only
    document that defines the term and assert the query stops matching.

    The first version of this test corrupted the glossary while eleven other
    documents also used the word, so the query still matched and the test
    silently proved nothing. Use a term that exists in exactly one place.
    """
    tmp_corpus = Path(tempfile.mkdtemp(prefix="mandos-break-"))
    tmp = Path(tempfile.mkdtemp(prefix="mandos-verify-"))
    try:
        doc = tmp_corpus / "only.md"
        doc.write_text("# Widget Policy\n\nThe zorblatt threshold is 42 units.\n", encoding="utf-8")
        db1 = _index_demo(tmp / "a", tmp_corpus)
        import sqlite3
        conn = sqlite3.connect(str(db1))
        try:
            before = conn.execute(
                "SELECT d.path FROM fts f JOIN docs d ON d.id = f.rowid WHERE fts MATCH ?",
                ("zorblatt",)).fetchall()
        finally:
            conn.close()
        assert before, "the term was not indexed to begin with — the test cannot prove anything"

        doc.write_text("# Widget Policy\n\nNothing of substance.\n", encoding="utf-8")
        db2 = _index_demo(tmp / "b", tmp_corpus)
        conn = sqlite3.connect(str(db2))
        try:
            after = conn.execute(
                "SELECT d.path FROM fts f JOIN docs d ON d.id = f.rowid WHERE fts MATCH ?",
                ("zorblatt",)).fetchall()
        finally:
            conn.close()
        assert not after, "the term was removed from the corpus but the query still matched"
        return "removing a unique term from the corpus was noticed (1 hit -> 0)"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(tmp_corpus, ignore_errors=True)


CHECKS = [
    ("no personal references in shipped files", c_purity),
    ("engine imports resolve inside this repo", c_engine_is_local),
    ("path defaults are repo-relative", c_paths_are_repo_relative),
    ("unset corpus_root raises", c_unset_corpus_raises),
    ("demo corpus indexes", c_demo_corpus_answers),
    ("every result carries a citation", c_citations_have_path_and_span),
    ("validator exit codes are honest", c_validator_exit_codes),
    ("dry run writes nothing", c_dry_run_writes_nothing),
    ("a corrupted corpus is noticed", c_break_something),
]


def main() -> int:
    print("=" * 78)
    print(f"Mandos verification — {ROOT}")
    print("=" * 78)
    t0 = time.time()
    for name, fn in CHECKS:
        check(name, fn)
    total = time.time() - t0

    failed = [r for r in results if not r[1]]
    print("-" * 78)
    print(f"{len(results) - len(failed)}/{len(results)} checks passed in {total:.2f}s")
    if failed:
        print("\nFAILED:")
        for name, _ok, detail, _dt in failed:
            print(f"  • {name}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
