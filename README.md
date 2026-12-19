# Mandos

**An offline citation engine.** Point it at a folder, ask a question, get the
exact passage with the file and line it came from.

No model. No network. No API key. Nothing leaves the machine.

```
$ python install.py --roots examples/demo-corpus --yes
  12 source files indexed into index.db

$ python -m mandos.ask "who approves a timesheet"
  [05-sop-timesheet-approval.md (L.1-16)]
    ## Who approves
    The direct supervisor. A supervisor cannot approve their own timesheet;
    it goes to the next level up.
```

---

## What it does

- **Retrieves** by BM25 over SQLite FTS5. Fast, deterministic, no GPU.
- **Cites** every result: file, line span, and the passage text.
- **Refuses** when the corpus does not contain the answer. An empty result is a
  correct result.
- **Runs anywhere Python runs.** Five pinned dependencies, no compiler.

## What it deliberately is not

- **Not a chatbot.** It does not summarise or answer from general knowledge.
- **Not a hosted service.** There is no server here and there will not be one.
- **Not a benchmark winner.** Retrieval quality is a property of your corpus and
  your question vocabulary. See [`CLAIMS.md`](CLAIMS.md) for what is and is not
  claimed, and why no accuracy number is printed on this page.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Windows
# .venv/bin/python -m pip install -r requirements.txt        # macOS / Linux

python install.py --roots <your-folder> --dry-run            # see what would happen
python install.py --roots <your-folder> --yes                # build the index
python -m mandos.ask "your question"
```

`--dry-run` writes nothing and prints a census of what it found, per file type.
Read it before you commit.

## Two ways to use it

| You are | Start at |
|---|---|
| An AI agent filling this in for an owner | [`AGENTS.md`](AGENTS.md) — the sweep/propose/commit contract |
| A person who wants to search their own documents | the Quick start above |
| An engineer wanting the design | [`docs/PLAN.md`](docs/PLAN.md) |

## Architecture

```
documents ──> ingest ──> SQLite FTS5 (BM25) ──> citations (file + line span)
                    └──> optional: Chroma vectors, Kuzu graph
```

The graph and vector layers are optional. The retrieval path needs neither.

## Known limitations

- **Lexical, not semantic.** A question that uses different words from the
  document will miss. The fix is a term list in the domain pack, not a bigger
  model — measured repeatedly on real corpora.
- **No OCR.** Scanned PDFs with no text layer index as empty.
- **English-oriented** tokenisation and stop words.
- **One corpus per install.** Federating several databases is supported in the
  engine but not exposed in the install path yet.

## Licence

Apache License 2.0. Permissive, with an explicit patent grant. No warranty.

If you redistribute this or a modified version, keep [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE) with it. See [`CLAIMS.md`](CLAIMS.md) for what is and is not
claimed about the software.
