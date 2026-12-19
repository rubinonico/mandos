# AGENTS.md — read this before touching anything

You are the agent that fills this install in. The repository you have just been
handed is **valid and empty on purpose**: the code is complete, and every value
that only the owner can supply is blank. Your job is to propose those values,
show the owner what you found, and write nothing until they say go.

Read this file top to bottom. It is shorter than guessing.

---

## 1. What this is

An offline citation engine. Point it at a folder, ask a question, get the exact
passage with the file and line it came from.

- **No model is required.** Retrieval is BM25 over SQLite FTS5.
- **No network call is made**, at install or at query time.
- **No API key exists.** There is nothing to configure that costs money.
- Semantic search (Chroma) and the graph layer are optional extras.

The product claim is narrow on purpose: **every answer cites a file**. It is not
a chatbot and it does not summarise. If the corpus does not contain the answer,
the correct output is an empty result, not a guess.

---

## 2. The one rule

> **Propose, then commit. Never both in one step.**

`install.py --dry-run` writes nothing. `install.py` without it writes the
config and builds the index. The owner must see the dry-run output before the
second command runs. This is not ceremony: the census is how a person discovers
that their Downloads folder contains 4,000 PDFs and two of them are tax returns.

---

## 3. What to do, in order

### Step 1 — confirm the machine can run it

```bash
python --version                 # 3.10 or newer
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # macOS / Linux
```

Five pinned packages, no compiler, no GPU, no model download. If this step
fails, stop and report the failure — do not work around it by loosening a pin.

### Step 2 — find the corpus, without indexing it

Ask the owner which folders hold the documents they want to search. Then run:

```bash
python install.py --roots "<folder>" --dry-run
```

The census prints, per root: the file count, the count per extension, any root
that does not exist, and the paths it *would* write. Nothing is written.

**Read the output back to the owner before going further.** Specifically:

- If a root contains patient records, payroll, HR files, credentials, or
  anything the owner did not explicitly name — say so, and propose excluding it.
- If the extension breakdown is dominated by something unexpected (`.zip`,
  `.exe`, `.eml`), say so before indexing.
- If a root does not exist, the path is wrong. Fix the path, do not create the
  directory.

### Step 3 — propose the domain pack

A pack is six YAML files in `domain_packs/<name>/`. Copy the template:

```bash
mkdir -p domain_packs/<name>
cp domain_pack_template/template/*.yaml domain_packs/<name>/
```

Fill in `corpus.yaml` from the step-2 census: `library`, `roots`,
`include_ext`, `exclude_dirs`. Fill `routing.yaml` with the question shapes the
owner actually asks. Leave anything you cannot infer blank — blank is a TODO and
the validator will list it.

Validate:

```bash
python domain_pack_template/setup_check.py domain_packs/<name>/
```

Exit 0 with TODOs listed is the expected result at this stage. Exit 1 means the
pack is malformed and you must fix it before continuing.

### Step 4 — commit, once, with the owner watching

```bash
python install.py --roots "<folder>" --yes \
  --smoke-questions "<a question the owner would really ask>"
```

Then read the smoke output back. If the top result is not the document the owner
would have opened themselves, the corpus or the question is wrong — not the
engine. Fix the input.

---

## 4. What you must not do

| Never | Why |
|---|---|
| Index a folder the owner did not name | The census exists so they choose, not you. |
| Run `install.py` without `--dry-run` first | You would be writing a config they have not seen. |
| Loosen a version pin to make install work | The pins are the tested set; a loosened pin is an untested install. |
| Add a dependency | Offline, deterministic, no key. A dependency that breaks that is a net loss. |
| Report success without showing the smoke output | A passing install that returns the wrong document is a failed install. |
| Commit the owner's `config.yaml` or index | They are gitignored. Committing them leaks paths and clobbers them on `git pull`. |

---

## 5. Where things live

```
mandos/                 the package (retrieval, citations, routing, ingest)
unified_search.py       BM25 + optional Chroma, OpenAI-shaped result dicts
mandos_cfg.py           compatibility shim over mandos.paths
mandos/paths.py         THE single config resolver — all paths come from here
domain_pack_template/   the pack schema, a complete example, and the validator
domain_packs/           the owner's packs (gitignored; the template ships)
examples/demo-corpus/   12 synthetic documents, so a first run returns something
index/                  the built database (gitignored)
```

`mandos/paths.py` resolves in this order and no other:

```
explicit argument  >  MANDOS_<KEY> environment variable  >  mandos/config.yaml  >  generic default
```

There is no hardcoded absolute path anywhere in this tree. If a key cannot
resolve, `require()` raises and names the key and the file to fix.

---

## 6. When something is wrong

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: 'corpus_root' is not configured` | config.yaml missing or blank | run `install.py --roots <dir>` |
| Smoke returns unrelated documents | roots point at the wrong folder, or the corpus is code not prose | re-run `--dry-run` and read the census |
| `root does not exist` from the validator | relative root resolved from the pack directory | use a path relative to the pack, or an absolute one |
| Validator exit 1 on `label_mapping` | entity types declared, mapping empty | fill `label_mapping`, or empty `entity_types` |
| Empty result for a question the corpus answers | vocabulary gap (the corpus says "§ 63", the question says "standard deduction") | add a term to the pack's `labels.yaml`, not a bigger model |

That last row is the honest limitation of lexical retrieval. It is a
configuration problem with a configuration fix.
