# Plan — core, adapter, and what is deliberately absent

## The split

```
core (domain-agnostic)          adapter (per domain pack)
──────────────────────────      ─────────────────────────────
chunking                        labels.yaml      what to extract
SQLite FTS5 storage             relations.yaml   how entities relate
BM25 ranking                    ontology.yaml    authority sources, if any
citation anchors                identity.yaml    how entities get canonical ids
query + result shaping          routing.yaml     which questions are which shape
                                corpus.yaml      what to read
```

The core is the same for every corpus. A domain pack tells it *what to look
for* and *how to interpret it*. Standing the engine up on a new domain is a
YAML edit, not a code change — which is the entire point of the split, and the
reason the shipped template exists.

## Why the core has no domain vocabulary

An earlier version of this engine carried its author's three domains as
hardcoded pattern tables, adapters, and default labels. Two consequences, both
measured:

1. **Every new domain was a code change.** The pattern table grew a block per
   domain, and the routing layer had a whitelist of valid domain names.
2. **A fresh install resolved to the author's paths.** The configuration chain
   ended in absolute paths belonging to one machine, so an install elsewhere
   silently pointed at directories that did not exist.

Both are now gone. Patterns load from the configured pack. `mandos/paths.py`
resolves explicit argument → environment variable → `config.yaml` → generic
repo-relative default, and raises when a required key is unset. There is no
fifth layer.

## The authority ladder is optional

Some corpora have a precedence structure (statute > regulation > guidance). Most
do not. `Authority` therefore degrades instead of raising when a pack ships no
`authority.yaml`: tiers are empty, every document classifies as untiered, and
retrieval still answers. A corpus with one source class has nothing to rank, and
refusing to answer in that case was a defect.

## Valid-but-empty is a shipped state

A new download must be **well-formed and incomplete**, not broken. So the
validator separates:

- **TODO** — a value only the owner can supply. Listed, exit 0.
- **ERROR** — a missing key, a wrong type, a regex that does not compile, a root
  path that does not exist. Exit 1.

Collapsing those into one red light was a real defect: a stranger's first
command after download reported failure for the state the template is designed
to be in, which teaches them to ignore the validator.

## Write boundaries

| Path | Who writes it | Tracked |
|---|---|---|
| `mandos/config.yaml` | `install.py`, or the owner | **no** — gitignored |
| `index/` | `install.py` | **no** — gitignored |
| `domain_packs/<name>/` | the owner or their agent | **no** — gitignored |
| everything else | nobody at runtime | yes |

The three untracked paths are the owner's answers. If they were tracked, a
`git pull` would clobber their corpus paths or conflict on every update. That
makes the repository single-use, which defeats shipping it as a template.

`install.py --dry-run` writes nothing at all. The propose/commit split exists so
a person can see the census — file counts, extensions, suspected-sensitive
folders — before anything is indexed.

## What is absent on purpose

- **No web UI.** A CLI and a Python API. A web surface means a port, an auth
  story, and a retention policy, none of which belong in a citation engine.
- **No hosted mode.** No server, no account, no telemetry.
- **No model in the default path.** Answer synthesis is opt-in, points at a
  local endpoint, and is not required for any claim this project makes.
- **No multi-tenant isolation.** One install, one corpus. The entity/authority
  two-lane split is a *provenance* separation, not a security boundary.

## Where the next work would go

1. **Federated install** — the engine supports several sources per library; the
   install path exposes one. Wiring the second is the smallest useful extension.
2. **Term-list tooling** — the lexical gap is the main failure mode. A helper
   that proposes `labels.yaml` entries from observed misses would address it
   directly.
3. **Second OS verification in CI** — path handling and sort order differ
   between Windows and POSIX in ways that are invisible on one machine.
