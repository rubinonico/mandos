# Mandos Domain Pack Template

## What is a domain pack?

Mandos has a **core + adapter** architecture:

- **Core** (domain-agnostic): chunking, storage (BM25 + Chroma), query, entity extraction, graph — these work the same for any corpus.
- **Adapters** (per-domain): labels, relations, ontology constraints, identity resolution, routing — these tell the core *what* to look for and *how* to interpret it.

A **domain pack** is the set of files a new user copies, fills in, and drops into `mandos/domain_packs/<your-domain>/` to stand Mandos up on their own corpus. No code changes needed.

## Architecture

```
mandos/
├── core/              (domain-agnostic chunking, storage, query)
└── adapters/          (per-domain — loaded from domain packs)
     └── <your-domain>/
         ├── labels.yaml      # Entity types the extractor may emit
         ├── relations.yaml   # Relation types + constraints
         ├── ontology.yaml    # Authority ontology source (OWL files, IRIs)
         ├── identity.yaml    # Identity resolver config
         ├── routing.yaml     # Regex patterns → domain
         └── corpus.yaml      # Document roots, extensions, library name
```

## How to instantiate for a new domain

1. **Copy the template** from `domain_pack_template/template/` to `mandos/domain_packs/<your-domain>/`.
2. **Fill in the blanks** — each file has `# TODO:` comments marking every field that needs your values.
3. **Run validation**: `python domain_pack_template/setup_check.py <your-domain>/`
4. **Test with the complete example**: `python domain_pack_template/setup_check.py domain_pack_template/examples/valid/` should exit 0.
5. **Test the empty state**: `python domain_pack_template/setup_check.py domain_pack_template/examples/incomplete/` should exit 0 and list TODOs, not errors.
6. **Register the library** in `mandos_domains.json`:
   - If *you* own the ingest script → add under `libraries`.
   - If another process owns it (e.g. a cron job) → add under `_externally_owned_libraries` — this prevents the double-writer bug (see `corpus.yaml` for details).

## Files you must supply

| File | Purpose | Source of truth |
|------|---------|-----------------|
| `labels.yaml` | Entity types the graph extractor may output. | Your extractor's output vocabulary. |
| `relations.yaml` | Relation types, which are mutually exclusive, directionally constrained. Domain/range constraints. | Your domain's relation model. |
| `ontology.yaml` | Authority ontology OWL files/IRIs. | OBO Foundry or your domain's standard. |
| `identity.yaml` | How entities get canonical identifiers (like InChIKey for chemistry). | Your domain's identity resolution mechanism. |
| `routing.yaml` | Regex patterns → domain mapping for question routing. | Your domain's keyword/signal patterns. |
| `corpus.yaml` | Document roots, include/exclude extensions, library name. | Your document folder layout. |

## Critical: the label mapping section

Every domain pack MUST include a `label_mapping` section (in `labels.yaml`) that maps extractor output labels to declared ontology types. Without this, the constraint layer cannot enforce any rules — **measured: the constraint layer enforced 0 of 116 edges** on the chemistry blind sample because the extractor's label vocabulary did not match the ontology's declared type vocabulary.

**The mapping is a first-class field, not an afterthought.**

## Complete example

See `examples/valid/` — a fully-filled pack over the synthetic corpus in
`examples/demo-corpus/` (12 documents: a glossary, two policies, three
procedures, two forms, a deadline list, an escalation path, documented
exceptions and an FAQ).

| File | What the example shows |
|---|---|
| `corpus.yaml` | one root, two extensions, no excludes |
| `labels.yaml` | seven entity types, plus a label_mapping row for every one |
| `relations.yaml` | four constrained relations, each with a stated rationale |
| `ontology.yaml` | empty `ontology_files` — a domain with no OWL authority is normal |
| `identity.yaml` | canonical id derived from the path, no external registry |
| `routing.yaml` | three deterministic patterns, ordered by priority |

`examples/incomplete/` is the same schema with every owner-supplied value left
blank. The validator must exit **0** on it and list TODOs — that is the state a
fresh download is in, and reporting it as a failure trains people to ignore the
validator.
