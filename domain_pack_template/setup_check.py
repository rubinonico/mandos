#!/usr/bin/env python3
"""
setup_check.py — Domain Pack Validator for Mandos.

A fresh download ships *valid but empty*: the six pack files are present and
well-formed, and the values only the owner can supply are blank. So this
validator separates two outcomes:

  TODO   something the owner (or their agent) has not filled in yet.
         Listed, never fatal. Exit 0.
  ERROR  something malformed: a missing key, a wrong type, a regex that does
         not compile, a root path that does not exist. Exit 1.

Collapsing those two into one red light was a defect: a stranger's first
command after download reported failure for the state the template is designed
to be in, which trains them to ignore the validator.

Usage:
    python setup_check.py <path-to-domain-pack-directory> [--strict]

    python setup_check.py domain_pack_template/examples/valid/       exit 0, no TODO
    python setup_check.py domain_pack_template/examples/incomplete/  exit 0, TODOs listed
    python setup_check.py <pack> --strict                            TODOs become fatal

Returns:
    0  no errors (TODOs may be listed)
    1  at least one error, or --strict with any TODO
"""

import os
import re
import sys
import yaml

EXPECTED_FILES = [
    "labels.yaml",
    "relations.yaml",
    "ontology.yaml",
    "identity.yaml",
    "routing.yaml",
    "corpus.yaml",
]

# ── Required top-level keys per file ──────────────────────────────────────
# A missing key is an ERROR (the file is malformed). A key present but empty
# is a TODO (the file is well-formed and waiting for the owner's values).

LABELS_REQUIRED = ["entity_types", "label_mapping", "declared_types"]
RELATIONS_REQUIRED = ["relations", "mutual_exclusivity", "directional_constraints"]
ONTOLOGY_REQUIRED = ["ontology_files", "deferred_ontologies", "declared_constraints",
                     "relation_to_ontology_property"]
IDENTITY_REQUIRED = ["identity_resolver", "unresolved_names",
                     "canonical_identifier", "secondary_identifiers"]
ROUTING_REQUIRED = ["domain", "library", "adapter_config", "patterns", "fallback"]
CORPUS_REQUIRED = ["library", "roots", "include_ext"]


def _load_yaml(path: str) -> dict:
    """Load a YAML file and return a dict. Raises on parse error."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML is not a dict (got {type(data).__name__})")
    return data


def _check_keys(data: dict, required: list[str], file_label: str, errors: list[str]) -> None:
    """A missing key is malformed; a present-but-empty key is handled elsewhere."""
    for key in required:
        if key not in data:
            errors.append(f"{file_label}: MISSING required key '{key}'")


def _check_label_mapping(data: dict, errors: list[str], todos: list[str]) -> None:
    """label_mapping is the bridge between extractor labels and declared types.

    Empty is a TODO when nothing is declared yet. Empty while entity_types ARE
    declared is an ERROR: the constraint layer then enforces nothing at all.
    """
    mapping = data.get("label_mapping", {})
    declared = data.get("entity_types") or []
    if not mapping:
        if declared:
            errors.append(
                "labels.yaml: entity_types are declared but label_mapping is empty — "
                "the constraint layer will enforce 0 edges"
            )
        else:
            todos.append("labels.yaml: label_mapping is empty (fill it when you declare entity_types)")
        return
    for extractor_label, types in mapping.items():
        if not isinstance(types, list):
            errors.append(f"labels.yaml: label_mapping['{extractor_label}'] is not a list")
        elif not types:
            errors.append(
                f"labels.yaml: label_mapping['{extractor_label}'] maps to an empty list — "
                "no declared type to bridge to"
            )


def _check_relations(relations: list, errors: list[str], todos: list[str]) -> None:
    """Check each relation has required fields."""
    if not relations:
        todos.append("relations.yaml: no relations declared yet")
        return
    for i, rel in enumerate(relations):
        prefix = f"relations.yaml: relations[{i}]"
        if not isinstance(rel, dict):
            errors.append(f"{prefix}: entry is not a mapping")
            continue
        for key in ["label", "valid_heads", "valid_tails", "directionally_constrained"]:
            if key not in rel:
                errors.append(f"{prefix}: MISSING required key '{key}'")
        for key in ("valid_heads", "valid_tails"):
            if key in rel and not rel[key]:
                errors.append(
                    f"{prefix}: '{key}' is empty — relation "
                    f"'{rel.get('label', '?')}' will pass through unconstrained"
                )
        if not rel.get("rationale"):
            errors.append(
                f"{prefix}: relation '{rel.get('label', '?')}' has no rationale — "
                "a constraint without a stated reason gets deleted by the next editor"
            )


def _check_ontology_files(files: list, errors: list[str]) -> None:
    """Check ontology file entries. An empty list is legitimate: many domains
    have no OWL authority, and inventing one is worse than declaring none."""
    for i, f in enumerate(files):
        prefix = f"ontology.yaml: ontology_files[{i}]"
        if not isinstance(f, dict):
            errors.append(f"{prefix}: entry is not a mapping")
            continue
        for key in ["label", "path"]:
            if key not in f:
                errors.append(f"{prefix}: MISSING key '{key}'")


def _check_routing_patterns(patterns: list, errors: list[str], todos: list[str]) -> None:
    """Check routing patterns compile and have required fields."""
    if not patterns:
        todos.append("routing.yaml: no deterministic patterns yet (every question will fall through)")
        return
    for i, p in enumerate(patterns):
        prefix = f"routing.yaml: patterns[{i}]"
        if not isinstance(p, dict):
            errors.append(f"{prefix}: entry is not a mapping")
            continue
        for key in ["name", "pattern"]:
            if key not in p:
                errors.append(f"{prefix}: MISSING key '{key}'")
        pat_str = p.get("pattern", "")
        if pat_str:
            try:
                re.compile(pat_str)
            except re.error as e:
                errors.append(f"{prefix}: pattern '{pat_str[:50]}...' does not compile: {e}")


def _check_identity_resolver(resolver: dict, errors: list[str], todos: list[str]) -> None:
    """Check identity resolver has meaningful config."""
    if resolver.get("type") is None:
        todos.append("identity.yaml: identity_resolver.type is not set")
    if resolver.get("expected_coverage") is None:
        todos.append("identity.yaml: identity_resolver.expected_coverage is not set")


def _check_corpus(data: dict, pack_dir: str, errors: list[str], todos: list[str]) -> None:
    """Roots and extensions are the owner's to supply. Their absence is a TODO;
    a root that is set but does not exist is a typo, which is an ERROR."""
    if not data.get("library"):
        todos.append("corpus.yaml: library is not set")
    if not data.get("roots"):
        todos.append("corpus.yaml: roots is empty — nothing will be indexed until it is set")
    if not data.get("include_ext"):
        todos.append("corpus.yaml: include_ext is empty — no file types to index")
    for root in data.get("roots") or []:
        if not isinstance(root, str):
            errors.append(f"corpus.yaml: roots entry {root!r} is not a string path")
            continue
        resolved = os.path.normpath(os.path.join(pack_dir, root))
        if not os.path.exists(resolved):
            errors.append(f"corpus.yaml: root does not exist: {root} (resolved {resolved})")


def validate_pack(pack_dir: str) -> tuple[list[str], list[str]]:
    """Validate one pack. Returns (errors, todos)."""
    errors: list[str] = []
    todos: list[str] = []

    for fname in EXPECTED_FILES:
        path = os.path.join(pack_dir, fname)
        if not os.path.isfile(path):
            errors.append(f"Missing file: {fname}")
            continue

        try:
            data = _load_yaml(path)
        except Exception as exc:                       # noqa: BLE001
            errors.append(f"{fname}: does not parse as YAML — {exc}")
            continue

        if fname == "labels.yaml":
            _check_keys(data, LABELS_REQUIRED, fname, errors)
            _check_label_mapping(data, errors, todos)
        elif fname == "relations.yaml":
            _check_keys(data, RELATIONS_REQUIRED, fname, errors)
            _check_relations(data.get("relations") or [], errors, todos)
        elif fname == "ontology.yaml":
            _check_keys(data, ONTOLOGY_REQUIRED, fname, errors)
            _check_ontology_files(data.get("ontology_files") or [], errors)
        elif fname == "identity.yaml":
            _check_keys(data, IDENTITY_REQUIRED, fname, errors)
            _check_identity_resolver(data.get("identity_resolver") or {}, errors, todos)
        elif fname == "routing.yaml":
            _check_keys(data, ROUTING_REQUIRED, fname, errors)
            _check_routing_patterns(data.get("patterns") or [], errors, todos)
        elif fname == "corpus.yaml":
            _check_keys(data, CORPUS_REQUIRED, fname, errors)
            _check_corpus(data, pack_dir, errors, todos)

    return errors, todos


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv

    if not args:
        print("Usage: python setup_check.py <domain-pack-directory> [--strict]")
        print("       python setup_check.py domain_pack_template/examples/valid/")
        print("       python setup_check.py domain_pack_template/examples/incomplete/")
        print("       python setup_check.py domain_pack_template/examples/  (both)")
        sys.exit(1)

    target = args[0]
    if not os.path.isdir(target):
        print(f"ERROR: not a directory: {target}")
        sys.exit(1)

    packs: list[str] = []
    if os.path.isfile(os.path.join(target, "labels.yaml")):
        packs.append(target)
    else:
        for entry in sorted(os.listdir(target)):
            sub = os.path.join(target, entry)
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "labels.yaml")):
                packs.append(sub)

    if not packs:
        print(f"ERROR: no domain packs found in {target}")
        print("(A domain pack must contain at least labels.yaml)")
        sys.exit(1)

    print("=" * 60)
    print(f"Domain Pack Validator — {len(packs)} pack(s)"
          + ("  [strict: TODO counts as failure]" if strict else ""))
    print("=" * 60)

    total_errors = total_todos = 0
    for pack_dir in packs:
        name = os.path.basename(os.path.normpath(pack_dir))
        errors, todos = validate_pack(pack_dir)
        total_errors += len(errors)
        total_todos += len(todos)

        print(f"\n── {name} ──")
        if errors:
            print(f"  ❌ {len(errors)} error(s) — this pack is malformed:")
            for e in errors:
                print(f"     • {e}")
        if todos:
            print(f"  ⏳ {len(todos)} TODO(s) — well-formed, waiting for the owner:")
            for t in todos:
                print(f"     · {t}")
        if not errors and not todos:
            print("  ✅ complete — nothing outstanding")

    print("\n" + "=" * 60)
    print(f"Result: {total_errors} error(s), {total_todos} TODO(s)")

    if total_errors:
        sys.exit(1)
    if strict and total_todos:
        print("strict mode: TODOs are fatal")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
