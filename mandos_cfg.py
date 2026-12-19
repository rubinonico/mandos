# -*- coding: utf-8 -*-
"""mandos_cfg.py — compatibility shim over mandos.paths.

This module used to carry its own copy of the configuration defaults, which
meant two resolution chains that could disagree with each other. There is now
exactly one: mandos.paths. This file exists so modules written against the
older `mcfg.get(...)` API keep working, and so there is one obvious place for a
user's agent to write configuration.

Do not add defaults here. Add them to mandos/paths.py.

Usage:
    import mandos_cfg as mcfg
    db = mcfg.BM25_DB()
"""

from __future__ import annotations

from pathlib import Path

from mandos.paths import (          # noqa: F401  (re-exported on purpose)
    get,
    require,
    reload,
    LIBRARY,
    INDEX_ROOT,
    CORPUS_ROOT,
    BM25_DB,
    CHROMA_DIR,
    KUZU_DB,
    MANIFEST_PATH,
    DOMAINS_CONFIG_PATH,
    DATA_DIR,
    MANDOS_ROOT,
    CONFIG_PATH,
)


def path(key: str, base_key: str | None = None) -> Path:
    """Return a Path, optionally resolved relative to another key."""
    val = get(key)
    if base_key:
        return Path(get(base_key)) / val
    return Path(val)


__all__ = [
    "get", "require", "reload", "path", "LIBRARY", "INDEX_ROOT",
    "CORPUS_ROOT", "BM25_DB", "CHROMA_DIR", "KUZU_DB", "MANIFEST_PATH",
    "DOMAINS_CONFIG_PATH", "DATA_DIR", "MANDOS_ROOT", "CONFIG_PATH",
]
