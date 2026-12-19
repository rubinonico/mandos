# -*- coding: utf-8 -*-
"""mandos/paths.py — the single source of configuration resolution.

Every path in this project resolves here and nowhere else.

Resolution order (highest to lowest):
  1. Explicit argument passed by the caller
  2. Environment variable (MANDOS_<KEY>)
  3. mandos/config.yaml
  4. The generic defaults below (relative to the repo — never an absolute
     path belonging to anyone's machine)

There is deliberately no fifth layer. An earlier version ended in a hardcoded
absolute path per key, which meant a fresh install silently resolved to
directories that existed only on the author's disk. If a key cannot resolve,
`require()` raises and says so.

Usage:
    from mandos.paths import get, require, INDEX_ROOT, BM25_DB
"""

from __future__ import annotations
import os
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # mandos/
_MANDOS_ROOT = _HERE                              # mandos/ (config.yaml lives here)
_PROJECT_ROOT = _HERE.parent                      # repo root

# ── Config file location ──────────────────────────────────────────
_CONFIG_FILE = Path(os.environ.get(
    "MANDOS_CONFIG",
    str(_MANDOS_ROOT / "config.yaml"),
))

# ── YAML availability (prefer PyYAML; fall back to no-op) ────────
try:
    import yaml as _yaml
except ImportError:
    _yaml = None

# ── Cache ─────────────────────────────────────────────────────────
_cfg_data = None
_cfg_loaded = False


def _load_cfg() -> dict:
    global _cfg_data, _cfg_loaded
    if _cfg_loaded:
        return _cfg_data if _cfg_data else {}
    _cfg_loaded = True
    if _yaml and _CONFIG_FILE.is_file():
        try:
            raw = _CONFIG_FILE.read_text(encoding="utf-8")
            _cfg_data = _yaml.safe_load(raw) or {}
        except Exception:
            _cfg_data = {}
    else:
        _cfg_data = {}
    return _cfg_data


def reload():
    """Force re-read of config.yaml on the next get() call."""
    global _cfg_loaded
    _cfg_loaded = False


# ── Defaults ──────────────────────────────────────────────────────
# Generic and repo-relative. Nothing here names a person, a machine, or a
# domain. `corpus_root` has no default on purpose: it is the one value only
# the user can supply, and require() refuses to invent it.
_DEFAULTS = {
    "library": "default",
    "index_root": str(_PROJECT_ROOT / "index"),
    "corpus_root": "",
    "domain_pack": "",
    "domain": "default",
    "bm25_db": "index.db",
    "chroma_db": "chroma",
    "kuzu_db_path": "graph/graph.kuzu",
    "mandos_manifest": "mandos_manifest.json",
    "mandos_domains": "mandos_domains.json",
    "data_dir": str(_PROJECT_ROOT / "data"),
    "mandos_root": str(_MANDOS_ROOT),
}

# Keys a caller may legitimately receive empty, because the template ships
# valid-but-empty and an agent fills them in later.
_MAY_BE_EMPTY = {"corpus_root"}


def get(key: str, default: str | None = None) -> str:
    """Resolve a config value: env var > config.yaml > default."""
    env_key = f"MANDOS_{key.upper()}"
    env_val = os.environ.get(env_key)
    if env_val is not None:
        return env_val

    cfg = _load_cfg()
    if key in cfg:
        return cfg[key]

    if default is not None:
        return default
    return _DEFAULTS.get(key, "")


def require(key: str) -> str:
    """Resolve a key that has no safe default, or fail loudly.

    Used for `corpus_root`: if it is unset, every downstream path would be
    relative to the wrong place, so an exception is the only honest answer.
    """
    val = get(key)
    if val:
        return val
    raise ValueError(
        f"mandos: '{key}' is not configured.\n"
        f"  Set it in {_CONFIG_FILE}, or export MANDOS_{key.upper()}=<path>.\n"
        f"  Run `python -m mandos.onboard --help` to have it proposed for you."
    )


# ── Convenience accessors (Path) ──────────────────────────────────

def LIBRARY() -> str:
    return get("library")

def INDEX_ROOT() -> Path:
    return Path(get("index_root"))

def CORPUS_ROOT() -> Path:
    return Path(require("corpus_root"))

def BM25_DB() -> Path:
    return INDEX_ROOT() / get("bm25_db")

def CHROMA_DIR() -> Path:
    return INDEX_ROOT() / get("chroma_db")

def KUZU_DB() -> Path:
    return INDEX_ROOT() / get("kuzu_db_path")

def MANIFEST_PATH() -> Path:
    return INDEX_ROOT() / get("mandos_manifest")

def DOMAINS_CONFIG_PATH() -> Path:
    return INDEX_ROOT() / get("mandos_domains")

def DATA_DIR() -> Path:
    return Path(get("data_dir"))

def MANDOS_ROOT() -> Path:
    return Path(get("mandos_root"))

def CONFIG_PATH() -> Path:
    return _CONFIG_FILE
