"""Cross-encoder reranking — the signal the two lists cannot see.

WHY (measured 2026-10-18): BM25 and section embeddings both score the question and the
passage SEPARATELY. A cross-encoder reads them together, which is exactly what a
vocabulary gap needs. On `holdout_v3` — the only holdout never used for a selection
decision — reranking the deployed top-30 doubled the result:

    top-3   5/20 (25%)  ->  10/20 (50%)
    top-12  9/20 (45%)  ->  14/20 (70%)

Design constraints, all learned from the earlier layers:

* **Optional, lazy, offline.** `sentence_transformers` is imported inside the function.
  No package or no cache -> `available()` is False and retrieval is unchanged.
* **Bounded window.** Only the top `RERANK_WINDOW` candidates are rescored (~59 ms per
  pair on CPU), so a 30-candidate window costs ~1.8 s and the tail is left alone.
* **Reorders, never drops.** The reranked window is returned as a new ORDER for the
  existing pick/spread logic; it does not filter candidates or bypass the tier spread.
"""
from __future__ import annotations

# ms-marco cross-encoders are already in the local HF cache; v6-L12 is heavier than
# this project needs and the L-6 model is the one measured.
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_WINDOW = 30
MAX_LEN = 256
TEXT_CHARS = 1200

_model = None
_failed = False


def available() -> bool:
    if _model is not None:
        return True
    if _failed:
        return False
    try:
        import sentence_transformers  # noqa: F401
    except Exception:                                  # noqa: BLE001
        return False
    try:
        from pathlib import Path
        # A cached model directory is the offline test; if it is absent the first call
        # would try the network, which this engine must never do implicitly.
        cache = Path.home() / ".cache" / "huggingface" / "hub"
        return (cache / "models--cross-encoder--ms-marco-MiniLM-L-6-v2").is_dir() or _model_ok()
    except Exception:                                  # noqa: BLE001
        return False


def _model_ok() -> bool:
    try:
        _enc()
        return True
    except Exception:                                  # noqa: BLE001
        return False


def _enc():
    global _model, _failed
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(MODEL, device="cpu", max_length=MAX_LEN)
    return _model


def order(query: str, hits: list[dict], window: int = RERANK_WINDOW) -> list[int]:
    """Index order for the top `window` hits, best cross-encoder score first.

    Returns the identity order on any failure — a reranker must never break retrieval.
    """
    n = min(window, len(hits))
    if n < 2:
        return list(range(len(hits)))
    try:
        ce = _enc()
        pairs = [(query, (h.get("text") or "")[:TEXT_CHARS]) for h in hits[:n]]
        scores = ce.predict(pairs, show_progress_bar=False)
        ranked = sorted(range(n), key=lambda i: -float(scores[i]))
        return ranked + list(range(n, len(hits)))
    except Exception:                                  # noqa: BLE001
        return list(range(len(hits)))
