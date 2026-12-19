"""currency.py — is the law in this passage still the law, and as of WHEN?

Why this exists
---------------
MEASURED (2026-10-15): Q0 answered "medical expenses are deductible only to the
extent that they exceed 3 percent of the adjusted gross income" citing
26 C.F.R. § 1.213-1. The citation was **faithful** — the indexed passage really
does say 3 percent. The floor has been 7.5% under IRC § 213(a) since 2020, and the
regulation's own text has not been touched since 1960.

Citations were present. The citation was valid. The answer was still wrong.

Neither `is_cited()` (presence) nor `verify_sentence()` (validity) can catch that
class of error, because nothing about the answer is unsupported. Only CURRENCY
can — and currency lives in the corpus, not in the model.

THREE DATE LAYERS (Cycle 2, 2026-10-15)
---------------------------------------
Q0 was wrong because of all three at once, and until Cycle 2 the system knew none
of them:

  1. PROVISION — when the cited text was last changed. Mined per section from the
     source packages' own citation lines (`build/mine_currency_dates.py` ->
     `domain_packs/tax/currency_dates.json`), never hand-written. For § 1.213-1
     that is 1960-11-26 (T.D. 6500, 25 FR 11402): 64 years before the corpus
     vintage, which is the fact that makes the 3-percent text explicable.
  2. CORPUS — the collection's own as-of date, declared in `corpus.yaml`
     (26 C.F.R. @ 2024-01-01, 26 U.S.C. 2023 edition). This bounds every claim the
     tool can make: the corpus cannot speak about the law after it.
  3. QUESTION — the date the question is asked about (`as_of`, default = corpus).
     Later than the corpus vintage, the honest answer is "not covered", and that is
     reported rather than papered over.

`unknown` is a first-class answer, and so is STALE TEXT. Reporting `unknown` as if
it were `current` is worse than reporting nothing, because the silence reads as
assurance. A provision whose text is decades older than the corpus vintage is not
`unknown` — but it is not safe either, so its age is returned and must be surfaced.

This matters most because the consumer is an AI AGENT: it cannot know a passage is
stale, and a faithful citation gives it every reason to trust it. The tool must
return currency; the agent cannot infer it.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_PACKS = _ROOT / "domain_packs"

_CACHE: dict[str, dict] = {}
_DATES: dict[str, dict] = {}

# How old a provision's text must be, relative to the corpus vintage, before the
# answer says so out loud. Named and documented — and NOT a silent reclassification:
# `status` stays current|superseded|unknown; staleness is an ADDITIONAL surfaced
# fact (`stale_text`, `text_age_years`) so nothing is hidden behind a new label.
STALE_TEXT_YEARS = 20

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _load(domain: str) -> dict:
    """Load the domain's currency.yaml, once. Absent pack => everything unknown."""
    if domain in _CACHE:
        return _CACHE[domain]
    path = _PACKS / domain / "currency.yaml"
    doc: dict = {"default_status": "unknown", "provisions": []}
    if path.exists():
        try:
            import yaml  # type: ignore
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or doc
        except Exception as exc:                      # noqa: BLE001
            doc = {"default_status": "unknown", "provisions": [],
                   "load_error": f"{type(exc).__name__}: {exc}"}
    _CACHE[domain] = doc
    return doc


def _load_dates(domain: str) -> dict:
    """The mined provision-vintage index + the mined corpus vintage, or a shell."""
    if domain in _DATES:
        return _DATES[domain]
    path = _PACKS / domain / "currency_dates.json"
    doc: dict = {"sections": {}, "corpus_vintage": {}, "counts": {}}
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:                      # noqa: BLE001
            doc = {"sections": {}, "corpus_vintage": {}, "counts": {},
                   "load_error": f"{type(exc).__name__}: {exc}"}
    _DATES[domain] = doc
    return doc


def _vintage_declared(domain: str) -> dict:
    """Layer 2 as DECLARED by the pack (`corpus.yaml: vintage`)."""
    path = _PACKS / domain / "corpus.yaml"
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:                                  # noqa: BLE001
        return {}
    v = doc.get("vintage")
    return v if isinstance(v, dict) else {}


# ── layers 2 and 3, returned with every answer ───────────────────────────
def layers(domain: str = "default", as_of: str | None = None) -> dict:
    """The three date layers. Cheap, deterministic, surfaced on every answer.

    `corpus.as_of` is the CONSERVATIVE bound — the earliest package vintage, because
    a corpus is only as current as its oldest package.
    """
    declared = _vintage_declared(domain)
    mined = (_load_dates(domain).get("corpus_vintage") or {})
    by_pkg: dict[str, dict] = {}
    for pkg in ("cfr", "irc"):
        d = declared.get(pkg) or {}
        m = mined.get(pkg) or {}
        if not d and not m:
            continue
        by_pkg[pkg] = {
            "date": d.get("date") or m.get("date"),
            "label": d.get("label") or m.get("label") or pkg,
            "evidence": d.get("evidence") or m.get("evidence") or "",
            "declared": d.get("date") or None,
            "mined": m.get("date") or None,
            "agree": bool(d.get("date") and m.get("date") and d["date"] == m["date"]),
        }
    dates = [p["date"] for p in by_pkg.values() if p.get("date")]
    corpus_as_of = min(dates) if dates else None
    q_as_of = as_of or corpus_as_of
    covers = bool(q_as_of and corpus_as_of and q_as_of <= corpus_as_of)
    return {
        "corpus": {"as_of": corpus_as_of, "packages": by_pkg,
                   "declared_in": f"domain_packs/{domain}/corpus.yaml"},
        "question": {"as_of": q_as_of,
                     "source": "argument" if as_of else "corpus-vintage (default)",
                     "covers_corpus": covers,
                     "gap_note": ("" if covers else
                                  f"the question is dated {q_as_of}, after this corpus's "
                                  f"vintage {corpus_as_of} — the corpus cannot speak to it")},
        "provision": {"index": f"domain_packs/{domain}/currency_dates.json",
                      "sections": len(_load_dates(domain).get("sections") or {}),
                      "counts": _load_dates(domain).get("counts") or {},
                      "generated": _load_dates(domain).get("generated")},
    }


def corpus_as_of(domain: str = "default") -> str | None:
    return layers(domain)["corpus"]["as_of"]


# ── which provision is this passage? ─────────────────────────────────────
def section_key(path: str) -> str | None:
    """`docs/cfr/part1/sec1.213-1.txt_chunk0` -> `cfr:1.213-1`.

    The corpus is one section per file (`*/sec<S>.txt`), so for these libraries the
    filename IS the provision identity. Hand-collected documents (docs/judicial/**,
    docs/admin/**, docs/pub17_*.txt, docs/indopco.txt) carry no section number and
    correctly return None — currency for them is `unknown`, which is honest.
    """
    if not path:
        return None
    norm = path.replace("\\", "/")
    base = re.sub(r"_chunk\d+$", "", norm.rsplit("/", 1)[-1])
    if not base.endswith(".txt") or not base.startswith("sec"):
        return None
    sec = base[3:-4]          # len("sec") == 3 -> "sec1.213-1.txt" -> "1.213-1"
    if not sec:
        return None
    if "/cfr/" in norm:
        return f"cfr:{sec}"
    if "/irc/" in norm:
        return f"irc:{sec}"
    return None


def _year(iso: str | None) -> int | None:
    if not iso:
        return None
    m = re.match(r"(\d{4})", str(iso))
    return int(m.group(1)) if m else None


def _pkg_for(key: str) -> str:
    return key.split(":", 1)[0]


def _mined_fields(mined: dict, corpus_v: str | None) -> dict:
    tv = mined.get("text_vintage")
    y, cy = _year(tv), _year(corpus_v)
    age = (cy - y) if (y is not None and cy is not None) else None
    return {"text_vintage": tv,
            "text_vintage_precision": mined.get("precision"),
            "citation": mined.get("citation"),
            "evidence": mined.get("evidence"),
            "source": mined.get("source"),
            "text_age_years": age,
            "stale_text": bool(age is not None and age >= STALE_TEXT_YEARS)}


# ── the answer ───────────────────────────────────────────────────────────
def status_for(path: str, text: str = "", domain: str = "default",
               as_of: str | None = None) -> dict:
    """Currency for one passage, with its evidence and the three date layers.

    Order of authority:
      1. the pack's hand-curated provisions — they encode a KNOWN later change that
         no source-credit line can express (§ 1.213-1 is superseded by § 213(a) even
         though its own text was last touched in 1960);
      2. the mined provision vintage from the source packages;
      3. nothing -> `unknown`, the honest answer, surfaced not hidden.
    """
    doc = _load(domain)
    dates = _load_dates(domain)
    lay = layers(domain, as_of)
    pkg_vintage = {p: v.get("date") for p, v in lay["corpus"]["packages"].items()}
    key = section_key(path)
    cv = pkg_vintage.get(_pkg_for(key)) if key else None

    base = {"status": doc.get("default_status", "unknown"), "note": "", "superseded_by": None,
            "effective_date": None, "superseded_on": None, "matched": None, "basis": "none",
            "section": key, "text_vintage": None, "text_vintage_precision": None,
            "citation": None, "evidence": None, "source": None, "text_age_years": None,
            "stale_text": False, "corpus_vintage": cv,
            "as_of": lay["question"]["as_of"], "covers_as_of": lay["question"]["covers_corpus"]}

    # 1. hand-curated pack rule
    hay = f"{path}\n{(text or '')[:4000]}"
    for p in (doc.get("provisions") or []):
        m = p.get("match")
        if not m:
            continue
        try:
            hit = m in hay
        except TypeError:
            hit = False
        if hit:
            out = dict(base)
            out.update({"status": p.get("status", "unknown"),
                        "note": (p.get("note") or "").strip(),
                        "superseded_by": p.get("superseded_by"),
                        "effective_date": p.get("effective_date"),
                        "superseded_on": p.get("superseded_on"),
                        "matched": m, "basis": "pack-rule"})
            mined = (dates.get("sections") or {}).get(key or "")
            if mined:            # the mined vintage still belongs on the record
                out.update(_mined_fields(mined, cv))
            return out

    # 2. mined provision vintage
    mined = (dates.get("sections") or {}).get(key or "")
    if mined:
        out = dict(base)
        out.update({"status": "current", "matched": key, "basis": "mined-source-credit",
                    "note": (f"no later change to this provision is recorded in the corpus; "
                             f"text as of {mined.get('text_vintage')} "
                             f"({mined.get('citation')})")})
        out.update(_mined_fields(mined, cv))
        if out["text_age_years"] is not None and out["text_age_years"] < 0:
            # An amendment dated AFTER the corpus vintage cannot be inside this corpus.
            out.update({"status": "unknown", "basis": "anomaly",
                        "note": (f"provision vintage {out['text_vintage']} is later than the "
                                 f"corpus vintage {out['corpus_vintage']} — refusing to "
                                 f"claim currency")})
        return out

    return base


def summarise(hits: list[dict]) -> dict:
    """Counts across a retrieval set, for the verdict and the memo header."""
    counts = {"current": 0, "superseded": 0, "unknown": 0}
    basis: Counter = Counter()
    ages: list[int] = []
    stale = 0
    for h in hits:
        c = h.get("currency") or {}
        s = c.get("status", "unknown")
        counts[s] = counts.get(s, 0) + 1
        basis[c.get("basis", "none")] += 1
        if c.get("text_age_years") is not None:
            ages.append(c["text_age_years"])
            if c.get("stale_text"):
                stale += 1
    known = counts.get("current", 0) + counts.get("superseded", 0)
    total = len(hits)
    ages.sort()
    return {**counts, "known": known, "total": total,
            "coverage": (known / total) if total else 0.0,
            "basis": dict(basis), "stale_text": stale,
            "oldest_text_age_years": ages[-1] if ages else None,
            "median_text_age_years": ages[len(ages) // 2] if ages else None}


def caveat(hits: list[dict], domain: str = "default", as_of: str | None = None) -> str:
    """The caveat the consumer can act on. Empty only when there is nothing to say."""
    c = summarise(hits)
    lay = layers(domain, as_of)
    parts = []
    if c.get("superseded"):
        parts.append(f"{c['superseded']} passage(s) are SUPERSEDED — do not state "
                     f"their text as current law")
    if c.get("unknown"):
        parts.append(f"currency could not be established for {c['unknown']} passage(s)")
    if c.get("stale_text"):
        parts.append(f"{c['stale_text']} passage(s) carry text {STALE_TEXT_YEARS}+ years "
                     f"older than the corpus vintage (oldest "
                     f"{c['oldest_text_age_years']} years) — stale-text risk that only a "
                     f"subject-level comparison resolves")
    if not lay["question"]["covers_corpus"]:
        parts.append(lay["question"]["gap_note"])
    return "; ".join(parts)
