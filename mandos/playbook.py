"""playbook.py — the Mandos consumer that reasons over retrieved authority.

One new file (plan §2.3). Local-only by default. Two output modes:

    lookup    a one-line answer + its controlling citation
    playbook  position / authority_stack / reasoning / conflicts /
              what_would_change_it / limits

Pipeline:
    retrieve (authority-aware, k, spread across tiers)
      -> authority stack (grouped by tier, tier-ordered, each with its citation)
      -> synthesis (prompt carries ONLY the retrieved passages + tier labels)
      -> citation enforcement (sentences with no handle are dropped/flagged)
      -> playbook object

Guards that the plan calls out, made mechanical:
  * Every retrieved tier is passed to the prompt, including ones the re-rank
    demoted -- otherwise the model never sees the conflict (plan §5 risk 4).
  * The re-rank is behind MANDOS_AUTHORITY=1, so default behaviour is unchanged.
  * The output is a research memo: every sentence cited, no advice framing.

CLI:
    python -m mandos.playbook "What is the floor for the medical expense deduction?"
    python -m mandos.playbook "Q" --mode lookup|playbook|auto --k 12 --json
    python -m mandos.playbook "Q" --retrieve-only      # no model needed
    python -m mandos.playbook "Q" --reasoner none      # passages only, no model (DEFAULT)
    python -m mandos.playbook "Q" --reasoner human     # structured brief, reader reasons
    python -m mandos.playbook "Q" --reasoner local     # llama.cpp on 127.0.0.1:8081
    python -m mandos.playbook "Q" --reasoner cloud     # OpenRouter, local server bypassed

RE-SCOPE (2026-10-17). Mandos v1 is a CITATION ENGINE, not an AI advisor. The product
is the deterministic half — retrieval + authority + currency + citation enforcement.
`--reasoner` is the toggle over the model, and it defaults to `none` so the model is
opt-in: it is a draft generator, never an authority. See plan §8.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

MANDOS_ROOT = Path(__file__).resolve().parent.parent
if str(MANDOS_ROOT) not in sys.path:
    sys.path.insert(0, str(MANDOS_ROOT))

from mandos.authority import Authority, AuthorityRef, UnclassifiedDocument  # noqa: E402
from mandos import currency                                        # noqa: E402

DEFAULT_K = 12
MAX_PASSAGES = 18
SERVER = os.environ.get("MANDOS_LLM_URL", "http://127.0.0.1:8081")
TIMEOUT = float(os.environ.get("MANDOS_LLM_TIMEOUT", "600"))


def _served_model() -> str:
    """Ask the local server which model it actually has loaded.

    Hard-coding 'qwen3-14b' makes the run's own provenance statement false when
    the box is serving something else. Measured 2026-10-15 02:30: port 8081 was
    already serving gemma-4-26B-A4B-it-UD-Q3_K_XL, not Qwen3-14B. llama.cpp
    ignores the field, but the verdict must not claim a model it did not use.
    """
    forced = os.environ.get("MANDOS_LLM_MODEL", "").strip()
    if forced:
        return forced
    try:
        import urllib.request
        with urllib.request.urlopen(f"{SERVER}/v1/models", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        for m in (data.get("data") or data.get("models") or []):
            mid = m.get("id") or m.get("name")
            if mid:
                return str(mid)
    except Exception:
        pass
    return "unknown"


MODEL = _served_model()


# ─────────────────────────────────────────────────────────────────────────
# the reasoner toggle (v1 rescope, 2026-10-17)
# ─────────────────────────────────────────────────────────────────────────
# The product is the DETERMINISTIC half: retrieve -> classify -> date -> return the
# exact passage with a resolvable citation. AI synthesis is OPT-IN. `none` is the
# product default and it is not a degraded mode — it is the claim.
REASONER_MODES = ("none", "human", "local", "cloud")
DEFAULT_CLI_REASONER = "none"

# cloud routing (--reasoner cloud). The local server is bypassed on purpose, so a
# run cannot silently fall back to it and report a model it did not use.
CLOUD_URL = os.environ.get("MANDOS_CLOUD_URL", "https://openrouter.ai/api/v1")
CLOUD_MODEL = os.environ.get("MANDOS_CLOUD_MODEL", "deepseek/deepseek-v4-flash")


def resolve_reasoner(flag: str | None = None, default: str = "local") -> str:
    """Which (if any) model produces the draft: none | human | local | cloud.

    `default` is the caller's own fallback. The CLI passes `none` (the product
    default); a programmatic caller that passes nothing keeps the pre-rescope
    behaviour (`local`), so the model-dependent criteria keep testing the model.
    """
    raw = flag if flag is not None else os.environ.get("MANDOS_REASONER", "")
    raw = (raw or "").strip().lower()
    if not raw:
        return default
    if raw not in REASONER_MODES:
        raise ValueError(f"unknown reasoner {raw!r}; expected one of {list(REASONER_MODES)}")
    return raw


def current_reasoner(flag: str | None = None) -> str:
    """The CLI/product default: `none`. MANDOS_REASONER overrides it."""
    return resolve_reasoner(flag, default=DEFAULT_CLI_REASONER)


# ─────────────────────────────────────────────────────────────────────────
# retrieval
# ─────────────────────────────────────────────────────────────────────────
def current_domain() -> str:
    """Which domain pack this process is serving. MANDOS_DOMAIN, else tax."""
    from mandos.paths import get as _pget
    return (os.environ.get("MANDOS_DOMAIN") or _pget("domain") or "default").strip() or "default"


def domain_db(domain: str | None = None) -> Path:
    """The BM25 index for a domain, from <domain>_db in mandos/config.yaml.

    Nothing here is tax-specific: pointing a second domain at its own pack and
    its own index is the whole of criterion A8.
    """
    d = domain or current_domain()
    # One index per install. The `d` argument is retained so older callers keep
    # working; it no longer selects a separate database.
    from mandos.paths import BM25_DB
    return BM25_DB()


def tax_db_path() -> Path:          # kept: older callers/tests import this name
    return domain_db("default")


_FTS_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "these", "those", "from",
    "into", "onto", "over", "under", "about", "above", "after", "before",
    "between", "during", "through", "then", "than", "there", "their",
    "them", "they", "what", "when", "where", "which", "while", "whose",
    "whom", "who", "how", "why", "does", "did", "doing", "done", "have",
    "has", "had", "having", "been", "being", "are", "was", "were", "will",
    "would", "shall", "should", "could", "might", "must", "can", "cannot",
    "not", "but", "nor", "yet", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "own", "same",
    "too", "very", "just", "also", "get", "got", "make", "made", "use",
    "used", "using", "you", "your", "our", "its", "his", "her", "him",
}


def _fts_atoms(query: str) -> list[str]:
    """Tokenize a query into FTS5 quote-atoms (local copy, so the graded
    fallback never depends on an external indexer being installed)."""
    def dedupe(items):
        seen, out = set(), []
        for i in items:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out
    phrases = []
    for m in re.findall(r'[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+', query):
        parts = [p for p in re.split(r'[-_]', m.lower()) if p]
        if len(parts) > 1:
            phrases.append('"' + ' '.join(parts) + '"')
    caps = [f'"{w.lower()}"' for w in re.findall(r'[A-Z][A-Z0-9]{2,}', query)]
    words = [f'"{w}"' for w in re.findall(r'\b[a-zA-Z]{3,}\b', query.lower())
             if w not in _FTS_STOPWORDS]
    codes = [f'"{n.lower()}"' for n in re.findall(r'\b\d+\.?\d*[a-zA-Z]?\b', query)]
    content = dedupe(caps + words + codes)
    if not content:
        content = dedupe(f'"{w}"' for w in re.findall(r'\b[a-zA-Z]{3,}\b', query.lower()))
    return dedupe(phrases + content)


def _fts_doc_freq(conn: sqlite3.Connection, atom: str) -> int:
    """Document frequency of a single quoted atom (for rarity-ordered drops)."""
    try:
        return conn.execute(
            "SELECT count(*) FROM fts WHERE fts MATCH ?", (atom,)).fetchone()[0]
    except sqlite3.OperationalError:
        return -1


# GRADED FALLBACK (2026-10-17): replaces the union-of-AND/OR merge. The AND of
# ALL content terms is tried first; if the pool is empty or the top hit is below
# a score floor, the rarest term is dropped and the AND is retried (max 3 drops).
# The drop level that produced the pool is recorded on every hit as `drop_level`,
# so a caller can see whether a query had to sacrifice a term to find anything.
#
# WHY this beats a plain strict-AND + loose-OR union (MEASURED 2026-10-17, see
# .scratch/exp2.py): the loose-OR pass is unweighted, so the commonest word wins
# and a pool that should lean on the rare terms gets flooded by them. Graded
# drops keep the AND's precision for as long as it yields a solid top hit, and
# only loosen exactly as far as needed. Score floor threshold:
#   top_raw > −_FTS_SCORE_FLOOR  (bm25 is negative-is-better; a top hit with an
#   absolute value below the floor is not a convincing match) OR the AND pool is
#   thinner than _FTS_MIN_POOL — both mean "over-constrained", so drop a term.
_FTS_SCORE_FLOOR = 3.0
_FTS_MIN_POOL = 8
_FTS_MAX_DROPS = 3


def _fts_candidates(conn: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    """Graded AND-with-term-drops over the FTS index (no external dependency)."""
    atoms = _fts_atoms(query)
    if not atoms:
        return []
    # Rarity order: rarest (lowest df) first — those are the terms most likely to
    # be the AND's over-constraint, and dropping them first least distorts intent.
    rarity = sorted(((_fts_doc_freq(conn, a), a) for a in atoms), key=lambda x: x[0])
    dropped_at: set[str] = set()

    for level in range(_FTS_MAX_DROPS + 1):
        kept = [a for a in atoms if a not in dropped_at]
        if not kept:
            break
        fq = " AND ".join(kept)
        try:
            rows = conn.execute(
                "SELECT d.id, d.title, d.path, d.headings, bm25(fts, ?, 1.0) AS rank "
                "FROM fts JOIN docs d ON d.rowid = fts.rowid "
                "WHERE fts MATCH ? ORDER BY rank LIMIT ?",
                (8.0, fq, limit)).fetchall()
        except sqlite3.OperationalError:
            rows = []
        if not rows:
            # empty pool -> over-constrained, drop the rarest remaining term
            if level < _FTS_MAX_DROPS:
                dropped_at.add(rarity[level][1])
            continue
        top_raw = rows[0][4]          # bm25 negative-is-better
        weak_top = abs(top_raw) < _FTS_SCORE_FLOOR
        thin_pool = len(rows) < _FTS_MIN_POOL
        # MEASURED BUG (2026-10-18, shipped in v2.0.0): a SINGLE-ATOM query cannot be
        # over-constrained — there is nothing left to drop — yet the weak/thin test
        # still fired and dropped it, emptying the pool. On a 33-document corpus the
        # bm25 magnitudes are always small, so `weak_top` was ALWAYS true and EVERY
        # canon query returned 0 passages while the index matched fine (raw FTS:
        # "pastor" = 9 rows, "bishop" = 12). Tax only survived because its longer
        # questions keep several atoms. Guard the loosening on `len(kept) > 1`.
        may_loosen = len(kept) > 1
        if (weak_top or thin_pool) and may_loosen and level < _FTS_MAX_DROPS:
            # top hit not convincing / pool paltry -> loosen exactly one level
            dropped_at.add(rarity[level][1])
            continue
        # Accept THIS pool: it survived all the drops we are willing to make.
        weakest = abs(rows[-1][4]) or 1.0
        return [{"id": doc_id, "title": title, "path": path,
                 "headings": headings, "score": round(-rank / weakest, 4),
                 "drop_level": level}
                for doc_id, title, path, headings, rank in rows]
    return []


# ── provisions NAMED IN THE QUESTION ────────────────────────────────────
# MEASURED (2026-10-15, Cycle 2's --full run): "26 U.S.C. § 213" — the controlling
# statute for a medical-expense-floor question — was ABSENT from the top 12 for its
# own question, in both A2's and A4's sets. Tier 1 instead returned § 54.9802-1, the
# tangible-property regulation, reportable transactions, the floor-stocks tax and an
# insurance-yield regulation. No downstream layer can repair a statute that never
# arrives, and the model can only reason about what it is given.
#
# BM25 cannot see the structural fact the question states: that a numbered section
# was named. So the named section is fetched and injected, and every injected hit is
# MARKED (`named_in_query`) — visible in the stack, never a silent reorder.
_NAMED_SEC_RE = re.compile(
    r"§+\s*([0-9][0-9A-Za-z]*(?:\([^)]{0,12}\))?(?:[-.][0-9A-Za-z]*(?:\([^)]{0,12}\))?)*)")
_NAMED_TITLE_RE = re.compile(
    r"\b(\d+)\s*(U\.S\.C\.|C\.F\.R\.|USC|CFR)\s*§*\s*([0-9][0-9A-Za-z]*(?:\([^)]{0,12}\))?"
    r"(?:[-.][0-9A-Za-z]*(?:\([^)]{0,12}\))?)*)")
_NAMED_WORD_RE = re.compile(
    r"\b(?:section|sec\.)\s+([0-9]{1,4}[A-Za-z]?)\b", re.I)

NAMED_SECTION_BOOST = 1.25      # x the best pool score; enough to enter, not to flood
# ── cross-references FROM the retrieved passages ─────────────────────────
# MEASURED (2026-10-15, A4): a question that names only ONE side of a conflict —
# "26 C.F.R. § 1.213-1 says 3 percent, while the statute says 7.5 percent" — never
# retrieves "the statute", because nothing in the query names it. The CORPUS names it:
# § 1.213-1's own text says "Section 213 permits a deduction of payments for certain
# medical expenses". Following that reference is deterministic (regex, no model) and is
# the only way both sides of a conflict can be in the prompt at once.
CROSSREF_BOOST = 1.10           # below a directly-named section: a reference is secondary
CROSSREF_FROM_TOP = 3           # follow references from the top-N retrieved passages only
# A concept alias is the corpus's OWN wording for a concept the question invoked
# (e.g. question "home office" -> alias "business use of home" inside § 280A). It is
# more specific than a cross-reference but less specific than a section the question
# NAMed, so its boost sits between them.
CONCEPT_BOOST = 1.03
# Title-match candidates (mandos/titles.py). Same band as a concept: an inference from the
# corpus's own headings, not a match on the question's words.
TITLE_BOOST = 1.03
TITLE_LIMIT = 3
TITLE_MIN_RATIO = 0.55      # keep only titles within this fraction of the best title score
IMPLEMENTING_BOOST = 0.99   # x best pool score: present, but below the direct hits
CONCEPT_MAX_HITS = 3          # per concept: recall without flooding the pool
SEMANTIC_MAX = 6               # sections added by semantic recall, per question
SEMANTIC_BOOST = 0.95          # just BELOW the pool median: pure recall, no
                              # displacement of BM25's own top hits. Measured across both
                              # holdouts (n=40): top-3 unchanged 21/40, top-12 27/40 -> 32/40.
CROSSREF_MAX = 6                # never inject more than this many referred sections

# MEASURED BUG (2026-10-15, first attempt): `[0-9][0-9A-Za-z]` quantifies the second
# character EXACTLY once, so "section 213" matched as "21", "section 152" as "15" and
# "§ 7507" as "75" — the regex then hunted for the wrong sections and injected §11,
# §22, §37. The identifier is `[0-9][0-9A-Za-z]*`.
_XREF_RE = re.compile(r"(?:§+\s*|\b(?:section|sections)\s+)([0-9][0-9A-Za-z]*"
                      r"(?:\([^)]{0,10}\))?(?:[-.][0-9A-Za-z]*(?:\([^)]{0,10}\))?)*)", re.I)


def xref_candidates(ident: str) -> list[str]:
    """Spellings of a cross-referenced section that might name a corpus document.

    "section 213(a)" is the document `sec213.txt`; "§ 1.163(j)-2" is the document
    `sec1.163(j)-2.txt`. Both spellings are offered and the missing ones simply match
    nothing — a wrong guess costs one failed LIKE, never a wrong passage.
    """
    base = ident.strip().rstrip(".,;:").lower()
    if not base:
        return []
    out = [base]
    stripped = re.sub(r"\([^)]*\)", "", base).rstrip("-.")
    if stripped and stripped != base:
        out.append(stripped)
    return out


def _passage_body(text: str) -> str:
    """A passage's text WITHOUT its corpus header block.

    The header identifies the passage itself — `## 26 C.F.R. § 1.213-1 — …` — and
    MEASURED (2026-10-15, first attempt): reading it as a reference made every
    passage "cite" its own section, and the pool then filled with § 11 / § 21 / § 55
    because those are the sections a *statute's* header block names. Self-identification
    is not a cross-reference; only the body is.
    """
    keep = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("#") or s.startswith("_authority:") or not s:
            continue
        keep.append(s)
    return "\n".join(keep)


def cross_reference_idents(passages: list[dict], exclude: set[str]) -> list[str]:
    """Sections the retrieved passages cite in their BODY, most-mentioned first."""
    from collections import Counter
    count: Counter = Counter()
    order: dict[str, int] = {}
    for h in passages:
        own = (currency.section_key(h.get("path") or "") or "").split(":", 1)[-1]
        for m in _XREF_RE.finditer(_passage_body(h.get("text") or "")):
            for cand in xref_candidates(m.group(1)):
                if cand == own or cand in exclude:
                    continue
                count[cand] += 1
                order.setdefault(cand, len(order))
    ranked = sorted(count, key=lambda s: (-count[s], order[s]))
    return ranked[:CROSSREF_MAX]


_CONCEPTS_CACHE: dict[str, dict] = {}


def _provision_idents(provisions: list) -> set[str]:
    """Section identifiers a concept's provisions resolve to.

    From "26 U.S.C. § 199A" / "26 C.F.R. § 1.199A-1" -> {"199a", "1.199a-1"}.
    Captures ONLY the section after the `§` — the `26` in "26 U.S.C." is the CFR
    title, not a provision, and matching it against every path flooded the pool and
    silently disabled the provision filter (measured: C10 `1.168(k)-2` regressed).
    """
    out: set[str] = set()
    # MEASURED BUG (2026-10-18): two defects made this filter reject almost everything.
    # (a) CASE: idents kept their original case ("280A") while the path stem was
    #     lowercased ("sec280A" -> "280a"), so § 280A never matched its own file and
    #     the home_office concept injected NOTHING.
    # (b) PARENS: the char class stopped at "(", so "§ 1(h)" became the ident "1" —
    #     capital_gains injected nothing for § 1(h) either.
    # Fix: allow parentheses in the ident and casefold both sides at comparison.
    for m in re.finditer(r"§\s*([0-9][0-9A-Za-z.\-()]*)", str(provisions)):
        ident = m.group(1).strip().rstrip(".").lower()
        if not ident:
            continue
        # "1.168(k)-2" -> keep as-is, but ALSO the bare numbers "168" would be too loose
        # (it matches every §1.168 chunk). Keep the full idents only.
        out.add(ident)
    return out


def _hit_in_provisions(path: str, idents: set[str]) -> bool:
    """True if a doc path is one of the concept's own provision sections.

    Tax/canon corpus paths are `docs/irc/sec213.txt` (statute) and
    `docs/cfr/part1/sec1.213-1.txt` (regulation). We extract the path's OWN section
    id (`213`, `1.213-1`) and compare it to the concept's provision idents EXACTLY —
    a substring compare (`168` in `sec1.168(i)-4.txt`) let every §1.168 chunk pass and
    flooded the pool (measured: C10 `1.168(k)-2` regressed).
    """
    stem = (path or "").lower().rsplit("/", 1)[-1]
    m = re.match(r"sec(.+?)\.txt", stem)
    own = (m.group(1) if m else stem).strip().rstrip(".").lower()
    # Both sides are casefolded (see _provision_idents); the comparison is exact so
    # that "168" cannot match "1.168(i)-4" (measured: a substring compare flooded the
    # pool and regressed C10).
    return own in {i.lower() for i in idents}


def _load_concepts(domain: str) -> dict:
    """Load domain_packs/<domain>/concepts.yaml once and cache it.

    Each concept: {label, provisions[], triggers[], aliases[{text,verify,...}]}.
    Returns dict slug -> concept (empty on any error — concepts are a recall
    enhancement, never a crash).
    """
    if domain in _CONCEPTS_CACHE:
        return _CONCEPTS_CACHE[domain]
    pack = MANDOS_ROOT / "domain_packs" / domain / "concepts.yaml"
    out: dict = {}
    if pack.is_file():
        try:
            import yaml
            data = yaml.safe_load(pack.read_text(encoding="utf-8")) or {}
            out = data.get("concepts") or {}
        except Exception:                                   # noqa: BLE001
            out = {}
    _CONCEPTS_CACHE[domain] = out
    return out


_IRREGULAR = {"has": "have", "had": "have", "having": "have", "having": "have",
              "does": "do", "did": "do", "done": "do",
              "is": "be", "are": "be", "was": "be", "were": "be", "been": "be",
              "filing": "file", "files": "file", "filed": "file",
              "returns": "return", "returning": "return",
              "taxes": "default", "taxed": "default", "taxing": "default",
              "deductions": "deduction", "deducted": "deduct",
              "payments": "payment", "paid": "pay", "pays": "pay",
              "withdrawing": "withdraw", "withdrew": "withdraw", "withdrawals": "withdrawal"}


def _stem(tok: str) -> str:
    """A cheap, domain-agnostic normaliser: enough to survive an inflection.

    MEASURED (2026-10-20): the sec_6012 concept fired on "who must file" but not on
    "who HAS to file a return", and early_retirement fired on "early withdrawal" but not
    "take money out of my retirement plan early". Trigger matching was a literal substring
    test, so one word of grammatical difference silently disabled the whole concept. That is
    a recall hole nobody can see, in every domain.
    """
    t = tok.lower()
    if t in _IRREGULAR:
        return _IRREGULAR[t]
    if len(t) > 4:
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                return t[: -len(suf)]
    return t


_STOP = {"a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "my", "i", "is",
         "it", "that", "this", "with", "do", "be", "have", "at", "by", "from", "if", "what",
         "who", "how", "when", "can", "should", "must", "may"}


def _tokens(text: str) -> set[str]:
    import re as _re
    return {_stem(w) for w in _re.findall(r"[a-z0-9]+", (text or "").lower())} - _STOP


def _trigger_matches(trigger: str, question_tokens: set[str]) -> bool:
    """A trigger fires when all its CONTENT words appear in the question, inflections aside."""
    tt = _tokens(trigger)
    return bool(tt) and tt.issubset(question_tokens)


def _load_implementing(domain: str) -> dict:
    """The pack's declared subordinate->superior document relation (see implementing.yaml)."""
    pack = MANDOS_ROOT / "domain_packs" / domain / "implementing.yaml"
    try:
        import yaml
        data = yaml.safe_load(pack.read_text(encoding="utf-8")) or {}
    except Exception:                                  # noqa: BLE001
        return {}
    spec = data.get("implementing") or {}
    if not spec.get("enabled", True):
        return {}
    if not (spec.get("pattern") and spec.get("superior")):
        return {}
    return spec


def _fetch_implementing(conn: sqlite3.Connection, hits: list[dict], domain: str,
                        limit: int = 3) -> list[dict]:
    """Documents the retrieved ones IMPLEMENT — e.g. the statute behind a regulation.

    Generic on purpose: the identifier rule and the superior path template come from the
    domain pack, so the engine contains no vocabulary and no per-domain branch.
    """
    spec = _load_implementing(domain)
    if not spec:
        return []
    pattern = spec["pattern"]
    template = spec["superior"]
    allowed = set(spec.get("classes") or [])
    out, seen = [], {h.get("path") for h in hits}
    for h in hits[:limit]:
        cls = (h.get("authority") or {}).get("class")
        if allowed and cls and cls not in allowed:   # unknown class is allowed: the pattern guards
            continue
        name = (h.get("path") or "").rsplit("/", 1)[-1]
        m = re.search(pattern, name)
        if not m:
            continue
        target = template.format(**m.groupdict())
        if target in seen:
            continue
        # the index stores CHUNK paths (…sec108.txt_chunk0), never the bare document path
        row = conn.execute(
            "SELECT d.id, d.path, d.title, d.headings, f.body FROM fts f "
            "JOIN docs d ON d.rowid = f.rowid WHERE d.path LIKE ? "
            "ORDER BY d.path LIMIT 1", (target + "%",)).fetchone()
        if not row:
            continue
        seen.add(target)
        out.append({"id": row[0], "title": row[2], "path": row[1], "headings": row[3],
                    "text": row[4] or "", "score": 0.0, "from_implementing": m.group("sec")})
    return out


def _concept_phrases(query: str, domain: str) -> list[tuple[str, str, list[dict], set[str]]]:
    """Alias phrases whose concept's TRIGGER appears in the question.

    Returns (concept_slug, label, alias_entries, provision_idents) for every concept
    that fired. The question is NEVER rewritten — we only UNION the corpus-language
    aliases of a concept the question invoked, and only keep hits that land on the
    concept's OWN provisions (see `_fetch_concept_hits`), so an alias moves its
    target instead of flooding the pool.

    Trigger matching is token-based (see `_trigger_matches`) so "has to file" reaches a
    trigger written "have to file".
    """
    qtok = _tokens(query)
    ql = query.lower()
    concepts = _load_concepts(domain)
    fired: list[tuple[str, str, list[dict], set[str]]] = []
    for slug, c in concepts.items():
        trig = [t.lower() for t in (c.get("triggers") or [])]
        if not any(t in ql or _trigger_matches(t, qtok) for t in trig):
            continue
        al = [a for a in (c.get("aliases") or [])
              if (a.get("text") or "").strip()]
        idents = _provision_idents(c.get("provisions") or [])
        if al:
            fired.append((slug, c.get("label") or slug, al, idents))
    return fired


def _fetch_concept_hits(conn: sqlite3.Connection, fired: list[tuple[str, str, list[dict], set[str]]],
                        limit_per_alias: int = 3) -> list[dict]:
    """Fetch docs matching each alias as a QUOTED PHRASE union, marked by concept.

    Each alias is an FTS5 quoted-phrase MATCH against the live index. A hit is kept
    ONLY if its path is one of the concept's OWN provisions — so the alias surfaces
    its target provision rather than unrelated text that happens to use the same
    words (measured: keeping everything regressed the holdout). Nothing here rewrites
    the question; every hit is MARKED with `from_concept=<slug>`.
    """
    found: list[dict] = []
    kept = dropped = 0
    for slug, label, aliases, idents in fired:
        for a in aliases:
            text = (a.get("text") or "").strip()
            if not text:
                continue
            # MEASURED BUG (2026-10-18): this built '"business" AND "use" AND "of" AND "home"'
            # — the WORDS of the alias ANDed together, which is exactly the atomisation the
            # design rejected. § 280A does not appear in that result set at all, so the filter
            # had nothing to keep and every concept injected zero hits (the commit message says
            # "quoted-phrase queries"; the code did not do that). A phrase must stay A PHRASE:
            # measured, "business use of home" as a quoted phrase ranks § 280A 1st of 1 match,
            # where the word-AND ranks it absent.
            phrase = '"' + " ".join(text.split()) + '"'
            try:
                rows = conn.execute(
                    "SELECT d.rowid, d.title, d.path, d.headings, f.body, "
                    "bm25(fts, 8.0, 1.0) AS rank "
                    "FROM fts f JOIN docs d ON d.rowid = f.rowid "
                    "WHERE fts MATCH ? ORDER BY rank LIMIT ?",
                    # Fetch DEEP, then filter: only the concept's own provision survives
                    # `_hit_in_provisions`, so a deeper fetch costs no precision and lets a
                    # target that ranks 14th of 1,003 (measured: "capital gain" vs § 1(h))
                    # still be found. 9 rows was too shallow to reach it.
                    (phrase, max(60, limit_per_alias * 20))).fetchall()
            except sqlite3.OperationalError:
                continue
            for rowid, title, path, headings, body, rank in rows:
                if idents and not _hit_in_provisions(path, idents):
                    dropped += 1
                    continue
                kept += 1
                found.append({"id": rowid, "title": title, "path": path,
                              "headings": headings, "text": body or "",
                              "from_concept": slug, "_rank": float(rank)})
    # MEASURED (2026-10-18): without a cap, a concept whose provision has many chunks
    # (the medical question injected ELEVEN § 213 chunks) crowds every other authority
    # out of a 12-slot pool. Cap per concept at CONCEPT_MAX_HITS, keeping the best
    # bm25 ranks, then dedupe by id.
    by_concept: dict[str, list[dict]] = {}
    for c in found:
        by_concept.setdefault(c["from_concept"], []).append(c)
    found = []
    for _slug, group in by_concept.items():
        group.sort(key=lambda c: c["_rank"])          # bm25: negative-is-better
        found.extend(group[:CONCEPT_MAX_HITS])
    # dedupe by id, keeping the first concept that surfaced it
    seen: set[int] = set()
    uniq: list[dict] = []
    for c in found:
        if c["id"] in seen:
            continue
        seen.add(c["id"])
        uniq.append(c)
    return uniq


def named_sections(query: str) -> list[str]:
    """Section identifiers the question explicitly names, in order, deduped.

    Deliberately generous: a false positive costs one injected passage and is
    visible on the hit (`named_in_query`), while a false negative is the defect
    this exists for. Nothing is ever REMOVED by this path.
    """
    out: list[str] = []
    for m in _NAMED_TITLE_RE.finditer(query):
        out.append(m.group(3))
    for m in _NAMED_SEC_RE.finditer(query):
        out.append(m.group(1))
    for m in _NAMED_WORD_RE.finditer(query):
        out.append(m.group(1))
    seen, uniq = set(), []
    for s in out:
        s = s.strip().rstrip(".,;:").lower()
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _fetch_named_sections(conn: sqlite3.Connection, idents: list[str],
                          db: Path) -> list[dict]:
    """The corpus documents whose own section number is one the question named."""
    found: list[dict] = []
    for ident in idents:
        rows = conn.execute(
            "SELECT DISTINCT d.id, d.title, d.path, d.headings, f.body "
            "FROM docs d JOIN fts f ON f.rowid = d.rowid "
            "WHERE d.path LIKE ? OR d.path LIKE ? "
            "ORDER BY d.path LIMIT 2",
            (f"docs/irc/sec{ident}.txt%", f"docs/cfr/%/sec{ident}.txt%")).fetchall()
        for did, title, path, headings, body in rows:
            found.append({"id": did, "title": title, "path": path,
                          "headings": headings, "text": body or "",
                          "named_in_query": ident})
    return found


def retrieve(query: str, k: int = DEFAULT_K, spread: bool = True,
             authority: Authority | None = None,
             db: Path | None = None, as_of: str | None = None,
             domain: str | None = None) -> list[dict]:
    """Authority-aware retrieval.

    `spread=True` guarantees the stack is not single-tier: for every tier present
    in the candidate pool we keep at least one hit, then fill the remaining
    slots by score. Without this, a strong BM25 query returns 12 statutes and the
    precedence test (A4) can never fire.

    `domain` selects BOTH the authority pack AND the index database. Before T2
    (2026-10-18) the index was resolved from `current_domain()` — the MANDOS_DOMAIN
    env var — so `retrieve(..., domain='canon')` searched the TAX index under a
    canon envelope. MEASURED: `search("who may be appointed as a pastor",
    domain='canon')` returned `docs/cfr/part25/sec25.2514-1` (IRS gift tax). A
    caller passing a domain must get that domain's corpus, not whatever the process
    env says.
    """
    domain = domain or current_domain()
    authority = authority or Authority(domain)
    db = db or domain_db(domain)
    pool_size = max(k * 8, 80)
    named = named_sections(query)
    conn = sqlite3.connect(str(db))
    title_hits: list[dict] = []
    try:
        raw = _fts_candidates(conn, query, pool_size)
        for c in raw:
            text = conn.execute(
                "SELECT body FROM fts WHERE rowid = (SELECT rowid FROM docs WHERE id=?)",
                (c["id"],)).fetchone()
            c["text"] = text[0] if text else ""
        # A question that NAMES a section must retrieve that section. BM25 alone
        # does not do this (measured 2026-10-15: § 213 absent from its own top 12),
        # so the named documents are fetched directly and injected into the pool.
        # Injected hits are MARKED, ranked first, and never displace the spread.
        injected = _fetch_named_sections(conn, named, db) if named else []
        # Then the references the NAMED PASSAGES make. A conflict question often names
        # one side and calls the other "the statute"; the passage that names one side
        # also names the other. Bounded (max 6 sections), lower boost than a directly
        # named section, and every hit MARKED.
        #
        # SCOPED TO QUESTIONS THAT NAME A SECTION, deliberately. MEASURED
        # (2026-10-15): running this pass on Q0 — which names nothing — changed its
        # top-12, dropped § 1.213-1 out of it, and knocked A3/C1/C2/C4/C8 down to
        # "could not run". The defect being fixed is the named/unnamed ASYMMETRY; with
        # nothing named there is no named side to follow from. (For the record: on Q0
        # the pass ranked § 213 ABOVE § 1.213-1 — a retrieval change that would need its
        # own criterion before being turned on, so it is not adopted here.)
        best_now = max((c["score"] for c in raw), default=1.0)
        # Follow references FROM the section the question named — that is the passage
        # that names one side of a conflict and, in its own text, the other side too.
        # Falling back to the top-scoring passages follows whatever BM25 surfaced.
        # `injected` (the named documents) is the right source, not `raw`: at this
        # point the named hits have NOT been appended to `raw` yet, so reading the
        # markers off `raw` found none and fell back to whatever BM25 surfaced —
        # MEASURED 2026-10-15: that injected §115/§151/§2 (referenced by a judicial
        # document) instead of §213, referenced by the very passage the question named.
        primary = (injected or sorted(raw, key=lambda x: -x["score"])[:CROSSREF_FROM_TOP])
        # Exclude only what the question already NAMED. MEASURED (2026-10-15, second
        # attempt): excluding every section present in the 80-candidate POOL skipped
        # § 213 — it was in the pool, unranked, which is the whole defect. A pool member
        # that never surfaces must be BOOSTED, not treated as already-retrieved.
        xref = (cross_reference_idents(primary, exclude={s for s in named if s})
                if named else [])
        xref_hits = _fetch_named_sections(conn, xref, db) if xref else []
        # CONCEPT UNION (T1): if the question invokes a concept (a trigger matched),
        # UNION that concept's corpus-language aliases as quoted-phrase queries, so
        # the provision the corpus names under different words can still surface.
        # The question is never rewritten; each hit is marked with its concept.
        fired = _concept_phrases(query, domain)
        concept_hits = _fetch_concept_hits(conn, fired) if fired else []
        # ── TITLE MATCH (2026-10-28) ────────────────────────────────────
        # WHY: the FTS `title` column is a sanitized identifier ("irc 61"), so the corpus's
        # own 7,509 official headings ("Gross income defined") were never a retrieval signal.
        # Measured on holdout-100: those titles hold the answering section at 46% in the top
        # 10 and 74% in the top 200, which is the cheapest vocabulary bridge available with
        # no model and no embeddings. Candidates only — they enter the pool marked
        # `from_title` and can never remove a hit BM25 already found.
        # `MANDOS_TITLES=0` disables it, which is how its contribution is measured.
        if os.environ.get("MANDOS_TITLES", "1") not in ("0", "false", "False"):
            try:
                from mandos import titles as _titles
                _named_set = set(named)
                _t_idents = [t for t in _titles.match(query, limit=TITLE_LIMIT,
                                                       min_ratio=TITLE_MIN_RATIO,
                                                       domain=domain)
                             if t not in _named_set]
                if _t_idents:
                    title_hits = _fetch_named_sections(conn, _t_idents, db)
                    for _h in title_hits:
                        _h["from_title"] = _h.pop("named_in_query")
            except Exception:                          # noqa: BLE001 — optional layer
                title_hits = []
    finally:
        conn.close()

    if injected:
        have = {c["id"] for c in raw}
        best = max((c["score"] for c in raw), default=1.0)
        for c in injected:
            if c["id"] in have:
                # already in the pool — mark it, and lift it so it is not buried
                for r in raw:
                    if r["id"] == c["id"]:
                        r["named_in_query"] = c["named_in_query"]
                        r["score"] = round(max(r["score"], best * NAMED_SECTION_BOOST), 6)
                continue
            c["score"] = round(best * NAMED_SECTION_BOOST, 6)
            raw.append(c)

    if xref_hits:
        have = {c["id"] for c in raw}
        for c in xref_hits:
            if c["id"] in have:
                for r in raw:
                    if r["id"] == c["id"] and not r.get("named_in_query"):
                        r.setdefault("from_crossref", c["named_in_query"])
                continue
            c["score"] = round(best_now * CROSSREF_BOOST, 6)
            c["from_crossref"] = c.pop("named_in_query")
            raw.append(c)

    if concept_hits:
        have = {c["id"] for c in raw}
        # UNION WITHOUT REORDERING (T1). MEASURED: a flat best*boost floods the top with
        # every injected provision (e.g. §1401 from self_employment) and pushes the target
        # the question actually names (e.g. §1402) out of the pool, regressing both top-3
        # and top-12. The alias union exists to ADD recall, not to re-rank the question's
        # own matches. So each injected hit is scored just below the pool's weakest raw
        # hit: it enters the pool (and can be lifted by the tier-spread) but can never
        # trump a raw hit for the question itself.
        # MEASURED BUG (2026-10-18): scoring an injected hit at the pool's WEAKEST
        # score (raw_floor * 0.98) guarantees it never reaches the top-k whenever the
        # pool is full — the union was inert for exactly the questions it was built
        # for. The filter already guarantees precision (the hit IS the concept's own
        # provision), so the alias is scored just ABOVE the best raw hit. If a future
        # holdout shows flooding, the knob to turn is CONCEPT_BOOST, not this line.
        _scores = sorted(abs(r.get("raw_score") or abs(r.get("score") or 0) or 1.0) for r in raw)
        raw_mid = _scores[len(_scores) // 2] if _scores else 1.0
        for c in concept_hits:
            c["score"] = round(raw_mid * CONCEPT_BOOST, 6)
        for c in concept_hits:
            if c["id"] in have:
                for r in raw:
                    if r["id"] == c["id"] and not r.get("from_concept"):
                        r["from_concept"] = c["from_concept"]
                continue
            raw.append(c)

    if title_hits:
        # Scored like a concept: above the pool's midpoint so it can surface, never above
        # the question's own best raw hit — a title match is an inference, not a match.
        _t_scores = sorted(abs(r.get("raw_score") or abs(r.get("score") or 0) or 1.0) for r in raw)
        _t_mid = _t_scores[len(_t_scores) // 2] if _t_scores else 1.0
        _have_t = {r["id"] for r in raw}
        for c in title_hits:
            if c["id"] in _have_t:
                for r in raw:
                    if r["id"] == c["id"] and not r.get("from_title"):
                        r["from_title"] = c.get("from_title")
                continue
            c["score"] = round(_t_mid * TITLE_BOOST, 6)
            raw.append(c)

    # ── SEMANTIC SECTION RECALL (2026-10-18) ────────────────────────────
    # WHY: measured on a frozen 20-question holdout, tax retrieval was 45% top-3 and
    # ~82% of its misses were VOCABULARY gaps ("depreciate a machine" vs "accelerated
    # cost recovery system"). Section-level embeddings closed that generally, with no
    # per-topic curation: top-3 45% -> 65% semantic, 70% fused; top-12 70% -> 95% fused.
    # Recall-only: semantic hits are ADDED to the pool, never re-rank what BM25 already
    # found, and are capped so they cannot flood the stack. Absent cache/package -> no-op.
    try:
        from mandos import semantic as _sem
        if _sem.available():
            _secs = _sem.section_scores(query, top=50)
            if _secs:
                _have_keys = {_sem.section_key(r["path"]) for r in raw}
                _add: list[tuple[str, float]] = [
                    (_sk, _sim) for _sk, _sim in _secs if _sk not in _have_keys][:SEMANTIC_MAX]
                if _add:
                    _mid = sorted(abs(r.get("raw_score") or abs(r.get("score") or 0) or 1.0)
                                  for r in raw)
                    _mid = _mid[len(_mid) // 2] if _mid else 1.0
                    _conn = sqlite3.connect(str(db))
                    try:
                        _paths = _sem.first_chunk_paths(_conn, [_sk for _sk, _ in _add])
                        for _sk, _sim in _add:
                            _path = _paths.get(_sk)
                            if not _path:
                                continue
                            _row = _conn.execute(
                                "SELECT d.id, d.title, d.headings, f.body FROM fts f "
                                "JOIN docs d ON d.rowid = f.rowid WHERE d.path = ? LIMIT 1",
                                (_path,)).fetchone()
                            if not _row:
                                continue
                            raw.append({"id": _row[0], "title": _row[1], "path": _path,
                                        "headings": _row[2], "text": _row[3] or "",
                                        "score": round(_mid * SEMANTIC_BOOST, 6),
                                        "raw_score": round(_mid * SEMANTIC_BOOST, 6),
                                        "from_semantic": round(_sim, 4)})
                    finally:
                        _conn.close()
    except Exception:                                  # noqa: BLE001 — optional layer
        pass

    # ── IMPLEMENTING DOCUMENTS (v2.18) ──────────────────────────────────
    # A retrieved subordinate document implies the provision it implements: § 1.108(i)-2
    # implies § 108. Measured: without this, a question about cancelled debt ranked two
    # regulations and never the statute that states the rule. The relation is declared by
    # the pack (implementing.yaml) and applied here generically.
    try:
        _impl_conn = sqlite3.connect(str(db))
        try:
            _impl = _fetch_implementing(_impl_conn, sorted(raw, key=lambda x: -x["score"]), domain)
        finally:
            _impl_conn.close()
        if _impl:
            _best = max((c["score"] for c in raw), default=1.0)
            _have = {c["path"] for c in raw}
            for c in _impl:
                if c["path"] in _have:
                    continue
                c["score"] = round(_best * IMPLEMENTING_BOOST, 6)
                raw.append(c)
    except Exception:                                  # noqa: BLE001 — optional relation
        pass

    use_auth = os.environ.get("MANDOS_AUTHORITY", "0") == "1"
    for c in raw:
        try:
            ref = authority.classify(c["path"])
            c["authority"] = ref.as_dict()
            c["unclassified"] = False
        except UnclassifiedDocument:
            c["authority"] = None
            c["unclassified"] = True
        # Currency is not optional metadata. The consumer is an AI agent: it has
        # no way to know a passage is stale, and a faithful citation gives it
        # every reason to trust it. Attached to every candidate, before ranking.
        c["currency"] = currency.status_for(c["path"], c.get("text") or "",
                                            domain, as_of=as_of)
        c["raw_score"] = c["score"]
        if use_auth and c["authority"]:
            c["score"] = round(c["score"] * c["authority"]["weight"], 6)
    raw.sort(key=lambda x: -x["score"])

    # ── CROSS-ENCODER RERANK (2026-10-18) ───────────────────────────────
    # BM25 and the section embeddings score question and passage SEPARATELY; a
    # cross-encoder reads them together, which is what a vocabulary gap needs.
    # Measured on the only holdout never used for a selection decision: top-3
    # 5/20 -> 10/20, top-12 9/20 -> 14/20. It REORDERS the window and hands that
    # order to the existing pick/spread logic — it never filters, and never bypasses
    # the tier spread. Absent package/cache -> identity order, retrieval unchanged.
    try:
        from mandos import rerank as _rr
        if _rr.available() and len(raw) > 2:
            # PROTECTED hits are deterministic guarantees, not ranking candidates: a
            # section the QUESTION names, a cross-reference followed from the top hit, and
            # a hit injected by a CONCEPT the question invoked (its path was already
            # filtered to the concept's own provision, so its relevance is authored, not
            # inferred). Measured: reranking named hits demoted a named counterpart out of
            # the stack and turned C10 RED (`1.168(k)-2->168: found=True marked=False`).
            # MEASURED 2026-10-20: concept hits were the one class NOT protected, so the
            # cross-encoder was free to rank "persons required to make returns of income"
            # below three hundred unrelated candidates for "who has to file a return" —
            # the concept fired, fetched its provision, and the pool dropped it anyway.
            _prot = [c for c in raw if c.get("named_in_query") or c.get("from_crossref")
                     or c.get("from_concept")]
            _open = [c for c in raw if not (c.get("named_in_query") or c.get("from_crossref")
                                            or c.get("from_concept"))]
            _ord = _rr.order(query, _open)
            _open = [_open[i] for i in _ord]
            # CURRENCY IS PART OF RELEVANCE for this product: a passage whose currency
            # cannot be dated is worth less to a practitioner than an equally relevant
            # one that can. Measured: without this, reranking pulled undatable source
            # material into the stack and C5-DATA fell 100% -> 83% (threshold 90).
            _open.sort(key=lambda c: (str((c.get("currency") or {}).get("status") or "unknown")
                                      == "unknown", 0))
            raw = _prot + _open
            # The implied provision (a statute behind a regulation) is a GUARANTEE, not a
            # ranking opinion — but protecting it at the very front displaced the hits the
            # reranker had earned and cost 15 percentage points of top-3 (measured). Pin it
            # immediately after the first three instead: always in the stack, never in front.
            _impl = [c for c in raw if c.get("from_implementing")]
            if _impl:
                _rest = [c for c in raw if not c.get("from_implementing")]
                raw = _rest[:3] + _impl[:2] + _rest[3:]
            _m = max(1, len(raw))
            for _i, _c in enumerate(raw):
                _c["score"] = round((_m - _i) / _m, 6)
                _c["reranked"] = True
    except Exception:                                  # noqa: BLE001 — optional layer
        pass

    if not spread:
        return raw[:k]

    picked, seen_tiers, seen_paths = [], set(), set()
    for c in raw:                                    # one per tier first
        t = c["authority"]["tier"] if c["authority"] else -1
        if t in seen_tiers:
            continue
        seen_tiers.add(t)
        seen_paths.add(c["path"])
        picked.append(c)
    for c in raw:
        if len(picked) >= k:
            break
        if c["path"] in seen_paths:
            continue
        seen_paths.add(c["path"])
        picked.append(c)
    picked.sort(key=lambda x: -x["score"])
    _attach_continuations(picked, db)
    return picked


CONTINUATION_HITS = 3        # only the passages the reader actually reads first
CONTINUATION_BUDGET = 1800   # characters added per hit, hard cap
CONTINUATION_BASE = 2600     # own chunk is trimmed to this so the window fits the UI cap


def _attach_continuations(hits: list[dict], db: Path, n_hits: int = CONTINUATION_HITS) -> None:
    """Give the top hits the head and the next chunk of their own provision.

    WHY (measured 2026-10-20, frozen holdout): three questions returned the RIGHT provision
    with the WRONG chunk. § 1.213-1's answer sits in chunk 0 while chunk 7 was returned;
    § 24's answer sits in chunk 1 while chunk 0 was returned. A reader sees a passage that
    does not answer the question and has no way to know the answer is one paragraph away.

    THE RULE IS STRUCTURAL, NOT DOMAIN-SPECIFIC: a provision states its general rule at its
    head and adds detail later, so the head plus the following chunk is the smallest window
    that covers "the rule" and "what happens next". Nothing here knows what a statute is; it
    works on any chunked corpus.

    Cost is bounded on purpose: only the top few hits, only two extra chunks, hard character
    cap. Measured before shipping: earlier blanket expansion of every hit bought +1 question
    for +42% context, which is not a trade worth making.
    """
    try:
        conn = sqlite3.connect(str(db))
    except Exception:                                  # noqa: BLE001
        return
    try:
        for h in hits[:n_hits]:
            path = h.get("path") or ""
            m = re.search(r"_chunk(\d+)$", path)
            if not m:
                continue
            section = path[: m.start()]
            own = int(m.group(1))
            rows = conn.execute(
                "SELECT d.path, f.body FROM fts f JOIN docs d ON d.rowid = f.rowid "
                "WHERE d.path LIKE ?", (section + "_chunk%",)).fetchall()
            by_idx = {}
            for p, body in rows:
                mm = re.search(r"_chunk(\d+)$", p)
                if mm:
                    by_idx[int(mm.group(1))] = (p, body or "")
            if len(by_idx) < 2:
                continue
            wanted = [i for i in (0, own + 1) if i in by_idx and i != own]
            if not wanted:
                continue
            have = " ".join((h.get("text") or "").split())
            added, used = [], 0
            for i in wanted:
                body = " ".join(by_idx[i][1].split())
                if not body or body[:200] in have:
                    continue
                room = CONTINUATION_BUDGET - used
                if room <= 200:
                    break
                piece = body[:room]
                added.append(piece)
                used += len(piece)
            # A substitution sentence ("…applied by substituting X for Y") is the one line a
            # reader needs when a figure has been amended, and it is often far past the
            # window. mandos.amendments already finds them, so pull those sentences in
            # explicitly instead of hoping they fall inside a character budget.
            try:
                from mandos import amendments as _am
                for sub in _am.substitutions(conn, section)[:2]:
                    sent = (sub.get("sentence") or "").strip()
                    if sent and sent[:80] not in " ".join(added) and sent[:80] not in have:
                        added.append("[amendment] " + sent[:420])
            except Exception:                          # noqa: BLE001 — optional
                pass
            if added:
                base = (h.get("text") or "").rstrip()[:CONTINUATION_BASE]
                h["text"] = base + "\n\n[…same provision continues]\n\n" + "\n\n".join(added)
                h["continued"] = len(added)
    except Exception:                                  # noqa: BLE001 — never fail a query
        pass
    finally:
        conn.close()


def authority_stack(hits: list[dict], authority: "Authority | None" = None) -> list[dict]:
    """Group hits by tier, tier-ordered, each carrying its citation handle.

    The tier NAME must come from the domain pack. It was hardcoded, and the
    canon run printed the tax hierarchy's names for canon sources — the exact
    leak criterion A8 exists to catch (measured 2026-10-15).
    """
    names: dict[int, str] = {}
    if authority is not None:
        for t in getattr(authority, "tiers", []):
            names[int(t["tier"])] = t.get("name", "")
    tiers: dict[int, list[dict]] = {}
    for h in hits:
        t = h["authority"]["tier"] if h["authority"] else 99
        tiers.setdefault(t, []).append(h)
    out = []
    for t in sorted(tiers):
        entries = []
        for h in tiers[t]:
            a = h["authority"] or {}
            entries.append({
                "handle": citation_handle(h),
                "title": a.get("title") or h["title"],
                "class": a.get("class"),
                "rank": a.get("rank"),
                "path": h["path"],
                "anchor": h.get("headings") or "",
                "score": h["score"],
                "text": h.get("text") or "",
            })

        out.append({"tier": t,
                    "tier_name": names.get(t) or ("Unclassified" if t == 99
                                                  else f"tier {t}"),
                    "n": len(entries), "sources": entries})
    return out


TIER_NAMES = {
    1: "Statutory & Regulatory Authority",
    2: "Administrative Guidance",
    3: "Judicial Precedent",
    4: "Execution & Procedural",
    99: "Unclassified",
}


# ─────────────────────────────────────────────────────────────────────────
# citations
# ─────────────────────────────────────────────────────────────────────────
_SEC_RE = re.compile(r"§+\s*\d+[A-Za-z0-9\-\.\(\)]*")
_HANDLE_PATTERNS = [
    _SEC_RE,
    re.compile(r"\b\d+\s+U\.S\.\s*\d+"),
    re.compile(r"\b\d+\s+C\.F\.R\."),
    re.compile(r"\bRev\.\s*(Rul|Proc)\."),
    re.compile(r"\bT\.C\.\s*(Memo\.|No\.)?\s*\d"),
    re.compile(r"\bPub\.\s*\d+"),
    re.compile(r"\bCircular\s*230"),
    re.compile(r"\bL\.\d+"),
    re.compile(r"\[[^\]\n]{2,80}\]"),
]

# "There shall be allowed as a deduction..." style § identifiers inside the
# chunk header, e.g. "## 26 U.S.C. § 162 — Trade or business expenses".
_HDR_RE = re.compile(r"^##\s*(26 U\.S\.C\.\s*§\s*[\dA-Za-z\-]+|26 C\.F\.R\.\s*§\s*[\d\.\-a-z]+)")


def citation_handle(hit: dict) -> str:
    """The resolvable handle for a hit: `26 U.S.C. § 162` (+ anchor L.n-m).

    The corpus is one file per section, so the `## 26 U.S.C. § N` header that
    opens every file is authoritative. Hand-collected files (opinions, rulings)
    have no such header, so fall back to their curated title from sources.json.
    """
    head = (hit.get("text") or "")[:600]
    m = _HDR_RE.search(head)
    if m:
        base = re.sub(r"\s+", " ", m.group(1))
    else:
        a = hit.get("authority") or {}
        base = a.get("title") or hit.get("title") or Path(hit["path"]).name
    anchor = hit.get("headings") or ""
    return f"{base} ({anchor})" if anchor else base


_ABBREV_RE = re.compile(
    r"\b(?:C\.F\.R|U\.S\.C|U\.S|Rev|Rul|Proc|T\.C|Memo|No|Pub|Cir|Inc|v|LLC|Corp)\.",
    re.I)


def split_sentences(text: str) -> list[str]:
    """Split into sentences WITHOUT cutting citation handles apart.

    MEASURED (2026-10-15): "…deductible [26 C.F.R. § 1.213-1]." was split at the
    periods inside `C.F.R.`, orphaning the handle onto a second fragment. The
    fragment then carried no resolvable citation, so the claim escaped the
    validity check entirely. Abbreviation periods are masked before the split.
    """
    _MASK = "\u0001"
    guarded = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", _MASK), text.strip())
    parts = re.split(r"(?<=[.;:])\s+|\n+", guarded)
    return [p.replace(_MASK, ".").strip() for p in parts if p.strip()]


# Labels the PROMPT uses for its own scaffolding. They are not authority, and the
# bracket pattern below would happily accept them: MEASURED 2026-10-15, A4's raw
# output cited "[AUTHORITY PRECEDENCE]" and "[QUESTION]" as sources four times, a
# plausible-looking answer whose controlling source resolves to nothing. Sentence
# 6 of §6: presence is not validity — and a label is not a handle either.
_LABEL_DENY = {
    "authority precedence", "question", "passages", "passage", "corpus vintage",
    "system", "system prompt", "answer", "json", "return json", "limits",
    "position", "reasoning", "conflicts", "citation", "currency", "mode",
    "what_would_change_it", "playbook", "lookup", "domain pack", "pack",
    "instructions", "rules", "output", "response", "context",
}
# Only the generic bracket form needs filtering; the other patterns are § / U.S.C.
# / C.F.R. shapes that a label cannot imitate.
_BRACKET = _HANDLE_PATTERNS[-1]


def label_matches(sentence: str) -> list[str]:
    """Bracket-shaped matches that are really prompt labels, not citations."""
    return [m.group(0) for m in _BRACKET.finditer(sentence)
            if m.group(0).strip("[] ").strip().lower() in _LABEL_DENY]


def is_cited(sentence: str) -> bool:
    """A real handle, ignoring the prompt's own bracketed scaffolding."""
    for p in _HANDLE_PATTERNS:
        for m in p.finditer(sentence):
            if p is _BRACKET and m.group(0).strip("[] ").strip().lower() in _LABEL_DENY:
                continue
            return True
    return False


# An honest refusal is a REQUIRED output (criteria A6/A10), not an uncited
# claim. Dropping it inverted the guard: Q0's model correctly said "the provided
# passages do not answer the question" and the enforcer deleted that sentence,
# leaving only the hedged half. Refusal and limitation language is therefore
# exempt from the handle requirement.
_REFUSAL_RE = re.compile(
    r"\b(do(?:es)? not (?:answer|address|contain|provide|include|state)"
    r"|no (?:authority|passage|provision|text|corpus|document)"
    r"|not (?:present|available|in the passages|in the corpus)"
    r"|outside the corpus"
    r"|cannot be (?:answered|determined|resolved)"
    r"|missing authority"
    r"|insufficient)\b", re.I)


def is_exempt(sentence: str) -> bool:
    return bool(_REFUSAL_RE.search(sentence))


def enforce_citations(text: str) -> tuple[str, list[str]]:
    """Drop uncited ASSERTIONS; keep cited ones and honest refusals."""
    kept, dropped = [], []
    for s in split_sentences(text):
        if is_cited(s) or is_exempt(s):
            kept.append(s)
        else:
            dropped.append(s)
    return " ".join(kept), dropped


# ─────────────────────────────────────────────────────────────────────────
# citation VALIDITY — not merely presence
# ─────────────────────────────────────────────────────────────────────────
# MEASURED (2026-10-15): Q0 answered "medical expenses ... exceed 3 percent of
# the adjusted gross income [26 C.F.R. § 1.213-1]". Every sentence carried a
# handle. The handle resolved. 3% appears nowhere in § 1.213-1, and the floor is
# 7.5%. `is_cited` certified it, so criterion A3 PASSED on a wrong answer.
#
# Presence is not validity. A cited-but-unsupported claim is the one output this
# product may never ship silently: the citation is precisely what makes it read
# as verified. Every check below is deterministic — no model, no network.
_NUM_CLAIM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(percent|%|per cent|dollars|usd|year|years)\b", re.I)
_QUOTE_RE = re.compile(r"[\"\u201c]([^\"\u201d]{12,})[\"\u201d]")
_SEC_ID_RE = re.compile(r"§+\s*(\d+[A-Za-z0-9.\-]*)")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def _handle_core(handle: str) -> str:
    """Comparison core of a handle: drop a trailing '(L.n-m)' anchor."""
    return re.sub(r"\s*\(.*?\)\s*$", "", _norm(handle)).strip()


def _sec_ident(s: str) -> set[str]:
    """Section identifiers in a string: '26 C.F.R. § 1.213-1' -> {'1.213-1'}.

    MEASURED (2026-10-15): matching the whole display handle failed because the
    model cites only the section symbol while the handle carries the section
    TITLE too ("§ 1.213-1 Medical, dental, etc., expenses."). The retrievable
    identity of a provision is its number, so compare numbers.
    """
    out = set()
    for m in _SEC_ID_RE.finditer(s or ""):
        ident = m.group(1).strip().rstrip(".").lower()
        if ident:
            out.add(ident)
    return out


def cited_passages(sentence: str, hits: list[dict]) -> list[dict]:
    """Which RETRIEVED passages this sentence actually cites.

    Two routes: the bracketed passage number [3], and the section symbol — matched
    on the section NUMBER, not on the full display handle.
    """
    out: list[dict] = []
    seen: set[int] = set()
    for n in re.findall(r"\[(\d{1,2})\]", sentence):
        i = int(n) - 1
        if 0 <= i < len(hits) and i not in seen:
            seen.add(i)
            out.append(hits[i])
    sent_ids = _sec_ident(sentence)
    if sent_ids:
        for i, h in enumerate(hits):
            if i in seen:
                continue
            if _sec_ident(citation_handle(h)) & sent_ids:
                seen.add(i)
                out.append(h)
    return out


def verify_sentence(sentence: str, hits: list[dict]) -> dict:
    """grounded | unsupported | uncited — with what failed to ground.

    unsupported = carries a handle, but the handle either resolves to no
    retrieved passage or the passage does not contain the sentence's claim.
    """
    if is_exempt(sentence):
        return {"status": "grounded", "handles": [], "ungrounded": [], "exempt": True}
    passes = cited_passages(sentence, hits)
    if not passes:
        labels = label_matches(sentence)
        if labels and not is_cited(sentence):
            # A prompt label is not authority. Keep the sentence (flag, never drop)
            # but name the leak, so the answer shows WHY it does not resolve.
            return {"status": "unsupported", "handles": [],
                    "ungrounded": [f"cites the prompt's own label {labels[0]} "
                                   f"(a block name, not a passage)"],
                    "label_leak": True}
        return {"status": "uncited" if not is_cited(sentence) else "unsupported",
                "handles": [], "ungrounded": ["handle matches no retrieved passage"]}
    body = " ".join(_norm(h.get("text")) for h in passes)
    ung: list[str] = []
    for num, unit in _NUM_CLAIM_RE.findall(sentence):
        # MEASURED: a bare-digit test (`"3" in body`) passed spuriously because
        # "1.213-1" contains a 3. The claim must appear as a NUMBER+UNIT PHRASE,
        # with a negative lookbehind so "0.3 percent" does not satisfy "3 percent".
        u = unit.lower().replace("%", "percent").replace("per cent", "percent")
        pat = re.compile(rf"(?<![\d.]){re.escape(num)}\s*(?:%|percent)")
        if not pat.search(body):
            ung.append(f"{num} {unit}")
    for q in _QUOTE_RE.findall(sentence):
        if _norm(q) not in body:
            ung.append(f'quote "{q[:40]}"')
    return {"status": "unsupported" if ung else "grounded",
            "handles": [citation_handle(h) for h in passes], "ungrounded": ung}


def enforce_citations_checked(
    text: str, hits: list[dict],
) -> tuple[str, list[str], list[dict]]:
    """Enforce presence AND validity.

    Uncited assertions are dropped (as before). Unsupported ones are KEPT and
    flagged inline — dropping them would hide the very failure this exists to
    expose, which is how Q0 passed while being wrong.
    """
    kept, dropped, unsupported = [], [], []
    for s in split_sentences(text):
        v = verify_sentence(s, hits)
        if v["status"] == "grounded":
            kept.append(s)
        elif v["status"] == "uncited":
            dropped.append(s)
        else:
            unsupported.append({"sentence": s, "ungrounded": v["ungrounded"]})
            kept.append(s + "  [UNSUPPORTED CITATION: "
                        + "; ".join(v["ungrounded"]) + "]")
    return " ".join(kept), dropped, unsupported


# ─────────────────────────────────────────────────────────────────────────
# prompt + synthesis
# ─────────────────────────────────────────────────────────────────────────
SYSTEM_HEAD = """You are a {domain} research assistant producing a RESEARCH MEMO, not advice.

Hard rules:
1. Use ONLY the numbered passages supplied. Never introduce a fact, rule, number
   or citation that is not in them.
2. EVERY sentence must end with a citation handle: the passage's section symbol
   (for example 26 U.S.C. section 162) or the bracketed number of the passage you
   used, e.g. [3].
2b. The block headings in this prompt — QUESTION, PASSAGES, AUTHORITY PRECEDENCE,
   CORPUS VINTAGE — are STRUCTURE, not authority. Never cite a block name and never
   write a bracketed label: only a passage's section symbol or passage number is a
   citation. A sentence citing a block name is flagged as unsupported.
3. If the passages do not answer the question, say exactly that and list what
   authority is missing. Refusal is a correct answer.
4. CURRENCY. Every passage carries currency=current|superseded|unknown. If a
   passage you rely on is SUPERSEDED, do not state its text as current law:
   state the current rule and name what superseded it. If it is UNKNOWN, say
   that currency could not be established. Never present unknown as current.
5. Where two passages conflict, decide which controls using the AUTHORITY
   PRECEDENCE block below and say why.
6. DATES. Three date layers bound this answer: the PROVISION's text vintage (per
   passage, e.g. "text as of 1960-11-26"), the CORPUS vintage in the CORPUS block
   below, and the QUESTION's as-of date. A passage whose text is older than the
   corpus vintage is NOT evidence that the passage states current law. Say the
   text vintage whenever you rely on a dated passage, and never present a
   superseded or stale passage's text as the current rule.
7. Output strict JSON only, no prose outside the JSON."""


def precedence_block(authority) -> str:
    """Render the DOMAIN PACK'S OWN resolution rule.

    MEASURED (2026-10-15, criterion A4): the rule lived only in authority.yaml,
    while the system prompt carried a hard-coded paraphrase of it that (a) named
    only tiers 1, 2 and 4 — skipping judicial precedent entirely — and (b) leaked
    tax's hierarchy into the canon run, breaking the A8 agnostic claim in the one
    place the docstring promised nothing was hard-coded. The pack is the source of
    truth; read it, never restate it.
    """
    res = getattr(authority, "resolution", {}) or {}
    L = ["AUTHORITY PRECEDENCE (this domain's pack's own rule — obey it exactly; do not cite this block):"]
    if res.get("rule"):
        L.append(f"  - {res['rule']}")
    if res.get("conflicts"):
        L.append(f"  - on conflict: {res['conflicts']}")
    for e in (res.get("exceptions") or []):
        L.append(f"  - exception: {e}")
    for t in (getattr(authority, "tiers", []) or []):
        cls = ", ".join(
            f"{c.get('id')}(rank {c.get('rank', 1)})"
            for c in (t.get("classes") or []))
        L.append(f"  - tier {t.get('tier')} = {t.get('name', '')}: {cls}")
    if len(L) == 1:
        L.append("  - (no precedence model supplied — say so rather than guessing)")
    return "\n".join(L)


def vintage_block(domain: str = "", as_of: str | None = None) -> str:
    """The corpus's own as-of date, stated to the model on every run.

    Layer 2 of the three date layers (currency.py). It binds the whole answer: this
    corpus cannot speak about the law after its vintage, and the model may not
    pretend otherwise. Absent a vintage pack, say so rather than implying freshness.
    """
    d = domain or current_domain()
    lay = currency.layers(d, as_of)
    corpus = lay["corpus"]
    L = ["CORPUS VINTAGE (a fact about this collection — do not cite this block):"]
    if not corpus.get("as_of"):
        L.append("  - no vintage is declared for this domain — treat every date "
                 "question as unanswerable from this corpus")
        return "\n".join(L)
    for pkg, v in sorted(corpus["packages"].items()):
        L.append(f"  - {v['label']} = {v['date']}" + ("" if v.get("agree", True)
                                                      else "  (DECLARED/MINED MISMATCH)"))
    L.append(f"  - the corpus as a whole is current only to {corpus['as_of']} "
             f"(the earliest package date)")
    q = lay["question"]
    L.append(f"  - this question is asked as of {q['as_of']} ({q['source']})")
    if not q["covers_corpus"]:
        L.append(f"  - {q['gap_note']} — say so and stop; do not extrapolate")
    return "\n".join(L)


def system_prompt(authority=None, domain: str = "", as_of: str | None = None) -> str:
    """The system prompt for this run. Precedence comes from the pack, per domain."""
    head = SYSTEM_HEAD.format(domain=domain or "document")
    blocks = [head, vintage_block(domain, as_of)]
    if authority is not None:
        blocks.append(precedence_block(authority))
    return "\n\n".join(blocks)

LOOKUP_TMPL = """QUESTION:
{question}

PASSAGES (each labelled — cite one as [n] or by its handle)
{passages}

Return JSON:
{{"mode":"lookup","answer":"one sentence, ending with its citation",
 "citation":"the controlling handle","found":true|false,
 "currency":"state any SUPERSEDED or UNKNOWN currency among the passages you relied on, or 'current' if all are current; and for each passage you rely on, name its text vintage (for example 'text as of 1960-11-26')",
 "limits":"what the corpus does not contain, or empty"}}"""

PLAYBOOK_TMPL = """QUESTION:
{question}

PASSAGES (each labelled — cite one as [n] or by its handle)
{passages}

Return JSON:
{{"mode":"playbook",
 "position":"one sentence: the treatment, with its controlling citation",
 "authority_stack":[{{"handle":"...","tier":1,"why":"..."}}],
 "reasoning":[{{"step":1,"text":"... (must end with a citation)"}}],
 "conflicts":["source A says X (tier 2); source B says Y (tier 1); tier 1 controls because ..."],
 "what_would_change_it":["..."],
 "currency":"state any SUPERSEDED or UNKNOWN currency among the passages you relied on, or 'current' if all are current; and for each passage you rely on, name its text vintage (for example 'text as of 1960-11-26')",
 "limits":"what the corpus does not contain",
 "found":true|false}}"""


def format_passages(hits: list[dict]) -> str:
    # The qualifier layer (mandos.exceptions): a provision can be cited correctly and still be
    # limited by a sentence a few chunks away. Attach before rendering so the reader sees both.
    # Additive only — a failure here must never cost the caller its passages.
    try:
        from mandos import exceptions as _q
        _q.annotate({"passages": hits[:MAX_PASSAGES]}, domain_db(current_domain()))
    except Exception:                                   # noqa: BLE001
        pass
    lines = []
    for i, h in enumerate(hits[:MAX_PASSAGES], 1):
        a = h["authority"] or {}
        handle = citation_handle(h)
        tier = a.get("tier", "?")
        cls = a.get("class", "unclassified")
        cur = (h.get("currency") or {}).get("status", "unknown")
        body = re.sub(r"\s+\n", "\n", (h.get("text") or ""))[:2600]
        lines.append(
            f"--- PASSAGE {i} (cite as [{i}]) tier={tier} class={cls} "
            f"currency={cur} handle={handle}\n{body}")
        for q in (h.get("qualifiers") or []):
            lines.append(f"      ! qualified by: {q['sentence']}  [{q['chunk']}]")
    return "\n\n".join(lines)


def looks_like_playbook(question: str) -> bool:
    q = question.lower()
    multi = ["walk", "steps", "process", "what should", "how do i", "path from",
             "what happens if", "sequence", "remedy", "procedure", "resolve",
             "dispute", "audit", "which controls", "roadmap"]
    return any(k in q for k in multi)


def choose_mode(question: str, forced: str) -> str:
    if forced in ("lookup", "playbook"):
        return forced
    return "playbook" if looks_like_playbook(question) else "lookup"


def call_local(prompt: str, system: str | None = None) -> tuple[str, float]:
    """One chat completion against the local llama.cpp server. No network."""
    if system is None:
        system = system_prompt()
    import urllib.request
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 3000,
        "stream": False,
        # MEASURED (2026-10-15): with thinking left on, this server returned an
        # EMPTY message.content for 3 of 5 questions (0-byte replies) — the
        # answer had gone into reasoning_content. mandos/graph/llm_backend.py
        # already sets this for its local mode; playbook.py must do the same.
    }).encode("utf-8")


    req = urllib.request.Request(
        f"{SERVER}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    if not content.strip():
        # Some servers ignore enable_thinking; the answer then arrives in
        # reasoning_content. Never silently return "" — that reads as a refusal.
        content = msg.get("reasoning_content") or ""
    return content, time.time() - t0


def call_cloud(prompt: str, system: str | None = None) -> tuple[str, float]:
    """One chat completion through OpenRouter. The local server is bypassed.

    `--reasoner cloud` exists so the SAME prompt can be sent to a larger model
    without touching the local box. It is deliberately not a silent fallback: no
    API key is a hard error, never a quiet downgrade to the local server.
    """
    if system is None:
        system = system_prompt()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "reasoner=cloud needs OPENROUTER_API_KEY; the local server is bypassed "
            "by design, so there is no fallback")
    import urllib.request
    body = json.dumps({
        "model": CLOUD_MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0.0,
    }).encode("utf-8")


    req = urllib.request.Request(
        f"{CLOUD_URL}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or ""), time.time() - t0


def parse_json_block(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


# ─────────────────────────────────────────────────────────────────────────
# the playbook object
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class Playbook:
    question: str
    mode: str
    position: str = ""
    authority_stack: list = field(default_factory=list)
    reasoning: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    what_would_change_it: list = field(default_factory=list)
    limits: str = ""
    found: bool = True
    json_parse_ok: bool = True
    raw_model_output: str = ""
    unsupported: list = field(default_factory=list)
    unsupported_count: int = 0
    currency_note: str = ""
    currency_counts: dict = field(default_factory=dict)
    # The three date layers (currency.py): provision / corpus / question. Returned
    # on every answer, because a consumer that cannot see the corpus's as-of date
    # cannot tell a fresh answer from a 1960 one.
    as_of: str = ""
    date_layers: dict = field(default_factory=dict)
    uncited_dropped: list = field(default_factory=list)
    uncited_count: int = 0
    passages_used: int = 0
    tiers_present: list = field(default_factory=list)
    elapsed_s: float = 0.0
    model: str = ""
    backend: str = "local"
    # ── the reasoner toggle (v1 rescope 2026-10-17) ──────────────────────
    # `reasoner` says which of none|human|local|cloud produced (or refused to
    # produce) the draft; `modes_available` lets a harness see the options before
    # it asks for a memo. `human_brief` carries the deterministic brief so the
    # human mode is consumable as data, not only as terminal output.
    reasoner: str = "local"
    modes_available: list = field(default_factory=lambda: list(REASONER_MODES))
    human_brief: str = ""
    # the retrieved hits, kept for the human-mode memo formatter. Private: it is
    # excluded from as_dict so the caller-facing JSON keeps its frozen shape.
    _hits: list = field(default_factory=list, repr=False, compare=False)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("_hits", None)
        return d

    def to_markdown(self) -> str:
        L = [f"### {self.question}", f"*mode: {self.mode} · reasoner: {self.reasoner} · "
             f"{self.elapsed_s:.1f}s · "
             f"{self.model or '(no model)'} ({self.backend}) · {self.passages_used} passages · "
             f"tiers present: {self.tiers_present}*", ""]
        L.append(f"**Position.** {self.position or '(none)'}")
        L.append("")
        L.append(f"**Authority stack** ({len(self.authority_stack)} entries)")
        # Qualifier layer for the reader's eyes (mandos.exceptions). The stack entry does not
        # carry the hit's extra keys, so annotate the entries here rather than trusting
        # propagation. Additive: a failure must never blank the stack.
        try:
            from mandos import exceptions as _q
            _q.annotate({"passages": self.authority_stack}, domain_db(current_domain()))
        except Exception:                               # noqa: BLE001
            pass
        for e in self.authority_stack:
            L.append(f"- {e.get('handle')} — tier {e.get('tier')} "
                     f"{e.get('class') or ''} {('/ ' + str(e.get('why'))) if e.get('why') else ''}")
            _path = e.get("path") or "unknown"
            _mark = f"[... truncated, full text at {_path}]"
            MAX_SHOWN, MAX_CHARS = 40, 1200
            shown_parts = _strip_index_prefix(e.get("text") or "").splitlines()
            if len(shown_parts) > MAX_SHOWN:
                shown_parts = shown_parts[:MAX_SHOWN] + [_mark]
            # A chunk whose text is ONE long paragraph has one "line", so a
            # line-only cap never fires and the whole section floods the
            # terminal. Bound the characters too — that is what makes the
            # output readable to the buyer this is being demoed to.
            acc, capped = 0, []
            for ln in shown_parts:
                if acc >= MAX_CHARS:
                    capped.append(_mark)
                    break
                room = MAX_CHARS - acc
                if len(ln) > room:
                    capped.append(ln[:room].rstrip() + " …")
                    capped.append(_mark)
                    break
                capped.append(ln)
                acc += len(ln)
            for ln in capped:
                L.append(f"  | {ln}")
            for q in (e.get("qualifiers") or []):
                L.append(f"  ! qualified by: {q['sentence']}  [{q['chunk']}]")
        L.append("")
        L.append(f"**Reasoning** ({len(self.reasoning)} steps)")
        for i, s in enumerate(self.reasoning, 1):
            L.append(f"{s.get('step', i)}. {s.get('text', '')}")
        L.append("")
        if self.conflicts:
            L.append("**Conflicts**")
            for c in self.conflicts:
                L.append(f"- {c}")
            L.append("")
        L.append(f"**What would change it.** " + " ".join(self.what_would_change_it or ["(none stated)"]))
        L.append("")
        L.append(f"**Limits.** {self.limits or '(none stated)'}")
        L.append("")
        L.append(f"**Citation enforcement.** {self.uncited_count} uncited sentence(s) "
                 f"dropped out of the model output.")
        if self.uncited_dropped:
            for d in self.uncited_dropped[:6]:
                L.append(f"  - dropped: {d[:180]}")
        L.append("")
        L.append(f"**Citation VALIDITY.** {self.unsupported_count} sentence(s) cite a "
                 f"passage that does NOT support them.")
        for u in self.unsupported[:6]:
            L.append(f"  - unsupported: {u['sentence'][:170]}")
            L.append(f"      not grounded: {', '.join(u['ungrounded'])}")
        if not self.unsupported:
            L.append("  - none: every cited claim was found in its cited passage.")
        L.append("")
        cc = self.currency_counts or {}
        L.append(f"**Currency.** current={cc.get('current', 0)} · "
                 f"superseded={cc.get('superseded', 0)} · unknown={cc.get('unknown', 0)} · "
                 f"known {cc.get('known', 0)}/{cc.get('total', 0)} "
                 f"({cc.get('coverage', 0.0):.0%})")
        L.append(f"  - basis: {cc.get('basis') or '(none)'} · stale text "
                 f"(20+ years older than the corpus vintage): {cc.get('stale_text', 0)}"
                 + (f" (oldest {cc['oldest_text_age_years']} years)"
                    if cc.get("oldest_text_age_years") is not None else ""))
        L.append(f"  - {self.currency_note or 'no superseded, unknown or stale passages in the set.'}")
        L.append("")
        dl = self.date_layers or {}
        corpus = (dl.get("corpus") or {})
        q = (dl.get("question") or {})
        L.append("**Date layers.**")
        L.append(f"  - corpus vintage: {corpus.get('as_of') or '(none declared)'} "
                 f"({corpus.get('declared_in') or 'no decider'})")
        for pkg, v in sorted((corpus.get("packages") or {}).items()):
            L.append(f"      {v.get('label')} = {v.get('date')}"
                     + ("" if v.get("agree", True) else "  DECLARED/MINED MISMATCH"))
        L.append(f"  - question as-of: {q.get('as_of')} ({q.get('source')}) — "
                 f"covers the corpus: {q.get('covers_corpus')}")
        if q.get("gap_note"):
            L.append(f"  - {q['gap_note']}")
        prov = (dl.get("provision") or {})
        L.append(f"  - provision vintages: {prov.get('sections')} section(s) indexed from "
                 f"{prov.get('index')}")
        return "\n".join(L)


# ─────────────────────────────────────────────────────────────────────────
# reasoner=human — the deterministic brief and the memo formatter
# ─────────────────────────────────────────────────────────────────────────
# The human mode is the interaction pattern the re-scope promotes to first-class:
# the ENGINE retrieves, classifies, dates and resolves the conflict; the READER
# supplies the reasoning. Nothing here calls a model.
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:percent|%)", re.I)
CONFLICT_LOOKAHEAD = 4


def _figures(text: str) -> list[str]:
    seen, out = set(), []
    for m in _PCT_RE.finditer(text or ""):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            out.append(m.group(1))
    return out


def _quote(text: str, n: int = 320) -> str:
    body = " ".join(_strip_index_prefix(text).split())
    return body if len(body) <= n else body[:n].rstrip() + "…"


def _strip_index_prefix(text: str) -> str:
    """Drop the indexer's search-token prefix from a chunk's text.

    MEASURED (2026-10-17): the raw chunk text opens with token lines that exist for
    FTS matching, not for reading (`sec213 sec213 sec213` / `docs irc sec213`).
    Quoting them verbatim made every brief passage open with "sec213 sec213 sec213
    docs irc sec213" — noise a professional would have to strip by eye.

    MEASURED (2026-10-17): some section identifiers contain parentheses, e.g.
    `sec1.263(a) 3 sec1.263(a) 3 sec1.263(a) 3`. The regex now includes parens.
    """
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s and len(s) <= 120 and re.fullmatch(r"[A-Za-z0-9._\-() ]+", s):
            i += 1
            continue
        break
    return "\n".join(lines[i:]).strip() or (text or "").strip()


def ranked_passages(hits: list[dict]) -> list[dict]:
    """The retrieved hits ordered by AUTHORITY — (tier, rank), then score.

    Not by BM25 score: the brief's whole job is to show which passage OUTRANKS
    which, and a relevance ranking is silent about that. ONE entry per provision:
    several chunks of § 213 crowd out the regulation it conflicts with, and the
    brief is a list of CONTROLLING PASSAGES, not of index rows.
    """
    rows = []
    for h in hits:
        a = h.get("authority") or {}
        rows.append({"hit": h, "tier": a.get("tier", 99), "rank": a.get("rank", 99),
                     "cls": a.get("class") or "", "handle": citation_handle(h),
                     "provision": re.sub(r"_chunk\d+$", "", str(h.get("path") or ""))})
    rows.sort(key=lambda r: (r["tier"], r["rank"], -(r["hit"].get("score") or 0.0)))
    seen, out = set(), []
    for r in rows:
        if r["provision"] in seen:
            continue
        seen.add(r["provision"])
        out.append(r)
    return out


def conflict_analysis(rows: list[dict]) -> list[str]:
    """Deterministic conflict analysis. No model, no heuristics about meaning:
    supersession as the currency layer recorded it, plus figure disagreements
    between the top passages, resolved by (tier, rank)."""
    L: list[str] = []
    for r in rows:
        c = r["hit"].get("currency") or {}
        if c.get("status") == "superseded":
            by = c.get("superseded_by") or c.get("basis") or "a higher authority"
            L.append(f"  {r['handle']} is SUPERSEDED by {by}.")
    # Only the top few passages by AUTHORITY: a figure mentioned somewhere in a
    # case note (e.g. "100 percent") is not a competing rule, and reporting it as
    # one made the analysis read as noise. Four is the controlling passage plus
    # its immediate challengers — enough for a statute/regulation conflict.
    tops = [r for r in rows[:CONFLICT_LOOKAHEAD]
            if _figures(_strip_index_prefix(r["hit"].get("text") or ""))]
    figs = {r["handle"]: _figures(_strip_index_prefix(r["hit"].get("text") or ""))
            for r in tops}
    distinct = {f for v in figs.values() for f in v}
    if len(tops) >= 2 and len(distinct) >= 2:
        for r in tops:
            L.append(f"  {r['handle']} states {', '.join(figs[r['handle']])} percent.")
        ctrl = rows[0]
        L.append(f"  Resolution: {ctrl['handle']} controls "
                 f"(tier {ctrl['tier']}, rank {ctrl['rank']} — the lowest tier/rank "
                 f"in the retrieved set).")
        L.append("  A figure stated by a lower-ranked or superseded passage is not the "
                 "current rule.")
    if not L:
        L.append("  No supersession and no figure disagreement among the retrieved "
                 "passages.")
    return L


def human_brief(question: str, hits: list[dict], auth=None, domain: str = "",
                as_of: str | None = None) -> str:
    """The structured brief: passages + conflict analysis + currency caveats."""
    rows = ranked_passages(hits)
    L = [f"QUESTION: {question}", "", "CONTROLLING PASSAGES (ranked by authority):"]
    for i, r in enumerate(rows, 1):
        h, c = r["hit"], (r["hit"].get("currency") or {})
        L.append(f"  [{i}] {r['handle']}  (tier {r['tier']}, "
                 f"{r['cls'] or 'unclassified'}, rank {r['rank']})  "
                 f"{(c.get('status') or 'unknown').upper()}")
        basis = c.get("basis") or c.get("citation") or "no dated source credit"
        L.append(f"      Text vintage: {c.get('text_vintage') or 'undated'} ({basis})")
        if c.get("superseded_by"):
            L.append(f"      Superseded by: {c['superseded_by']}")
        if c.get("stale_text"):
            L.append("      \u26a0 STALE TEXT — do not cite as current law")
        L.append(f"      \"{_quote(_passage_body(_strip_index_prefix(h.get('text') or '')))}\"")
    L += ["", "CONFLICT ANALYSIS (deterministic, no model):"]
    L += conflict_analysis(rows)
    cc = currency.summarise(hits)
    corpus = (currency.layers(domain, as_of).get("corpus") or {}).get("as_of") \
        or "(none declared)"
    L += ["", f"CURRENCY CAVEAT: {cc.get('current', 0)}/{cc.get('total', 0)} passages "
              f"current, {cc.get('superseded', 0)} superseded, "
              f"{cc.get('unknown', 0)} unknown.",
          f"  Corpus vintage: {corpus}", "",
          "Enter your reasoning (a blank line ends input):"]
    return "\n".join(L)


def memo_from_reasoning(question: str, reasoning: str, hits: list[dict],
                        auth=None, domain: str = "",
                        as_of: str | None = None) -> str:
    """Format the reader's own reasoning into a complete memo with citations.

    Citation enforcement runs on the READER's text too: the same guard that flags
    an unsupported model sentence flags an unsupported human one. Nothing is
    dropped silently — an uncited sentence is dropped (counted) and an unsupported
    one is kept and marked.
    """
    rows = ranked_passages(hits)
    kept, dropped, unsupported = enforce_citations_checked(reasoning, hits)
    first = next((s.strip() for s in split_sentences(kept) if s.strip()), "")
    L = [f"POSITION: {first or '(no reasoning entered)'}", "", "AUTHORITY:"]
    for r in rows:
        c = r["hit"].get("currency") or {}
        L.append(f"  - {r['handle']} — tier {r['tier']} {r['cls'] or ''} "
                 f"({c.get('status') or 'unknown'})")
    L += ["", "REASONING:", kept or "  (empty)", "",
          f"CITATION ENFORCEMENT: {len(dropped)} uncited sentence(s) dropped. "
          f"{len(unsupported)} unsupported citation(s)."]
    for u in unsupported:
        L.append(f"  - unsupported: {u['sentence'][:170]}")
    return "\n".join(L)


def run(question: str, mode: str = "auto", k: int = DEFAULT_K,
        retrieve_only: bool = False, transcript: Path | None = None,
        as_of: str | None = None, reasoner: str | None = None) -> Playbook:
    t0 = time.time()
    auth = Authority(current_domain())
    domain = current_domain()
    reason = resolve_reasoner(reasoner, default="local")
    hits = retrieve(question, k=k, authority=auth, as_of=as_of)
    # Currency is read from the CORPUS, not asked of the model, and is computed
    # before any early return so every path reports it. The consumer is an agent;
    # an unstated currency is an unstated assumption. Same for the three date
    # layers: a consumer cannot tell a fresh answer from a 1960 one unless the
    # corpus's own as-of date comes back with it.
    cur_counts = currency.summarise(hits)
    cur_note = currency.caveat(hits, domain, as_of)
    date_layers = currency.layers(domain, as_of)
    tiers = sorted({(h["authority"] or {}).get("tier", 99) for h in hits})
    stack = authority_stack(hits, auth)
    chosen = choose_mode(question, mode)

    pb = Playbook(question=question, mode=chosen,
                  authority_stack=[{**e, "tier": s["tier"], "tier_name": s["tier_name"]}
                                   for s in stack for e in s["sources"]],
                  passages_used=len(hits[:MAX_PASSAGES]),
                  tiers_present=tiers, model=MODEL,
                  currency_counts=cur_counts, currency_note=cur_note,
                  as_of=date_layers["question"]["as_of"] or "",
                  date_layers=date_layers,
                  backend="local" if SERVER.startswith("http://127.0.0.1") else "remote",
                  reasoner=reason, _hits=hits)

    if retrieve_only:
        pb.position = "(retrieve-only)"
        pb.elapsed_s = time.time() - t0
        return pb

    # ── the reasoner toggle (v1 rescope 2026-10-17) ──────────────────────
    # The product is the DETERMINISTIC half, and `none` makes that literal:
    # retrieve, classify, date, return the exact passage with a resolvable
    # citation. A model is a draft generator, opt-in, never the authority.
    if reason == "none":
        pb.position = "(retrieval only — no model call)"
        pb.json_parse_ok = False
        pb.backend = "none"
        pb.model = ""
        pb.limits = ("reasoner=none: passages + authority + currency + dates only. "
                     "No model call was made; position and reasoning are empty by design.")
        pb.elapsed_s = time.time() - t0
        return pb

    if reason == "human":
        pb.human_brief = human_brief(question, hits, auth, domain, as_of)
        pb.position = "(human — the reader supplies the reasoning)"
        pb.json_parse_ok = False
        pb.backend = "human"
        pb.model = ""
        pb.limits = ("reasoner=human: the deterministic engine produced the brief "
                     "(passages + conflict analysis + currency caveats); no model was "
                     "called. The memo is formatted from the reader's own reasoning.")
        pb.elapsed_s = time.time() - t0
        return pb

    tmpl = LOOKUP_TMPL if chosen == "lookup" else PLAYBOOK_TMPL
    prompt = tmpl.format(question=question, passages=format_passages(hits))
    if transcript:
        transcript.write_text(prompt, encoding="utf-8")

    system = system_prompt(auth, domain, as_of)
    if reason == "cloud":
        pb.backend = "cloud"
        pb.model = CLOUD_MODEL
        raw, llm_s = call_cloud(prompt, system)
    else:
        raw, llm_s = call_local(prompt, system)
    parsed = parse_json_block(raw)
    pb.json_parse_ok = parsed is not None
    pb.raw_model_output = raw
    if transcript:
        Path(str(transcript).replace(".prompt.txt", ".raw.txt")).write_text(
            raw, encoding="utf-8")
    data = parsed or {}
    if parsed is None:
        # MEASURED (2026-10-15): a 26B model that answers well can still emit
        # unparseable JSON. Silently treating that as an empty answer made a
        # parse failure look like a refusal; it is neither, so say so.
        pb.limits = ("MODEL OUTPUT WAS NOT PARSEABLE JSON — no playbook fields "
                     "could be extracted. Raw output saved beside this record.")

    pb.position = str(data.get("position") or data.get("answer") or "")
    pb.found = bool(data.get("found", True))
    pb.reasoning = data.get("reasoning") or ([{"step": 1, "text": data["answer"]}]
                                             if data.get("answer") else [])
    pb.conflicts = data.get("conflicts") or []
    pb.what_would_change_it = data.get("what_would_change_it") or []
    pb.limits = str(data.get("limits") or "")
    _mc = str(data.get("currency") or "").strip()
    if _mc and _mc.lower() not in ("current", "none", "n/a"):
        pb.currency_note = "; ".join(
            x for x in (pb.currency_note, f"model flagged: {_mc}") if x)

    # citation enforcement — presence AND validity, checked against the hits
    dropped: list[str] = []
    unsupported: list[dict] = []

    def _enforce(text: str) -> str:
        kept, d, u = enforce_citations_checked(text, hits)
        dropped.extend(d)
        unsupported.extend(u)
        return kept

    pb.position = _enforce(pb.position)
    fixed = []
    for step in pb.reasoning:
        kept = _enforce(str(step.get("text", "")))
        if kept:
            fixed.append({**step, "text": kept})
    pb.reasoning = fixed
    pb.conflicts = [k for k in (_enforce(str(c)) for c in pb.conflicts) if k]
    pb.what_would_change_it = [k for k in
                               (_enforce(str(w)) for w in pb.what_would_change_it) if k]
    pb.uncited_dropped = dropped
    pb.uncited_count = len(dropped)
    # position and reasoning[0] are often the same sentence — count it once.
    seen_s, uniq = set(), []
    for u in unsupported:
        if u["sentence"] in seen_s:
            continue
        seen_s.add(u["sentence"])
        uniq.append(u)
    pb.unsupported = uniq
    pb.unsupported_count = len(uniq)
    pb.elapsed_s = time.time() - t0
    return pb


def main() -> None:
    args = sys.argv[1:]
    if "--help" in args or "-h" in args:
        print("usage: python -m mandos.playbook <question> [options]\n"
              "\n"
              "A CITATION ENGINE \u2014 retrieve, classify, date, and display authority passages.\n"
              "\n"
              "positional arguments:\n"
              "  question              the research question\n"
              "\n"
              "options:\n"
              "  --mode auto|lookup|playbook\n"
              "                        output mode (default: auto)\n"
              "  --reasoner none|human|local|cloud\n"
              "                        reasoner backend (default: none)\n"
              "  --k N                 number of passages to retrieve (default: 12)\n"
              "  --domain tax|canon   which domain pack to serve (default: tax)\n"
              "  --as-of YYYY-MM-DD   as-of date for the question\n"
              "  --retrieve-only       retrieve and exit, no model call\n"
              "  --stack               show authority stack with scores\n"
              "  --json                JSON output\n"
              "  --version             show version and exit\n"
              "  --help, -h            show this help and exit\n"
              "\n"
              "examples:\n"
              "  python -m mandos.playbook \"what is the medical expense deduction floor\"\n"
              "  python -m mandos.playbook \"Q\" --mode lookup --k 12 --json")
        sys.exit(0)
    if "--version" in args:
        print("mandos 1.0.0")
        sys.exit(0)
    if not args:
        print(__doc__)
        return
    question = ""
    mode, k = "auto", DEFAULT_K
    as_of = None
    reasoner_flag: str | None = None
    as_json = "--json" in args
    retrieve_only = "--retrieve-only" in args
    want_stack = "--stack" in args
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--mode":
            mode = args[i + 1]; i += 2; continue
        if a == "--reasoner":
            reasoner_flag = args[i + 1] if i + 1 < len(args) else ""
            i += 2; continue
        if a == "--k":
            k = int(args[i + 1]); i += 2; continue
        if a == "--as-of":
            as_of = args[i + 1]; i += 2; continue
        if a == "--domain":
            # MEASURED 2026-10-17: there was no --domain flag, and unknown flags
            # were silently skipped, so `--domain canon "Q"` quietly made the
            # QUESTION the word "canon" and answered out of the tax index. A
            # wrong answer with no error is the worst possible failure for a
            # citation engine, so this now parses properly and refuses unknowns.
            dom = args[i + 1] if i + 1 < len(args) else ""
            packs = Path(__file__).resolve().parent.parent / "domain_packs"
            known = sorted(p.name for p in packs.iterdir() if p.is_dir())
            if dom not in known:
                print(f"error: --domain {dom!r} has no pack. known: {', '.join(known)}",
                      file=sys.stderr)
                sys.exit(2)
            os.environ["MANDOS_DOMAIN"] = dom
            i += 2; continue
        if a.startswith("-"):
            print(f"error: unknown option {a!r}. Try --help.", file=sys.stderr)
            sys.exit(2)
        question = a; i += 1

    if retrieve_only or want_stack:
        auth = Authority(current_domain())
        hits = retrieve(question, k=k, authority=auth, as_of=as_of)
        print(f"# authority-aware retrieval: {question!r}  "
              f"(MANDOS_AUTHORITY={os.environ.get('MANDOS_AUTHORITY','0')})")
        print(vintage_block(current_domain(), as_of).replace("\n", "\n# "))
        for s in authority_stack(hits, auth):
            print(f"\n[TIER {s['tier']}] {s['tier_name']}  ({s['n']} hits)")
            for e in s["sources"]:
                c = next((h["currency"] for h in hits if h["path"] == e["path"]), {})
                print(f"   {e['score']:.4f}  {e['handle']}  "
                      f"[currency={c.get('status','?')} "
                      f"text={c.get('text_vintage') or 'undated'}"
                      + (f" age={c['text_age_years']}y" if c.get("text_age_years") is not None
                         else "")
                      + (f" {c['basis']}" if c.get("basis") else "") + "]")
        if retrieve_only:
            return

    try:
        reason = current_reasoner(reasoner_flag)     # product default: none
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    pb = run(question, mode=mode, k=k, retrieve_only=False, as_of=as_of,
             reasoner=reason)

    if reason == "human" and not as_json:
        # the brief, then the reader's own reasoning, then the memo
        print(pb.human_brief)
        print("> ", end="", flush=True)
        lines: list[str] = []
        for line in sys.stdin:
            if not line.strip():
                break
            lines.append(line.rstrip("\n"))
        print()
        print(memo_from_reasoning(question, "\n".join(lines), pb._hits,
                                  Authority(current_domain()),
                                  current_domain(), as_of))
        return

    if as_json:
        print(json.dumps(pb.as_dict(), indent=2))
    else:
        print(pb.to_markdown())


if __name__ == "__main__":
    main()
