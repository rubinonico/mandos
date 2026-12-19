"""authority.py — the authority (precedence) model as DATA.

Reads domain_packs/<domain>/authority.yaml and artifacts/<domain>/sources.json
and answers one question for any corpus document: (tier, class, rank).

Design rules that matter:
  * No ML and no guessing. A document resolves by explicit metadata, by
    hand-curated table, or by its SOURCE URL — never by its filename alone
    (plan §5 risk 5: a misclassified doc makes the precedence test meaningless).
  * Unclassifiable is an ERROR, not a default. Returning a tier-4 default would
    silently let an unranked source rank below a statute it might control.
  * The tier weights are data too, so a second domain (canon) changes the
    hierarchy by swapping one file and nothing else (criterion A8).

Public API:
    auth = Authority("default")
    auth.classify("docs/irc/irc_title26_2023_sec150-181.txt_chunk3")
        -> AuthorityRef(tier=1, cls='statute', rank=1, title=..., source_url=...)
    auth.rerank(hits)          # visible authority-aware re-rank
    auth.describe(ref)         # '26 U.S.C. § 162 (tier 1 statute, rank 1)'
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml
except ImportError:                                    # pragma: no cover
    yaml = None

MANDOS_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = MANDOS_ROOT / "artifacts"
PACKS = MANDOS_ROOT / "domain_packs"

_CHUNK_SUF = re.compile(r"(_chunk|_row|_rec)\d+$")


class UnclassifiedDocument(Exception):
    """Raised when a corpus document cannot be given an authority position.

    Deliberately loud: an unclassified document has no precedence, so letting it
    through would corrupt the conflict test (A4) without any visible symptom.
    """


@dataclass
class AuthorityRef:
    tier: int
    cls: str
    rank: int
    title: str = ""
    source_url: str = ""
    weight: float = 1.0
    resolution: str = ""            # how it was resolved (audit trail)

    @property
    def label(self) -> str:
        return f"tier {self.tier} {self.cls} rank {self.rank}"

    def as_dict(self) -> dict:
        return {"tier": self.tier, "class": self.cls, "rank": self.rank,
                "weight": self.weight, "title": self.title,
                "source_url": self.source_url, "resolution": self.resolution}


class Authority:
    """Loads one domain's precedence model + corpus metadata."""

    def __init__(self, domain: str = "default", pack_dir: Path | None = None,
                 sources_path: Path | None = None):
        self.domain = domain
        self.available = True
        self.pack_dir = Path(pack_dir) if pack_dir else PACKS / domain
        self.sources_path = (Path(sources_path) if sources_path
                             else ARTIFACTS / domain / "sources.json")
        self._load()

    # ── loading ──────────────────────────────────────────────────────────
    def _load(self) -> None:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read authority.yaml")
        ypath = self.pack_dir / "authority.yaml"
        if not ypath.is_file():
            # No precedence model for this pack. That is a legitimate state: the
            # authority ladder is optional, and a corpus with one source class
            # has nothing to rank. Degrade to "no tier" rather than refusing to
            # answer at all.
            self.available = False
            self.tiers = []
            self.weights = {}
            self.resolution = {}
            self.source_defaults = {}
            self._class_rank = {}
            self._generated = {}
            self._hand = {}
            return
        self.available = True
        doc = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}

        self.tiers: list[dict] = doc.get("tiers", [])
        self.weights: dict[int, float] = {
            int(k): float(v) for k, v in (doc.get("weights") or {}).items()}
        self.resolution: dict = doc.get("resolution", {})
        self.source_defaults: dict = doc.get("source_defaults", {})

        # (tier, class) -> rank, straight off the table
        self._class_rank: dict[tuple[int, str], int] = {}
        for t in self.tiers:
            for c in t.get("classes", []):
                self._class_rank[(int(t["tier"]), c["id"])] = int(c.get("rank", 1))

        gen: dict[str, dict] = {}
        hand: dict[str, dict] = {}
        if self.sources_path.is_file():
            src = json.loads(self.sources_path.read_text(encoding="utf-8"))
            gen = {self._norm(k): v for k, v in (src.get("generated") or {}).items()}
            for d in src.get("documents", []):
                f = d.get("file")
                if not f:
                    continue
                key = str(f).replace("\\", "/")
                for pre in (f"artifacts/{self.domain}/", f"{self.domain}/", "artifacts/"):
                    if key.startswith(pre):
                        key = key[len(pre):]
                        break
                key = self._norm(key)
                hand[key] = d
                hand.setdefault("basename:" + Path(key).name, d)
        self._generated = gen
        self._hand = hand

    @staticmethod
    def _norm(rel: str) -> str:
        rel = str(rel).replace("\\", "/")
        rel = _CHUNK_SUF.sub("", rel)
        return rel.lstrip("/")

    # ── classification ───────────────────────────────────────────────────
    def classify(self, doc: str) -> AuthorityRef:
        rel = self._norm(doc)

        # 1. explicit generated metadata (the corpus builder wrote it)
        m = self._generated.get(rel)
        if m:
            return self._ref(m, "sources.json/generated")

        # 2. hand-curated table, by path then by basename
        h = self._hand.get(rel) or self._hand.get("basename:" + Path(rel).name)
        if h:
            return self._ref(h, "sources.json/documents")

        # 3. source-URL defaults from authority.yaml (substring match)
        url = self._source_url_for(rel)
        if url:
            for frag, (tier, cls, rank) in self.source_defaults.items():
                if frag in url:
                    return self._ref({"tier": tier, "class": cls, "rank": rank,
                                      "title": Path(rel).stem,
                                      "source_url": url},
                                     f"source_defaults[{frag}]")

        # No filename fallback. A document that cannot be resolved by explicit metadata,
        # the hand-curated table, or its source URL has NO authority position, and saying
        # so loudly is the point: the removed fallback classified by filename prefix,
        # which let an opinion named `irc_*.txt` resolve to "tier 1 statute rank 1" at
        # weight 1.0 — the same weight as the Internal Revenue Code. It violated this
        # module's own docstring rule ("never by its filename alone"). Measured before
        # removal: it carried exactly 8 chunk rows / 4 documents, all docs/judicial/
        # SCOTUS cases, now covered by source_defaults instead.
        raise UnclassifiedDocument(rel)

    def _ref(self, m: dict, resolution: str) -> AuthorityRef:
        tier = int(m["tier"])
        cls = str(m.get("class", "unknown"))
        rank = int(m.get("rank") or self._class_rank.get((tier, cls), 1))
        return AuthorityRef(tier=tier, cls=cls, rank=rank,
                            title=m.get("title", ""),
                            source_url=m.get("source_url") or m.get("url", ""),
                            weight=self.weight(tier), resolution=resolution)

    def _source_url_for(self, rel: str) -> str:
        for key in (rel, "basename:" + Path(rel).name):
            m = self._generated.get(key) or self._hand.get(key)
            if m:
                u = m.get("source_url") or m.get("url")
                if u:
                    return u
        # hand docs written by the collection agents carry the URL in-file
        p = ARTIFACTS / self.domain / rel
        if p.is_file():
            try:
                head = p.read_text(encoding="utf-8", errors="replace")[:1200]
            except OSError:
                return ""
            m = re.search(r"^Source URL:\s*(\S+)", head, re.M)
            if m:
                return m.group(1)
        return ""

    # ── scoring ──────────────────────────────────────────────────────────
    def weight(self, tier: int) -> float:
        return float(self.weights.get(int(tier), 1.0))

    def rerank(self, hits: list[dict], floor: float = 0.0) -> list[dict]:
        """Authority-aware re-rank: final = bm25_score * weight(tier).

        Every returned hit carries its tier/class/rank so the reasoning layer
        can SEE the demotion instead of inheriting a silently reordered list
        (plan §5 risk 4). Unclassifiable hits are KEPT at the given weight and
        flagged -- dropping them would hide authority the corpus does have.
        """
        out = []
        for h in hits:
            h = dict(h)
            try:
                ref = self.classify(h.get("path") or h.get("id") or "")
                h["authority"] = ref.as_dict()
                h["raw_score"] = h.get("score", 0.0)
                h["score"] = round(float(h.get("score", 0.0)) * ref.weight, 6)
                h["unclassified"] = False
            except UnclassifiedDocument:
                h["authority"] = None
                h["raw_score"] = h.get("score", 0.0)
                h["unclassified"] = True
            out.append(h)
        out.sort(key=lambda x: -x.get("score", 0.0))
        return [h for h in out if h.get("score", 0.0) >= floor]

    def describe(self, ref: AuthorityRef) -> str:
        return f"{ref.title or 'document'} ({ref.label})"

    # ── coverage (the Phase 2 check) ─────────────────────────────────────
    def coverage(self, db_path: Path) -> dict:
        """Every indexed document in a BM25 db must resolve to a tier."""
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        paths = [r[0] for r in conn.execute("SELECT DISTINCT path FROM docs")]
        conn.close()
        ok, bad = 0, []
        for p in paths:
            try:
                self.classify(p)
                ok += 1
            except UnclassifiedDocument:
                bad.append(p)
        return {"total": len(paths), "classified": ok,
                "unclassified": bad, "coverage": (ok / len(paths)) if paths else 0.0}


def _default_db() -> Path:
    """The install's single index, resolved through mandos.paths."""
    from mandos.paths import BM25_DB
    return BM25_DB()


if __name__ == "__main__":
    a = Authority("default")
    db = _default_db()
    cov = a.coverage(db)
    print(f"db: {db}")
    print(f"tier table: {len(a.tiers)} tiers, weights={a.weights}")
    print(f"documents: {cov['total']}  classified: {cov['classified']}  "
          f"coverage: {cov['coverage']*100:.1f}%")
    if cov["unclassified"]:
        print("UNCLASSIFIED:")
        for p in cov["unclassified"][:40]:
            print("   ", p)
        raise SystemExit(1)
    print("OK — 0 unclassified")
