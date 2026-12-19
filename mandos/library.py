# -*- coding: utf-8 -*-
"""
mandos/library.py — the induced classification layer.  §2.6 Session 2, deliverable 2.

    Cluster a swept corpus with BM25 term vectors and let the hubs name themselves.

    python mandos/library.py --list                 # show the hubs as they stand
    python mandos/library.py --rebuild [--k N]      # re-cluster
    python mandos/library.py --rename hub-3f2a91c4 "Divorce paperwork"
    python mandos/library.py --which "invoice"      # which hub holds a document

  Network-blocked proof for both layers lives in `data/sweep/airgap_probe.py`:
      python data/sweep/airgap_probe.py

WHAT THIS IS
  The *induced* layer. Structure is derived from the corpus, never imposed on it —
  cluster first, then name. A user's rename is a first-class input and survives a
  re-run (hubs are re-matched to their previous selves by document overlap).

WHAT THIS IS NOT
  This is NOT the authority model. `authority.yaml` (Session 1) classifies *source
  classes* — which authority outranks which — and that comes from law, fixed. This
  file classifies *the user's own documents* and comes from the corpus. Two
  orthogonal layers; conflating them is the classic parallel-run failure. If you
  catch yourself writing a precedence rule here, stop.

MECHANISM (no embeddings, no model, no GPU, no network)
  per-document TF-IDF over the house tokenizer  ->  L2 normalise  ->
  spherical k-means (cosine, deterministic seed)  ->  name each cluster from its
  own most distinctive terms  ->  expose the clusters as hubs, every document
  keeping its citation anchor.

Storage lives beside the sweep: `data/sweep/hubs.json`, `data/sweep/hub_names.json`,
`data/sweep/hubs/*.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

if "PYTHONPATH" in os.environ:
    del os.environ["PYTHONPATH"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STORE = PROJECT_ROOT / "data" / "sweep"

if str(PROJECT_ROOT) not in sys.path:          # mandos_init.py lives at the project root
    sys.path.insert(0, str(PROJECT_ROOT))

from mandos_init import tokenize  # same tokenizer as the sweep — one definition

SEED = 20261015
MIN_DF, MAX_DF_RATIO = 2, 0.60
MAX_ITER = 40
JACCARD_CARRY = 0.34      # (retained for reference; core containment is used instead)
CORE_CARRY = 0.40         # Dice overlap needed to inherit a previous hub's identity
MIN_CORE_OVERLAP = 2      # two shared documents is the smallest meaningful core
K_TOLERANCE = 0.95        # simplest k within 95% of the best silhouette wins

# Structural vocabulary carries no topical signal: it is what markup-heavy files
# (saved HTML, slide decks, spreadsheets) have in common regardless of subject.
# Without this, "Const / Font / Color" is a hub name on a CSS-heavy folder.
STRUCTURAL_VOCAB = {
    "html", "body", "div", "span", "style", "font", "color", "background", "width",
    "height", "margin", "padding", "border", "class", "script", "const", "var",
    "function", "return", "document", "window", "xml", "version", "encoding",
    "http", "www", "com", "href", "src", "alt", "title", "meta", "charset",
    "rgb", "px", "em", "rem", "arial", "helvetica", "sans", "serif", "px",
    "true", "false", "null", "value", "type", "name", "id", "text", "data",
    "sheet", "row", "col", "cell", "slide", "notes", "paragraph",
}


# ═══════════════════════════════════════════════════════════════════════════
#  Vectors
# ═══════════════════════════════════════════════════════════════════════════
def load_docs(db: Path) -> dict[str, dict]:
    """One entry per document: {path, ext, anchors[], tf Counter, norm}."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT path, ext, heading, text FROM docs ORDER BY path").fetchall()
    con.close()

    docs: dict[str, dict] = {}
    for path, ext, heading, text in rows:
        d = docs.setdefault(path, {"path": path, "ext": ext, "anchors": [],
                                   "text": [], "tf": Counter()})
        d["anchors"].append(heading)
        if len(d["text"]) < 4:
            d["text"].append(text)
        for t in tokenize(text):
            if len(t) >= 3 and not t.isdigit():
                d["tf"][t] += 1
    return docs


def build_vectors(docs: dict[str, dict]) -> None:
    """TF-IDF, L2-normalised in place. Mutates each doc with `vec` and `norm`."""
    n = len(docs)
    df = Counter()
    for d in docs.values():
        for t in d["tf"]:
            df[t] += 1

    vocab = {t for t, c in df.items()
             if MIN_DF <= c <= max(MIN_DF, int(MAX_DF_RATIO * n))
             and t not in STRUCTURAL_VOCAB}

    for d in docs.values():
        vec = {}
        for t, c in d["tf"].items():
            if t not in vocab:
                continue
            vec[t] = (1.0 + math.log(c)) * math.log(1.0 + n / df[t])
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        d["vec"] = {t: v / norm for t, v in vec.items()}
        d["norm"] = norm


def cosine(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())


# ═══════════════════════════════════════════════════════════════════════════
#  Spherical k-means (cosine), deterministic
# ═══════════════════════════════════════════════════════════════════════════
def kmeans(docs: dict[str, dict], k: int) -> tuple[list[set[str]], list[dict]]:
    rng = random.Random(SEED)
    keys = sorted(docs)
    k = max(1, min(k, len(keys)))

    # k-means++ on cosine distance
    centroids = [dict(docs[keys[rng.randrange(len(keys))]]["vec"])]
    while len(centroids) < k:
        d2, best = [], None
        for key in keys:
            v = docs[key]["vec"]
            sim = max(cosine(v, c) for c in centroids)
            dist = max(0.0, 1.0 - sim) ** 2
            d2.append(dist)
            best = best or 0.0
        total = sum(d2)
        if total <= 0:
            centroids.append(dict(docs[keys[rng.randrange(len(keys))]]["vec"]))
            continue
        r, acc = rng.random() * total, 0.0
        for key, dist in zip(keys, d2):
            acc += dist
            if acc >= r:
                centroids.append(dict(docs[key]["vec"]))
                break
        else:
            centroids.append(dict(docs[keys[-1]]["vec"]))

    assign: dict[str, int] = {}
    for _ in range(MAX_ITER):
        moved = 0
        for key in keys:
            v = docs[key]["vec"]
            best_i = max(range(len(centroids)), key=lambda i: cosine(v, centroids[i]))
            if assign.get(key) != best_i:
                assign[key] = best_i
                moved += 1
        clusters = [set() for _ in centroids]
        for key, i in assign.items():
            clusters[i].add(key)
        new_centroids = []
        for i, members in enumerate(clusters):
            acc: dict[str, float] = defaultdict(float)
            for key in members:
                for t, val in docs[key]["vec"].items():
                    acc[t] += val
            norm = math.sqrt(sum(v * v for v in acc.values())) or 1.0
            new_centroids.append({t: v / norm for t, v in acc.items()})
        centroids = new_centroids
        if moved == 0:
            break

    clusters = [s for s in clusters if s]
    return clusters, centroids


def silhouette(docs: dict[str, dict], clusters: list[set[str]],
               sample_cap: int = 800) -> float:
    """Mean silhouette on cosine distance. Standard k selection criterion.

    Singletons score 0, so k that shreds the corpus into one-document hubs is
    penalised naturally rather than rewarded for "tight" clusters.
    """
    keys = sorted(docs)
    if len(keys) > sample_cap:
        keys = random.Random(SEED).sample(keys, sample_cap)
    member_of = {k: i for i, c in enumerate(clusters) for k in c}
    scores = []
    for key in keys:
        own = member_of[key]
        vk = docs[key]["vec"]
        a_vals, b_vals = [], []
        for j, group in enumerate(clusters):
            dists = [1.0 - cosine(vk, docs[o]["vec"]) for o in group if o != key]
            if not dists:
                continue
            mean = sum(dists) / len(dists)
            (a_vals if j == own else b_vals).append(mean)
        if not a_vals or not b_vals:
            scores.append(0.0)
            continue
        a, b = a_vals[0], min(b_vals)
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return sum(scores) / len(scores) if scores else -1.0


# ═══════════════════════════════════════════════════════════════════════════
#  Naming — the cluster names itself from its own most distinctive terms
# ═══════════════════════════════════════════════════════════════════════════
def name_cluster(members: set[str], docs: dict[str, dict], taken: set[str],
                 top: int = 3) -> tuple[str, list[str]]:
    in_c: Counter = Counter()
    for key in members:
        in_c.update(docs[key]["tf"])
    corpus: Counter = Counter()
    for d in docs.values():
        corpus.update(d["tf"])

    n_members, n_docs = len(members), len(docs)
    scored = []
    for term, c in in_c.items():
        if c < 2 or term in taken or len(term) < 4 or term.isdigit():
            continue
        share_in = c / max(1, sum(in_c.values()))
        share_all = corpus[term] / max(1, sum(corpus.values()))
        scored.append((share_in / (share_all + 1e-12), term))
    scored.sort(reverse=True)

    vocal = [t for _, t in scored[:top]]
    if not vocal:
        vocal = [t for _, t in scored[:top]] or ["miscellany"]
    taken.update(vocal)
    return " / ".join(w.capitalize() for w in vocal), vocal


# ═══════════════════════════════════════════════════════════════════════════
#  Identity across runs — this is what makes a user rename survive
# ═══════════════════════════════════════════════════════════════════════════
def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def carry_identity(clusters: list[set[str]], prev: list[dict]) -> list[dict | None]:
    """For each new cluster, the previous hub it continues — or None.

    Matching is by Dice overlap, not by Jaccard over the whole membership, and not
    by containment either. The three candidates on the split/grow case:

        old hub 11 docs, continuation cluster 6 docs sharing 6
            Jaccard     6/11  = 0.55   <- passes, barely, and fails once it splits further
            containment 6/6   = 1.00   <- passes, but so does a 1-doc cluster that
                                         happens to be a subset: it steals the identity
                                         while holding 9% of the hub's documents
            Dice        12/17 = 0.71   <- passes, and the subset thief scores 0.17

    Dice punishes a small cluster claiming a big hub while still tracking genuine
    splits and merges. Matched best-first, one-to-one.
    """
    pairs = []
    for i, members in enumerate(clusters):
        for hub in prev:
            old = set(hub.get("docs", []))
            shared = len(members & old)
            if shared == 0:
                continue
            if shared < min(MIN_CORE_OVERLAP, len(members), len(old)):
                continue
            dice = 2 * shared / (len(members) + len(old))
            pairs.append((dice, i, hub["hub_id"], hub))

    out: list[dict | None] = [None] * len(clusters)
    taken_clusters, taken_hubs = set(), set()
    for containment, i, hub_id, hub in sorted(pairs, key=lambda p: -p[0]):
        if containment < CORE_CARRY or i in taken_clusters or hub_id in taken_hubs:
            continue
        out[i] = hub
        taken_clusters.add(i)
        taken_hubs.add(hub_id)
    return out


def new_hub_id(terms: list[str], existing: set[str]) -> str:
    base = hashlib.sha1("|".join(sorted(terms)).encode()).hexdigest()[:8]
    hid, i = f"hub-{base}", 0
    while hid in existing:
        i += 1
        hid = f"hub-{base}{i}"
    return hid


# ═══════════════════════════════════════════════════════════════════════════
#  Build
# ═══════════════════════════════════════════════════════════════════════════
def build_hubs(store: Path, k: int | None = None, verbose: bool = True) -> dict:
    docs = load_docs(store / "sweep_index.db")
    if not docs:
        return {"hubs": [], "note": "sweep store is empty — run mandos_init.py first"}
    build_vectors(docs)

    prev_hubs, prev_names = load_hub_files(store)

    if k is None:
        ceiling = min(10, max(2, round(len(docs) ** 0.5)))
        results = []
        for cand in range(2, ceiling + 1):
            cl, ce = kmeans(docs, cand)
            results.append((cand, cl, ce, silhouette(docs, cl)))
            if verbose:
                print(f"    k={cand:>2}  silhouette={results[-1][3]:+.3f}  "
                      f"sizes={sorted((len(c) for c in cl), reverse=True)}")
        best_q = max(r[3] for r in results)
        # Prefer the simplest structure that is nearly as good: more hubs is not
        # automatically better curation, and silhouette on sparse term vectors
        # rises with k long after the clusters stop being meaningful.
        chosen = next(r for r in results if r[3] >= K_TOLERANCE * best_q)
        clusters, centroids = chosen[1], chosen[2]
        if verbose:
            print(f"    -> k chosen = {chosen[0]} (best silhouette {best_q:+.3f} at "
                  f"k={max(results, key=lambda r: r[3])[0]}; simplest within "
                  f"{K_TOLERANCE:.0%} of it)")
    else:
        clusters, centroids = kmeans(docs, k)

    carried = carry_identity(clusters, prev_hubs)
    taken: set[str] = set()
    existing_ids = {h["hub_id"] for h in prev_hubs}
    hubs = []

    for members, old in zip(clusters, carried):
        auto_name, terms = name_cluster(members, docs, taken)
        if old:
            hid = old["hub_id"]
            # Only a USER rename is sticky. An auto-generated name belongs to the
            # cluster it was derived from; if membership moves, the name must be
            # re-derived, or a hub ends up labelled with terms it no longer holds.
            name = prev_names.get(hid) or auto_name
        else:
            hid = new_hub_id(terms, existing_ids | {h["hub_id"] for h in hubs})
            name = auto_name
        existing_ids.add(hid)

        sample = sorted(members, key=lambda p: -len(docs[p]["text"][0]))[:4]
        hubs.append({
            "hub_id": hid,
            "name": name,
            "auto_name": auto_name,
            "renamed": bool(prev_names.get(hid)),
            "terms": terms,
            "doc_count": len(members),
            "docs": sorted(members),
            "sample": sample,
        })

    hubs.sort(key=lambda h: (-h["doc_count"], h["name"]))
    (store / "hubs.json").write_text(json.dumps(
        {"k": len(hubs), "docs": len(docs), "hubs": hubs}, indent=1), encoding="utf-8")
    write_hub_markdown(store, hubs)
    return {"k": len(hubs), "docs": len(docs), "hubs": hubs}


def load_hub_files(store: Path) -> tuple[list[dict], dict[str, str]]:
    hp, np_ = store / "hubs.json", store / "hub_names.json"
    hubs = json.loads(hp.read_text(encoding="utf-8"))["hubs"] if hp.is_file() else []
    names = json.loads(np_.read_text(encoding="utf-8")) if np_.is_file() else {}
    return hubs, names


def write_hub_markdown(store: Path, hubs: list[dict]) -> None:
    out = store / "hubs"
    out.mkdir(exist_ok=True)
    lines = ["# Induced hubs", "",
             f"{len(hubs)} hubs over the swept corpus. Generated by `mandos/library.py`.",
             "A rename here is preserved on the next run.", "",
             "| Hub | id | Documents | Distinctive terms |", "|---|---|---|---|"]
    for h in hubs:
        fn = f"{h['hub_id']}.md"
        (out / fn).write_text(
            f"# {h['name']}\n\n"
            f"*induced hub `{h['hub_id']}` — {h['doc_count']} documents — "
            f"terms: {', '.join(h['terms'])}*\n\n"
            + "\n".join(f"- `{p}`" for p in h["docs"]) + "\n", encoding="utf-8")
        lines.append(f"| {h['name']}{' (renamed)' if h['renamed'] else ''} | `{h['hub_id']}` | "
                     f"{h['doc_count']} | {', '.join(h['terms'])} |")
    (store / "hubs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def show(store: Path) -> int:
    hubs, names = load_hub_files(store)
    if not hubs:
        print("no hubs yet — run: python mandos/library.py --rebuild")
        return 0
    total = sum(h["doc_count"] for h in hubs) or 1
    for h in hubs:
        pct = 100 * h["doc_count"] / total
        print(f"\n{h['name']}  [{h['hub_id']}]  {h['doc_count']} docs ({pct:.0f}%)"
              f"{'  RENAMED' if names.get(h['hub_id']) else ''}")
        print(f"   terms: {', '.join(h['terms'])}")
        for p in h["sample"]:
            print(f"   · {p}")
    live = {h["hub_id"] for h in hubs}
    orphans = {k: v for k, v in names.items() if k not in live}
    if orphans:
        # A rename is the user's own work. If a re-clustering dissolves the hub it
        # was attached to, the name is KEPT and surfaced — silently dropping it
        # would destroy the only human input in the whole layer.
        print(f"\nRENAMES WHOSE HUB DISSOLVED (kept, not applied — pick a new hub):")
        for hid, name in orphans.items():
            print(f"   {name!r}  (was {hid})")
    print(f"\n{len(hubs)} hubs · {total} documents · rename: "
          f"python mandos/library.py --rename <hub-id> \"New name\"")
    return 0


def cmd_rename(store: Path, hub_id: str, name: str | None) -> int:
    hubs, names = load_hub_files(store)
    ids = {h["hub_id"] for h in hubs}
    if hub_id not in ids:
        print(f"unknown hub id: {hub_id}  (known: {', '.join(sorted(ids))})", file=sys.stderr)
        return 2
    if name:
        names[hub_id] = name
    else:
        names.pop(hub_id, None)
    (store / "hub_names.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    for h in hubs:
        if h["hub_id"] == hub_id:
            h["name"] = names.get(hub_id, h["auto_name"])
            h["renamed"] = hub_id in names
    (store / "hubs.json").write_text(
        json.dumps({"k": len(hubs), "docs": sum(h["doc_count"] for h in hubs), "hubs": hubs},
                   indent=1), encoding="utf-8")
    write_hub_markdown(store, hubs)
    print(f"{hub_id} -> {names.get(hub_id, '(auto)')}")
    return 0


def cmd_which(store: Path, needle: str) -> int:
    hubs, _ = load_hub_files(store)
    needle = needle.lower()
    hits = 0
    for h in hubs:
        for p in h["docs"]:
            if needle in p.lower():
                print(f"{h['name']}  [{h['hub_id']}]\n   {p}")
                hits += 1
    if not hits:
        print(f"no document matches {needle!r}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Induced classification layer for a swept corpus.")
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rename", nargs=2, metavar=("HUB_ID", "NAME"))
    ap.add_argument("--unname", metavar="HUB_ID")
    ap.add_argument("--which", metavar="SUBSTRING")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    store = Path(args.store).resolve()
    if not (store / "sweep_index.db").is_file():
        print(f"no sweep store at {store} — run mandos_init.py first", file=sys.stderr)
        return 2

    if args.rename:
        return cmd_rename(store, args.rename[0], args.rename[1])
    if args.unname:
        return cmd_rename(store, args.unname, None)
    if args.which:
        return cmd_which(store, args.which)
    if args.rebuild or args.k:
        res = build_hubs(store, args.k, verbose=not args.quiet)
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            print(f"\n{res['k']} hubs over {res['docs']} documents.")
        return show(store) if not args.json else 0
    return show(store)


if __name__ == "__main__":
    sys.exit(main())
