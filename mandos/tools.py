"""tools.py — the stable tool contract (plan §8: D2/D3, finish line L3).

WHY THIS EXISTS
---------------
Mandos is *a tool for a local AI to use*. Until this file, the only caller-facing
surface was a CLI whose output format nobody had frozen, and `run()` returned a
dataclass. An agent cannot consume "run the script and read the markdown".

    The contract is five names, JSON in, JSON out:
        search    -> the passages, each with its authority and its currency
        authority -> how the corpus classifies one source
        currency  -> is this passage still the law, and as of WHEN (three date layers)
        lookup    -> one line + its controlling citation           (needs the model)
        playbook  -> the full memo object                          (needs the model)

TWO RULES THAT SHAPE IT
-----------------------
1. **Money for the caller, not just the prompt (D3).** Currency and the three date
   layers are attached to the RESPONSE. Cycle 2 wired them into the model's prompt;
   that helps the model answer but tells the CALLER nothing, and the caller is the
   one that must decide whether to trust the answer.
2. **Fail as data, never as a traceback.** Every response is
   `{"ok": bool, "tool": str, "domain": str, ...}`. An unreachable model produces
   `ok: false` + `error`, so a harness can branch on it instead of parsing stderr.

`CONTRACT` is data, and D2 asserts against it: a refactor that quietly drops
`currency` or `date_layers` from an output fails the suite rather than the caller.

CLI:
    python -m mandos.tools search --json '{"question": "...", "k": 5}'
    python -m mandos.tools currency --json '{"path": "docs/cfr/part1/sec1.213-1.txt_chunk0"}'
    python -m mandos.tools --list
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MANDOS_ROOT = Path(__file__).resolve().parent.parent
if str(MANDOS_ROOT) not in sys.path:
    sys.path.insert(0, str(MANDOS_ROOT))

# ── the contract, as data ────────────────────────────────────────────────
# `model: True` = the tool calls the local LLM. `out` = keys the response MUST
# carry when ok. `in` = accepted payload keys (all optional unless marked).
CONTRACT: dict[str, dict] = {
    "search": {
        "model": False,
        "in": ["question", "k", "as_of", "scope", "tenant"],
        "required_in": ["question"],
        "out": ["question", "domain", "scope", "tenant", "passages", "count", "currency",
                "currency_counts", "date_layers", "as_of",
                "reasoner", "modes_available"],
        "passage_fields": ["handle", "path", "tier", "class", "rank", "score",
                           "currency", "text_vintage", "text_age_years",
                           "named_in_query", "anchor", "text", "corpus_class"],
        "enum": {"scope": ["authority", "entity", "both"]},
        "doc": "Retrieve passages for a question. No model. `scope` selects the corpus, and "
               "the two corpora are NEVER interleaved: 'authority' (default) is the law on "
               "one legal ladder; 'entity' is the firm's own documents on a fact ladder with "
               "no legal tier; 'both' returns lanes{authority, entity}. An instrument can "
               "never outrank a statute. Each passage carries its own authority "
               "classification and its currency. Also reports the active reasoner and the "
               "modes the harness may ask for, so it knows what is available before it "
               "calls lookup/playbook.",
    },
    "authority": {
        "model": False,
        "in": ["path", "as_of"],
        "required_in": ["path"],
        "out": ["path", "tier", "class", "rank", "weight", "title", "resolution",
                "tiers_available", "currency", "date_layers"],
        "doc": "How this domain classifies one corpus source: (tier, class, rank), "
               "plus that source's currency and the domain's date layers.",
    },
    "currency": {
        "model": False,
        "in": ["path", "text", "as_of"],
        "required_in": ["path"],
        "out": ["path", "status", "basis", "text_vintage", "text_vintage_precision",
                "citation", "evidence", "text_age_years", "stale_text", "corpus_vintage",
                "as_of", "covers_as_of", "layers", "currency", "date_layers"],
        "doc": "Is the law in this passage still the law, and as of when. Returns the "
               "three date layers (provision / corpus / question) with the passage.",
    },
    "lookup": {
        "model": True,
        "in": ["question", "k", "as_of", "reasoner"],
        "required_in": ["question"],
        "out": ["question", "mode", "answer", "citation", "found", "limits",
                "currency", "currency_counts", "date_layers", "as_of",
                "unsupported_count", "model", "reasoner", "elapsed_s"],
        "doc": "One-line answer + its controlling citation. Needs a model: pass "
               "reasoner=local|cloud (reasoner=none returns passages, not an answer).",
    },
    "playbook": {
        "model": True,
        "in": ["question", "k", "as_of", "reasoner"],
        "required_in": ["question"],
        "out": ["question", "mode", "position", "authority_stack", "reasoning",
                "conflicts", "what_would_change_it", "limits", "found",
                "currency", "currency_counts", "date_layers", "as_of",
                "unsupported_count", "model", "reasoner", "modes_available",
                "human_brief", "elapsed_s"],
        "doc": "The full memo object. Needs a model — pass reasoner=local|cloud — or "
               "reasoner=human for the deterministic brief the reader reasons over.",
    },
}


def tool_names() -> list[str]:
    return list(CONTRACT)


def _envelope(tool: str, domain: str, **kw) -> dict:
    base = {"ok": kw.pop("ok", True), "tool": tool, "domain": domain}
    base.update(kw)
    return base


def _err(tool: str, domain: str, exc: BaseException) -> dict:
    return _envelope(tool, domain, ok=False,
                     error=f"{type(exc).__name__}: {exc}")


# ── the tools ────────────────────────────────────────────────────────────
def _shape(hits: list[dict]) -> list[dict]:
    """Authority hits -> the passage shape every caller sees. One place, no drift."""
    from mandos.playbook import citation_handle
    out = []
    for h in hits:
        c = h.get("currency") or {}
        a = h.get("authority") or {}
        out.append({
            "handle": citation_handle(h), "path": h["path"],
            "tier": a.get("tier"), "class": a.get("class"), "rank": a.get("rank"),
            "score": h.get("score"), "anchor": h.get("headings") or "",
            "currency": c.get("status"), "text_vintage": c.get("text_vintage"),
            "text_age_years": c.get("text_age_years"),
            "named_in_query": h.get("named_in_query"),
            "from_concept": h.get("from_concept"),
            "from_semantic": h.get("from_semantic"),
            "drop_level": h.get("drop_level"),
            "text": (h.get("text") or "")[:5000],   # own chunk + continuation window
            "corpus_class": "authority",
        })
    return out


def search(question: str, k: int = 12, domain: str | None = None,
           as_of: str | None = None, scope: str = "authority",
           tenant: str | None = None) -> dict:
    """Retrieve passages.

    `scope` separates the two corpora and NEVER interleaves them:
      "authority" (default) — the Code / regulations / guidance, one legal ladder
      "entity"              — the firm's own documents, a FACT ladder, no legal tier
      "both"                — returns `lanes: {authority: [...], entity: [...]}`
    A contract clause cannot outrank a statute, so it is never mixed into one ranking.

    `tenant` names WHICH CLIENT's documents the entity lane may read. Isolation is
    structural (one index file per domain+tenant), and the failure mode is deliberate: if a
    tenant is named and its index does not exist, the result is EMPTY with a reason — never a
    quiet fallback to the default index, because that would hand one client another's files.
    """
    from mandos import currency as cur
    from mandos.authority import Authority
    from mandos.playbook import (citation_handle, current_domain, current_reasoner,
                                 REASONER_MODES, retrieve)
    d = domain or current_domain()

    def _rec(res: dict) -> dict:
        """Append the evidence record, then hand the result back untouched.

        A ValueError from tenant/path mismatch is NOT caught here: a silent failure in the
        record is a silent gap in what the engine can prove. Anything else that stops the
        write (a read-only disk, a full volume) must also be visible to the caller.
        """
        from mandos import evidence as _ev
        _ev.record(question, res, tenant=(tenant or "default"),
                   vintage=(res.get("corpus_vintage") or res.get("as_of")))
        return res

    if scope in ("entity", "both"):
        from mandos import corpora
        who = tenant or "default"
        ent_db = corpora.index_path(d, who)
        if tenant and not ent_db.exists():
            # A named tenant with no index must NEVER fall back to another tenant's
            # documents. Empty + a reason beats a quiet cross-client read.
            return {"ok": True, "tool": "search", "domain": d, "scope": scope,
                    "tenant": who, "question": question, "count": 0, "passages": [],
                    "reason": f"no entity index for tenant {who!r} — nothing was read"}
        ent = corpora.search(ent_db, question, k=k)
        if scope == "entity":
            meta = corpora.index_meta(ent_db)
            return _rec({"ok": True, "tool": "search", "domain": d, "scope": "entity",
                         "tenant": who, "question": question, "count": len(ent), "passages": ent,
                         "entity_index": meta,
                         "note": "entity corpus only: none of these is legal authority"})
        hits = retrieve(question, k=k, authority=Authority(d), as_of=as_of, domain=d)
        auth = _shape(hits)
        meta = corpora.index_meta(ent_db)
        return {"ok": True, "tool": "search", "domain": d, "scope": "both",
                "tenant": who,
                "question": question, "count": len(auth) + len(ent),
                "lanes": {"authority": {"ladder": "statute > regulation > guidance",
                                        "passages": auth},
                          "entity": {"ladder": "executed copy > draft; amendment > original",
                                     "passages": ent}},
                "entity_index": meta,
                "note": "two lanes: authority is law, entity is the firm's own documents"}
    hits = retrieve(question, k=k, authority=Authority(d), as_of=as_of, domain=d)
    passages = _shape(hits)
    result = _envelope("search", d, question=question, count=len(passages),
                       scope="authority", tenant=tenant or "default",
                       passages=passages, currency=[p["currency"] for p in passages],
                       currency_counts=cur.summarise(hits),
                       date_layers=cur.layers(d, as_of),
                       as_of=cur.layers(d, as_of)["question"]["as_of"],
                       # the harness must know what it may ask for BEFORE it calls
                       # lookup/playbook — and the deterministic answer is the default.
                       reasoner=current_reasoner(),
                       modes_available=list(REASONER_MODES))
    # Qualifier layer: the same provision may contain the sentence that limits this passage.
    # Attached to PASSAGES (not answer text) because the default reasoner is `none`.
    try:
        from mandos import exceptions as _q
        from mandos.playbook import domain_db
        _q.annotate(result, domain_db(d))
    except Exception:                                   # noqa: BLE001 — additive layer
        pass
    return _rec(result)


def authority(path: str, domain: str | None = None,
              as_of: str | None = None) -> dict:
    """The argument is named `path` because that is the key the contract declares.

    MEASURED (2026-10-15): the first version took `source`, so every harness call
    sending {"path": …} came back "bad arguments: unexpected keyword argument" —
    a contract that does not match its own declaration is not a contract.

    It also returns the source's currency and the domain's date layers. A caller
    asking "what is this source worth?" needs to know both what it IS and whether it
    is still the law — and for a domain with no vintage pack (canon) the layers come
    back empty on purpose, which is the honest answer.
    """
    from mandos import currency as cur
    from mandos.authority import Authority, UnclassifiedDocument
    from mandos.playbook import current_domain
    d = domain or current_domain()
    auth = Authority(d)
    layers = cur.layers(d, as_of)
    try:
        ref = auth.classify(path)
    except UnclassifiedDocument as exc:
        return _envelope("authority", d, ok=False, path=path,
                         error=f"unclassified document: {exc}",
                         currency=cur.status_for(path, "", d, as_of=as_of)["status"],
                         date_layers=layers,
                         resolution="none — an unclassified document has no precedence")
    return _envelope("authority", d, path=path, tier=ref.tier, **{
        "class": ref.cls, "rank": ref.rank, "weight": ref.weight,
        "title": ref.title, "resolution": ref.resolution,
        "currency": cur.status_for(path, "", d, as_of=as_of)["status"],
        "date_layers": layers,
        "tiers_available": [{"tier": t.get("tier"), "name": t.get("name")}
                            for t in auth.tiers]})


def currency(path: str, text: str = "", domain: str | None = None,
             as_of: str | None = None) -> dict:
    """The currency verdict for one passage, plus the domain's date layers.

    It repeats the verdict under the cross-cutting keys (`currency` = the one-word
    status, `date_layers` = the three layers) as well as the detailed fields. D3
    caught the inconsistency: every OTHER tool returned `currency` + `date_layers`,
    so a harness had to know two shapes for the same two facts. A contract whose
    field names vary per tool is not a stable contract.
    """
    from mandos import currency as cur
    from mandos.playbook import current_domain
    d = domain or current_domain()
    st = cur.status_for(path, text, d, as_of=as_of)
    layers = cur.layers(d, as_of)
    return _envelope("currency", d, path=path, **st,
                     layers=layers, currency=st.get("status"),
                     date_layers=layers)


def lookup(question: str, k: int = 12, domain: str | None = None,
           as_of: str | None = None, reasoner: str | None = None) -> dict:
    return _memo("lookup", question, k, domain, as_of, reasoner)


def playbook(question: str, k: int = 12, domain: str | None = None,
             as_of: str | None = None, reasoner: str | None = None) -> dict:
    return _memo("playbook", question, k, domain, as_of, reasoner)


def _memo(tool: str, question: str, k: int, domain: str | None,
          as_of: str | None, reasoner: str | None = None) -> dict:
    from mandos.playbook import current_domain, run
    d = domain or current_domain()
    # reasoner=None keeps the model path (the pre-rescope behaviour) so an
    # existing harness call is unchanged; pass "none"/"human" for the
    # deterministic engine, "cloud" to bypass the local server.
    pb = run(question, mode=tool, k=k, as_of=as_of, reasoner=reasoner)
    doc = pb.as_dict()
    return _envelope(tool, d, **doc)


# ── the one entry point a harness needs ──────────────────────────────────
def call(tool: str, payload: dict | None = None, domain: str | None = None) -> dict:
    """Invoke a tool by name with a JSON payload. Never raises; never returns non-JSON."""
    payload = dict(payload or {})
    from mandos.paths import get as _pget
    d = domain or os.environ.get("MANDOS_DOMAIN") or _pget("domain") or "default"
    if tool not in CONTRACT:
        return _envelope(tool, d, ok=False,
                         error=f"unknown tool {tool!r}; known: {tool_names()}")
    spec = CONTRACT[tool]
    missing = [k for k in spec.get("required_in", []) if not payload.get(k)]
    if missing:
        return _envelope(tool, d, ok=False,
                         error=f"missing required argument(s): {missing}")
    fn = {"search": search, "authority": authority, "currency": currency,
          "lookup": lookup, "playbook": playbook}[tool]
    try:
        out = fn(**payload, domain=domain) if domain else fn(**payload)
    except TypeError as exc:            # unknown kwarg -> a contract error, not a crash
        return _envelope(tool, d, ok=False, error=f"bad arguments: {exc}")
    except Exception as exc:            # noqa: BLE001 — model down, missing index, ...
        return _err(tool, d, exc)
    try:
        json.dumps(out, default=str)
    except Exception as exc:            # noqa: BLE001
        return _envelope(tool, d, ok=False, error=f"response is not JSON-serializable: {exc}")
    return out


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if args[0] == "--list":
        for name, spec in CONTRACT.items():
            print(f"{name:<10} model={str(spec['model']):<5} in={spec['in']}")
            print(f"           out={spec['out']}")
        return 0
    tool = args[0]
    payload = {}
    if "--json" in args:
        i = args.index("--json")
        payload = json.loads(args[i + 1]) if i + 1 < len(args) else {}
    elif len(args) > 1:
        payload = {"question": args[1]}
    out = call(tool, payload)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
