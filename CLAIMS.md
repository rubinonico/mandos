# Claims

Every external claim about this project is on this page. If a claim is not
here, it is not a claim this project makes.

The rule that governs this page: **a claim is only allowed if a reader can
reproduce it from what ships in this repository.** Numbers measured on the
author's private corpus are excluded, because a reader cannot regenerate them
and a number nobody can check is decoration.

## Claims that hold, and how to check each one

| Claim | How you verify it |
|---|---|
| Runs with no network access | `install.py` and `mandos/ask.py` make no outbound calls. Grep for `urllib`, `requests`, `socket` outside the optional LLM path. |
| Runs with no model and no API key | `python -m mandos.ask "..."` works with no `MANDOS_LLM_URL` set. |
| Every result cites a file and a line span | Every passage dict carries `path`, `handle`, and a line range. `verify.py` asserts this on the shipped demo corpus. |
| Five pinned dependencies, no compiler | `requirements.txt` lists five `==` pins; none is a build-from-source package. |
| The graph and vector layers are optional | `pip install -r requirements.txt` does not install `kuzu`, `gliner`, `torch`, or `chromadb`. Retrieval works without them. |
| A fresh download is valid but empty | `setup_check.py domain_pack_template/template/` exits 0 and lists TODOs. |
| A malformed pack fails loudly | `setup_check.py` exits 1 on a missing key, a wrong type, or a regex that does not compile. |
| No absolute path is hardcoded | `mandos/paths.py` is the only resolver; its defaults are repo-relative. |

## What this project does NOT claim

- **No accuracy percentage.** Retrieval quality depends on your corpus and your
  question vocabulary. A hit-rate measured on someone else's documents tells you
  nothing about yours. The engine's own ranking behaviour is deterministic, so
  you can measure it yourself in an afternoon.
- **No speed number.** Latency depends on corpus size, disk, and the SQLite
  build. Quoting a millisecond figure from one machine would be a guess dressed
  as a specification.
- **No model quality claim.** There is no model in the default path.
- **No security review.** One author, no audit, no penetration test. The
  Apache 2.0 licence carries no warranty; you own the consequences of running it.
- **No compliance posture.** No retention policy, access log, audit trail, or
  business-associate agreement. If you index regulated data, that is your
  control to build, not this tool's.
- **No OCR.** A scanned PDF with no text layer indexes as an empty document.

## The honest limitation

Retrieval is lexical. When the corpus says "§ 63" and the question says
"standard deduction", BM25 cannot bridge the gap, and the result is an empty
list rather than a wrong answer. The fix is an explicit term list in the domain
pack's `labels.yaml` — not a larger model, and not a re-weighting of the score.

This is stated as a limitation rather than hidden because it is the single most
likely reason a new install appears not to work.

## Reproduction

```bash
python verify.py
```

`verify.py` re-checks every mechanical claim on this page and exits non-zero on
any drift. It is the only evidence in the project that a stranger can reproduce
in one command.
