"""Citation grammar — makes an invented citation structurally impossible.

WHY THIS EXISTS
---------------
`answer.py` already CHECKS citations after generation: a marker outside [1..n] is reported as
invented and the answer is not treated as grounded. Checking is necessary and not sufficient —
the model can still emit [9] with five passages, and a caller reading only `answer` sees a
fabricated reference. Measured 2026-10-28 on a local 1.7B: free-form compliance with a
JSON/format instruction was 13%, forced by a grammar it was 57%. The same lever applies here.

WHAT THE GRAMMAR ALLOWS (TWO STAGES)
------------------------------------
The first version put the refusal string in the same grammar as the answer. MEASURED: the
model then refused 8/8 holdout questions that free form had answered 2/8 — refusing costs one
token, "every sentence carries an existing marker" does not. So the decision is separated:

  stage 1  decide : grammar allows exactly ANSWER or REFUSE. One token of judgment.
  stage 2  answer : grammar allows cited sentences ONLY, no refusal alternative, so the model
                    cannot escape into one; having already decided it can answer, it has to
                    produce the sentences.

Nothing illegal can be generated, so a citation that does not exist cannot be produced.

LIMITS, STATED
  * Grammar constrains FORM, not truth: [2] can still be the wrong passage. That is what the
    existing post-hoc check and the mechanical anchor verification are for.
  * llama.cpp only. A hosted API rejects the `grammar` field, so callers must fall back to
    free-form there and keep the check.
"""
from __future__ import annotations

DECIDE_GRAMMAR = 'root ::= "ANSWER" | "REFUSE"\n'


def grammar(n: int, allow_refusal: bool = False) -> str:
    """GBNF for an answer whose every sentence cites a passage that exists."""
    if n < 1:
        raise ValueError("grammar() needs at least one passage")
    idx = " | ".join(f'"{i}"' for i in range(1, n + 1))
    body = (
        f'sentence ::= piece+ cite+\n'
        f'cite ::= " [" idx "]"\n'
        f'piece ::= [^\\[]+\n'
        f'idx ::= {idx}\n'
    )
    if allow_refusal:
        from mandos.answer import REFUSAL
        return f'root ::= refusal | sentence+\nrefusal ::= "{REFUSAL}" [^\\n]*\n' + body
    return 'root ::= sentence+\n' + body
