"""Graph pipeline — extraction, validation, and query of entity-relation graphs.

This package is under active development.  Production code lives here;
the prototype reference implementation is in mandos.prototype.

Modules:
    graph_context.py  — consumer: given a question, return BM25 hits + 1-hop graph
    build_graph.py    — verify, de-hallucinate, and merge swarm-extracted triples
    refresh_graph.py  — keep the graph current; scan for new/changed sources
    kuzu_load.py      — load verified triples into a Kuzu embedded database
"""