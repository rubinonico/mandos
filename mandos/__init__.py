"""Mandos — a private, offline citation engine.

Core (domain-agnostic) retrieval + graph layer, plus per-domain adapters.

Point it at a folder, ask a question, get the exact passage with the file and
page it came from. Nothing leaves the machine: no model, no network, no key.

Graph pipeline code in mandos.graph builds and queries the Kuzu embedded graph;
it is optional and not required by the retrieval path.
"""

__version__ = "0.1.0"