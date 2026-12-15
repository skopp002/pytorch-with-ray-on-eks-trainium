"""Keep a notebook's outputs across rebuilds: the builders regenerate the cells, this puts the outputs back.

A code cell keeps its outputs when its source is unchanged. Settings cells match after their values are reset to the
defaults (tools/redact_notebook.py), so a run with your own PROFILE keeps its Settings output. A cell whose
code changed loses its output: that output came from different code.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from tools.redact_notebook import safe_settings


def _key(src: str) -> str:
    return safe_settings(src).strip()


def carry_outputs(nb: nbf.NotebookNode, *sources: Path) -> int:
    """Copy outputs (and execution counts) into ``nb`` from the first of ``sources`` that has them. Returns how many."""
    old = {}
    for path in sources:
        if not path or not Path(path).exists():
            continue
        for c in nbf.read(path, 4).cells:
            if c.cell_type == "code" and c.get("outputs"):
                old.setdefault(_key(c.source), c)
    n = 0
    for c in nb.cells:
        if c.cell_type == "code" and (prev := old.get(_key(c.source))):
            c.outputs, c.execution_count = prev.outputs, prev.execution_count
            n += 1
    return n
