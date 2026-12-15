"""Notebook helpers: show an excerpt of a real file in this repo (not a copy that can drift).

    from comic import style
    style.code("panels/07_ray_steps_in/ray_train_fsdp.py", start=r"^def train_loop", lines=40)

The panels themselves are images (``comic/art/``), shown by the notebook's Markdown cells.
"""

from __future__ import annotations

from typing import Optional

_LANG = {".py": "python", ".sh": "bash", ".yaml": "yaml", ".yml": "yaml"}


def code_md(path: str, start: Optional[str] = None, lines: int = 30, note: str = "") -> str:
    """Markdown for an excerpt of a real file in this use case (not a copy that can drift).

    ``start`` is a regex: the excerpt begins at the first line matching it.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / path).read_text().splitlines()
    i = 0
    if start:
        rx = re.compile(start)
        i = next((n for n, line in enumerate(text) if rx.search(line)), 0)
    chunk = text[i:i + lines]
    while chunk and not chunk[-1].strip():
        chunk.pop()
    lang = _LANG.get(Path(path).suffix, "")
    head = f"**`{path}`** · lines {i + 1}–{i + len(chunk)}" + (f" — {note}" if note else "")
    return head + f"\n```{lang}\n" + "\n".join(chunk) + "\n```"


def code(path: str, start: Optional[str] = None, lines: int = 30, note: str = "") -> None:
    """Show an excerpt of a panel's script in the notebook."""
    from IPython.display import Markdown, display
    display(Markdown(code_md(path, start, lines, note)))
