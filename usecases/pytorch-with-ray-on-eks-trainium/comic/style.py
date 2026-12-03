"""Comic-strip panels for the notebook, in the style of Ray-EKS-Sagemaker-Comic.pdf.

Every panel has the same anatomy as the comic: a navy title bar with the
panel number and a subtitle, a 13-step progress bar, a narrator caption, speech
bubbles tagged with the speaking layer, an optional diagram, and the cream
THE FACTS band at the bottom.

    from comic.style import panel, boxes
    panel(7, "Ray Steps In", "Running the training job",
          narrator="Enter the layer whose entire job is ...",
          bubbles=[("PyTorch", "A node died. Everything hung. Again."), ("Ray", "Breathe. ...")],
          diagram=boxes("Ray cluster (on the k8s pods)", ["Ray HEAD|GCS :6379", "worker 0|1 GPU"], "Ray"),
          facts="Ray Train's TorchTrainer launches one worker per GPU ...")
"""

from __future__ import annotations

import html
from typing import Iterable, Optional, Sequence, Tuple

TOTAL_PANELS = 13
NAVY, GOLD, CREAM, INK = "#1d2333", "#f5c542", "#fbf8ee", "#1d2333"

# speaker -> (tag colour, bubble tint). Tags read like the comic's name badges.
SPEAKERS = {
    "DevOps": ("#7a4a1d", "#fff"), "ML Engineer": ("#3f7a5e", "#fffbe8"),
    "Kubernetes": ("#326ce5", "#eef3ff"), "PyTorch": ("#c0392b", "#fff1ec"),
    "Ray": ("#0e7c8c", "#e9f8fb"), "Ray Serve": ("#0e7c8c", "#e9f8fb"),
    "GPU": ("#4c8a1d", "#f1f8ea"), "Trainium": ("#0f7e88", "#e6f6f7"),
    "vLLM": ("#b2361f", "#fff1ec"), "SGLang": ("#b2361f", "#fff1ec"),
    "HyperPod": ("#3b5bdb", "#eef2ff"), "Laptop": ("#555", "#f4f4f4"),
}
# diagram theme -> (border, fill)
THEMES = {"Kubernetes": ("#3d6fd8", "#e8efff"), "Ray": ("#18a2b8", "#e4f7fa"),
          "PyTorch": ("#e0533d", "#fff0eb"), "AWS": ("#6b5bd2", "#f1efff"),
          "GPU": ("#5c9e2e", "#eef8e6"), "Trainium": ("#18a2b8", "#e4f7fa"),
          "Laptop": ("#777", "#f6f6f6")}


def _e(s: str) -> str:
    return html.escape(s).replace("\n", "<br>")


def _progress(n: int) -> str:
    segs = []
    for i in range(1, TOTAL_PANELS + 1):
        c = GOLD if i == n else ("#8a7a3e" if i < n else "#3a4257")
        segs.append(f'<span style="flex:1;height:4px;border-radius:2px;background:{c}"></span>')
    return f'<div style="display:flex;gap:4px;margin-top:8px">{"".join(segs)}</div>'


def bubble(speaker: str, text: str) -> str:
    tag, tint = SPEAKERS.get(speaker, ("#444", "#fff"))
    return (f'<div style="position:relative;margin:14px 0 6px 0;padding:12px 14px 10px 14px;'
            f'background:{tint};border:2px solid {INK};border-radius:12px;'
            f'box-shadow:2px 2px 0 rgba(0,0,0,.15);font-size:14px;line-height:1.45;color:{INK}">'
            f'<span style="position:absolute;top:-11px;left:12px;background:{tag};color:#fff;'
            f'font-size:11px;font-weight:700;padding:2px 8px;border-radius:9px">{_e(speaker)}</span>'
            f'{_e(text)}</div>')


def boxes(title: str, items: Sequence[str], theme: str = "Ray", note: str = "") -> str:
    """A labelled group of boxes, e.g. the comic's 'Ray cluster (on the k8s pods)'.

    Each item is ``"Label|small caption"``; prefix a label with ``x `` to strike it
    out (a dead worker).
    """
    border, fill = THEMES.get(theme, THEMES["Laptop"])
    cells = []
    for it in items:
        label, _, cap = it.partition("|")
        dead = label.startswith("x ")
        label = label[2:] if dead else label
        style = ("background:#fde8e4;border-color:#e06b5a;text-decoration:line-through;opacity:.8"
                 if dead else "background:#fff")
        cells.append(f'<div style="flex:1;min-width:92px;border:2px solid {border};border-radius:8px;'
                     f'padding:8px 6px;text-align:center;{style}">'
                     f'<div style="font-weight:700;font-size:13px">{_e(label)}</div>'
                     f'<div style="font-size:11px;color:#555">{_e(cap)}</div></div>')
    return (f'<div style="border:2px solid {border};background:{fill};border-radius:10px;'
            f'padding:8px 10px 10px;margin:12px 0">'
            f'<div style="display:flex;justify-content:space-between;font-weight:700;font-size:13px;'
            f'color:{INK};margin-bottom:6px"><span>{_e(title)}</span>'
            f'<span style="font-weight:400;font-size:11px;color:#555">{_e(note)}</span></div>'
            f'<div style="display:flex;gap:8px;flex-wrap:wrap">{"".join(cells)}</div></div>')


def panel_html(n: int, title: str, subtitle: str, *, narrator: str,
               bubbles: Iterable[Tuple[str, str]] = (), diagram: str = "",
               facts: str = "", badge: Optional[str] = None) -> str:
    head = (f'<div style="background:{NAVY};color:#fff;padding:14px 18px 10px;border-radius:14px 14px 0 0">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline">'
            f'<span style="font-size:24px;font-weight:800;color:{GOLD}">{n} · {_e(title)}</span>'
            f'<span style="font-size:13px;color:#d7dbe6">{_e(subtitle)}</span></div>{_progress(n)}</div>')
    narr = (f'<div style="display:inline-block;background:{NAVY};color:{GOLD};font-style:italic;'
            f'font-size:13px;padding:6px 12px;border-radius:6px;margin-bottom:4px">{_e(narrator)}</div>')
    badge_html = (f'<div style="text-align:right"><span style="display:inline-block;background:{GOLD};'
                  f'border:2px solid {INK};border-radius:14px;padding:3px 12px;font-weight:700;'
                  f'font-size:12px">{_e(badge)}</span></div>') if badge else ""
    facts_html = (f'<div style="display:flex;margin-top:14px;background:#fffdf3;border:1px solid #e4d9a8;'
                  f'border-left:6px solid #a18a3c;border-radius:6px">'
                  f'<div style="writing-mode:vertical-rl;transform:rotate(180deg);font-size:10px;'
                  f'letter-spacing:2px;font-weight:700;color:#8b7531;padding:8px 4px">THE FACTS</div>'
                  f'<div style="padding:10px 14px;font-size:13px;line-height:1.5;color:#333">{_e(facts)}</div>'
                  f'</div>') if facts else ""
    body = "".join(bubble(s, t) for s, t in bubbles)
    return (f'<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;'
            f'border:3px solid {NAVY};border-radius:16px;max-width:920px;margin:8px 0;'
            f'background:{CREAM};box-shadow:0 2px 6px rgba(0,0,0,.12)">{head}'
            f'<div style="padding:12px 18px 16px">{narr}{body}{diagram}{badge_html}{facts_html}</div></div>')


def panel(*args, **kwargs):
    """Render a panel in Jupyter (falls back to returning the HTML string)."""
    s = panel_html(*args, **kwargs)
    try:
        from IPython.display import HTML, display
        display(HTML(s))
    except ImportError:
        return s


def cover(title: str, blurb: str) -> None:
    s = (f'<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;background:{NAVY};'
         f'color:#fff;border-radius:16px;padding:26px 28px;max-width:920px">'
         f'<div style="font-size:30px;font-weight:800;color:{GOLD}">{_e(title)}</div>'
         f'<div style="margin-top:10px;font-size:15px;line-height:1.55;color:#e6e9f2">{_e(blurb)}</div>'
         f'{_progress(0)}</div>')
    from IPython.display import HTML, display
    display(HTML(s))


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
