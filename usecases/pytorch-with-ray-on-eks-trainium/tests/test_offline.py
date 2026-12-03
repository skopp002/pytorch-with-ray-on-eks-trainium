"""Fast checks that need no running stack."""

import re

import pytest

from comic import story, style
from comic.tiny_decoder import TinyDecoder, batch, decode, encode


@pytest.mark.parametrize("n", range(1, 14))
def test_every_comic_panel_renders(n):
    p = story.PANELS[n]
    html = style.panel_html(n, p["title"], p["subtitle"], narrator=p["narrator"], bubbles=p["bubbles"],
                            diagram=p.get("diagram", ""), facts=p["facts"], badge=p.get("badge"))
    assert f"{n} · " in html and "THE FACTS" in html
    assert html.count("flex:1;height:4px") == 13          # the 13-segment progress bar


def test_tiny_decoder_trains_a_step():
    import torch
    model = TinyDecoder()
    ids = batch()
    loss = model(ids, labels=ids)
    loss.backward()
    assert torch.isfinite(loss) and decode(encode("reset")) == "reset"


def test_code_excerpts_point_at_real_lines():
    """Every style.code() anchor in the notebook builder must still match its script."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    src = (root / "tools" / "build_notebook.py").read_text()
    calls = re.findall(r'style\.code\("([^"]+)"(?:, start=r"([^"]+)")?', src)
    assert calls
    for path, start in calls:
        text = (root / path).read_text()
        if start:
            assert any(re.search(start, l) for l in text.splitlines()), f"{path}: no line matches {start!r}"


def test_notebook_is_in_sync_with_builder():
    """The committed notebook's cell sources must equal what tools/build_notebook.py generates."""
    import importlib.util
    from pathlib import Path

    import nbformat
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("build_notebook", root / "tools" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    want = [c.source for c in mod.build().cells]
    have = [c.source for c in nbformat.read(root / "emulator-who-really-runs-your-training-job.ipynb", 4).cells]
    assert have == want, "notebook is stale: run python tools/build_notebook.py --execute"
