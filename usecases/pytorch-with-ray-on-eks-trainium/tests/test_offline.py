"""Fast checks that need no cluster and no AWS account."""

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


def _run(script, *args):
    import os

    from comic.run import sh
    return sh([script, *args], quiet=True, env=dict(os.environ))


def test_manifests_match_crd_schemas():
    """Every panel YAML against its real schema (KubeRay v1.4.0, prometheus-operator); no cluster needed."""
    assert "FAIL" not in _run("tools/validate_manifests.py")


def test_10_llm_config_matches_rayservice():
    """Panel 10's LLMConfig and rayservice.yaml carry the same engine config (the engines need a Linux GPU)."""
    assert "rayservice.yaml deploys the same LLMConfig" in _run(
        "panels/10_engine_inside_the_replica/serve_llm_engine.py", "--engine", "vllm", "--check")
