"""Fast checks that need no cluster and no AWS account."""

import re

import pytest

from comic import story
from comic.tiny_decoder import TinyDecoder, batch, decode, encode


@pytest.mark.parametrize("n", range(1, 14))
def test_every_panel_has_its_image_and_facts_in_the_notebook(n):
    import json

    img = story.art(n)
    assert img.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", img
    nb = json.loads((img.parents[2] / "who-really-runs-your-training-job.ipynb").read_text())
    cell = next(c for c in nb["cells"] if "".join(c["source"]).startswith(f"---\n## {n} · "))
    text = "".join(cell["source"])
    assert f"(comic/art/{img.name})" in text and story.PANELS[n]["facts"] in text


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
