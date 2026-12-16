"""Fast checks that need no cluster and no AWS account."""

import json
import os
import re
from pathlib import Path

import pytest

from comic import story
from comic.tiny_decoder import TinyDecoder, batch, decode, encode


@pytest.mark.parametrize("n", range(1, 14))
def test_every_panel_has_its_image_and_facts_in_the_notebook(n):
    import json

    img = story.art(n)
    assert img.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", img
    root = img.parents[2]
    cells = [c for f in ("part-1-training.ipynb", "part-2-inference.ipynb")
             for c in json.loads((root / f).read_text())["cells"]]
    cell = next(c for c in cells if "".join(c["source"]).startswith(f"---\n## {n} · "))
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


def test_redaction_masks_identifying_values_and_resets_settings():
    """What git stores for a notebook (tools/redact_notebook.py, the clean filter). Fake values only."""
    from tools.redact_notebook import PUBLIC_ACCOUNTS, redact
    out = ("profile    : acme-admin -> arn:aws:sts::123456789012:assumed-role/AdminRole/jdoe@example.com\n"
           "https://0123456789ABCDEF0123456789ABCDEF.gr7.ap-southeast-4.eks.amazonaws.com i-0e6d55e1921527b70 "
           "AKIAIOSFODNN7EXAMPLE /Users/jdoe/x 763104351884.dkr.ecr aws sso login --profile acme-admin\n")
    nb = {"cells": [{"cell_type": "code", "source": 'PROFILE          = "acme-admin"\nCREATE_CLUSTER   = False\nTEARDOWN_AT_END  = True\n'
                     'ACCOUNT          = "123456789012"\nif x:\n    PROFILE = os.environ["AWS_PROFILE"]',
                     "outputs": [{"output_type": "stream", "name": "stdout", "text": out},
                                 {"output_type": "error", "ename": "E", "evalue": "account 123456789012",
                                  "traceback": ["File /Users/jdoe/y.py"]}]}]}
    c = redact(nb)["cells"][0]
    text = c["source"] + c["outputs"][0]["text"] + c["outputs"][1]["evalue"] + "".join(c["outputs"][1]["traceback"])
    for secret in ("123456789012", "acme-admin", "AdminRole", "jdoe", "0123456789ABCDEF", "i-0e6d55e1921527b70",
                   "AKIAIOSFODNN7EXAMPLE"):
        assert secret not in text, secret
    assert 'CREATE_CLUSTER   = True' in c["source"] and 'TEARDOWN_AT_END  = False' in c["source"] and '"111122223333"' in c["source"]
    assert '    PROFILE = os.environ["AWS_PROFILE"]' in c["source"]        # code is left alone
    assert "763104351884" in text and "763104351884" in PUBLIC_ACCOUNTS     # the public Neuron DLC registry stays


def test_generated_notebooks_pass_through_redaction_unchanged():
    """The builders' cells must be redaction-stable, or every commit would differ from the builder."""
    from tools.redact_notebook import redact_text, safe_settings
    root = story.ART.parents[1]
    for f in ("part-1-training.ipynb", "part-2-inference.ipynb", "part-3-neuron-explorer.ipynb"):
        for c in json.loads((root / f).read_text())["cells"]:
            src = safe_settings("".join(c["source"]))
            assert redact_text(src) == src, (f, src[:120])


def test_notebooks_in_git_are_redacted():
    """What's actually stored in git (the index) has nothing left to redact: catches a clone without the filter."""
    import subprocess
    from tools.redact_notebook import dumps, redact
    root = story.ART.parents[1]
    ls = subprocess.run(["git", "ls-files", "--", "*.ipynb"], cwd=root, capture_output=True, text=True)
    if ls.returncode:
        pytest.skip("not a git checkout")
    for f in ls.stdout.split():
        blob = subprocess.run(["git", "show", f":./{f}"], cwd=root, capture_output=True, text=True).stdout
        if not blob:
            continue
        nb = json.loads(blob)
        assert dumps(redact(json.loads(blob))) == dumps(nb), (
            f"{f} is stored unredacted: run tools/setup_git_redaction.sh, then git add it again")


def test_fixed_length_generation_samples_the_same_tokens():
    """Panel 9 on Trainium pads every step to one shape (one Neuron graph); the causal mask keeps the answer the same."""
    import torch
    from comic.tiny_decoder import TinyDecoder, encode
    torch.manual_seed(0)
    m = TinyDecoder()
    prompt = encode("Q: How do I reset my password? A:")
    torch.manual_seed(1); plain = m.generate(prompt, max_new_tokens=12)
    torch.manual_seed(1); padded = m.generate(prompt, max_new_tokens=12, fixed_len=True)
    assert plain == padded


def test_serve_panel_reserves_one_neuroncore_per_replica():
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "panels/09_ray_serve_takes_it_live/serve_chat.py").read_text()
    assert '"neuron": {"num_cpus": 1, "resources": {"neuron_cores": 1}}' in src
    assert src.index("pin_replica_core(cores)") < src.index("max_new_tokens=1, device=self.device")   # before warm-up
    nd = (Path(__file__).resolve().parent.parent / "comic/neuron_device.py").read_text()
    assert nd.index('os.environ["NEURON_RT_VISIBLE_CORES"]') < nd.index("import torch_neuronx")
    assert "set_fastpath_enabled(False)" in nd        # Neuron's fast-path MHA rejects our causal mask tensor


def test_serve_deployment_pickles_when_run_as_a_script(tmp_path):
    """`ray job submit -- python serve_chat.py` runs it as __main__, so Serve pickles the class by value. A
    `torch.backends.*` reference in it failed on the cluster: cannot pickle 'GenericModule' object."""
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    code = ("import os, runpy, sys; os.environ['MODEL_URI'] = '/nonexistent'; sys.path.insert(0, sys.argv[1]); "
            "ns = runpy.run_path(os.path.join(sys.argv[1], 'panels/09_ray_serve_takes_it_live/serve_chat.py'), "
            "run_name='serve_chat_by_value'); from ray import cloudpickle; "
            "cloudpickle.dumps(ns['SupportAssistant'].func_or_class); print('pickles OK')")
    out = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "HOME": str(tmp_path), "RAY_USAGE_STATS_ENABLED": "0"})
    assert "pickles OK" in out.stdout, (out.stdout + out.stderr)[-2000:]


def test_generation_is_the_same_with_the_mha_fast_path_off():
    import torch
    from comic.tiny_decoder import TinyDecoder, encode
    torch.manual_seed(0)
    m, prompt = TinyDecoder(), encode("Q: Where is my invoice? A:")
    torch.manual_seed(1); fast = m.generate(prompt, max_new_tokens=8, fixed_len=True)
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.manual_seed(1); slow = m.generate(prompt, max_new_tokens=8, fixed_len=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    assert fast == slow


def test_account_id_check_flags_your_account_anywhere_and_any_id_in_notebooks():
    from tools.check_no_account_ids import problems
    mine, pre = {"123456789012"}, "usecases/x/"
    assert problems("usecases/x/README.md", "ok\nacct 123456789012\n", mine, pre) == ["usecases/x/README.md:2: your AWS account id"]
    assert problems("other/notes.md", "123456789012", mine, pre)                      # anywhere in the repo
    assert problems("usecases/x/part-1.ipynb", '"arn:aws:iam::444455556666:role/x"', mine, pre)   # unfiltered notebook
    assert not problems("usecases/x/part-1.ipynb", "111122223333 763104351884.dkr.ecr", mine, pre)  # what the filter keeps
    assert not problems("usecases/x/tests/t.py", "444455556666", mine, pre)          # other files: only your own ids
    assert "123456789012" not in "".join(problems("a.md", "123456789012", mine, pre))  # never prints the value


def test_redaction_rewrites_paths_into_the_use_case():
    """Absolute paths name the folders the repo sits in (the monorepo's name included): published as ~/<use case>."""
    from tools.redact_notebook import redact_text
    for raw in ("/Users/jdoe/workspace/some-monorepo/usecases/pytorch-with-ray-on-eks-trainium/.state/aws/kubeconfig",
                "/home/u/pytorch-with-ray-on-eks-trainium/.state/aws/kubeconfig",
                "/Users/<you>/w/x/pytorch-with-ray-on-eks-trainium/.state/aws/kubeconfig"):
        assert redact_text(f"kubeconfig : {raw} (x)") == \
            "kubeconfig : ~/pytorch-with-ray-on-eks-trainium/.state/aws/kubeconfig (x)", raw
    assert redact_text("File /Users/jdoe/y.py") == "File /Users/<you>/y.py"          # other paths: just the user
