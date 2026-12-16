"""The Neuron Explorer supplement, checked without an AWS account: capture code (CPU path), pods, notebook."""

import ast
import importlib.util
import json
import re
import subprocess
import sys

import nbformat
import torch

from comic import aws, explorer, neuron_profile
from conftest import ROOT


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cpu_capture_writes_a_trace_and_knows_what_trainium_would_need(tmp_path):
    from comic.tiny_decoder import TinyDecoder, batch
    model = TinyDecoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step():
        ids = batch()
        model(ids, labels=ids).backward()
        opt.step()
        opt.zero_grad()

    counts = neuron_profile.profile_steps(step, 2, str(tmp_path / "rank0"), neuron=False)
    assert counts["trace.json"] == 1 and neuron_profile.complete(counts, neuron=False)
    assert not neuron_profile.complete(counts, neuron=True)          # no NTFF/NEFF/ntrace.pb on CPU
    trace = json.loads((tmp_path / "rank0" / "trace.json").read_text())
    names = {e.get("name") for e in trace["traceEvents"]}
    assert {"profiled_steps", "step_0", "step_1"} <= names


def test_panel_12_profiles_rank_0_and_still_proves_its_point(tmp_path):
    """The real script, CPU/gloo stand-in: warm-up, profiled steps, SUCCESS only with a complete capture."""
    out = subprocess.run([sys.executable, str(ROOT / "panels/12_the_muscle_underneath/ray_on_trainium.py"),
                          "--num-workers", "2", "--cores-per-worker", "0", "--steps", "1",
                          "--storage-path", str(tmp_path / "results"),
                          "--profile-dir", str(tmp_path / "prof"), "--profile-steps", "1"],
                         capture_output=True, text=True, timeout=300,
                         env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "RAY_DEDUP_LOGS": "0",
                              "HOME": str(tmp_path), "RAY_USAGE_STATS_ENABLED": "0"})
    log = out.stdout + out.stderr
    assert out.returncode == 0 and "SUCCESS" in log, log[-3000:]
    captures = {l.strip() for l in log.splitlines() if "[profile] pod=" in l}   # Ray may echo a worker line twice
    assert len(captures) == 1 and "/rank0 " in captures.pop() and "complete=True" in log   # rank 0 only
    assert (tmp_path / "prof" / "rank0" / "trace.json").exists()
    # ...and the trained model, in the format panel 9 serves (state.pt with "model" and "step")
    import torch
    from comic.tiny_decoder import TinyDecoder
    ckpts = list((tmp_path / "results").rglob("checkpoint_*/state.pt"))
    assert len(ckpts) == 1 and (ckpts[0].parent / "profile.json").exists(), ckpts
    TinyDecoder().load_state_dict(torch.load(ckpts[0], weights_only=False)["model"])


def test_viewer_runs_on_the_system_node_without_a_neuron_device():
    pod = explorer.viewer_pod()
    spec, c = pod["spec"], pod["spec"]["containers"][0]
    assert spec["nodeSelector"] == {"role": "system"} and c["image"] == aws.TRN_IMAGE
    assert not any("neuron" in k for k in c["resources"]["requests"])
    assert {p["containerPort"] for p in c["ports"]} == {3001, 3002}
    assert "exec" in c["readinessProbe"]                       # the server listens on localhost only
    assert f"--data-path {explorer.DATA}" in c["args"][0]


def test_vllm_pod_takes_the_whole_trainium_node_and_mounts_the_profiler(pre):
    s, p = pre()
    pod = explorer.vllm_pod(s, p, "example.invalid/vllm-neuron:test")
    c = pod["spec"]["containers"][0]
    devices, cores = aws.neuron_layout(p["info"][s.groups["trn"][0]])
    assert pod["spec"]["nodeSelector"] == {"role": "trn-worker"}
    assert c["resources"]["requests"]["aws.amazon.com/neuron"] == str(devices)
    args = c["command"]
    prof = json.loads(args[args.index("--profiler-config") + 1])
    assert prof["profiler"] == "cuda" and prof["max_iterations"] >= 2      # < 2: empty collectives table
    extra = json.loads(args[args.index("--additional-config") + 1])
    assert extra["neuron_profiler"]["output_dir"].startswith(explorer.PROFILES)
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["NEURON_SKIP_EFA_AFFINITY"] == "1"        # no EFA in the pod: vLLM-Neuron's affinity step fails without it
    assert "vpc.amazonaws.com/efa" not in c["resources"]["requests"]
    try:
        explorer.vllm_pod(s, p, "x", tp=cores + 1)
        raise AssertionError("tp > cores should be refused")
    except ValueError:
        pass


def test_part_b_serves_panel_10s_model_and_prompt():
    p10 = _load("panels/10_engine_inside_the_replica/serve_llm_engine.py", "p10")
    assert (explorer.MODEL, explorer.MODEL_ID, explorer.SYSTEM_PROMPT) == (p10.MODEL_SOURCE, p10.MODEL_ID,
                                                                         p10.SYSTEM_PROMPT)


def test_explorer_notebook_in_sync_safe_and_creates_nothing():
    mod = _load("tools/build_explorer_notebook.py", "ben")
    from tools.redact_notebook import safe_settings
    want = [c.source for c in mod.build().cells]
    have = [safe_settings(c.source) for c in nbformat.read(ROOT / "part-3-neuron-explorer.ipynb", 4).cells]
    assert have == want, "stale: run python tools/build_explorer_notebook.py"
    src = "\n".join(want)
    # training and inference both captured by default; the vLLM-Neuron image matches the training image's Neuron SDK
    assert 'RUN_TRAINING_PROFILE  = True' in src and 'RUN_INFERENCE_PROFILE = True' in src
    image = re.search(r'VLLM_IMAGE += "([^"]+)"', src).group(1)
    assert image.startswith("public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:")
    sdk = lambda tag: re.search(r"-(sdk[\d.]+)-", tag).group(1)
    assert sdk(image) == sdk(aws.TRN_IMAGE), (image, aws.TRN_IMAGE)
    assert 'TEARDOWN_AT_END       = False' in src                     # the cluster stays up unless you ask
    for forbidden in ("create_cluster(", "aws.stop_port_forwards("):
        assert forbidden not in src, forbidden
    teardown = next(c for c in want if "aws.teardown(S, delete_bucket" in c)   # the last part may end the series...
    assert teardown.startswith("if TEARDOWN_AT_END:")                 # ...but only when asked
    missing = []
    for cell in mod.build().cells:
        if cell.cell_type != "code":
            continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sh" \
                    and not any(k.arg == "env" for k in node.keywords):
                missing.append(ast.get_source_segment(cell.source, node)[:100])
    assert not missing, missing


def test_clean_up_keeps_the_viewer_by_default(monkeypatch):
    """TEARDOWN_EXPLORER = False (default): Clean up removes only vLLM (it holds the Neuron devices) and its port-forward."""
    calls, killed = [], []
    monkeypatch.setattr(explorer, "_kubectl", lambda s, *a, **kw: calls.append(a) or "")
    monkeypatch.setattr(explorer, "scale_trn_workers", lambda s, n: calls.append(("scale", n)))
    monkeypatch.setattr(explorer.os, "killpg", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(explorer, "_MINE", {"viewer": [101], "vllm": [202]})
    s = aws.Settings(profile="p")
    explorer.cleanup(s, 1)
    deleted = next(a for a in calls if a[:2] == ("delete", "pod"))
    assert explorer.VLLM in deleted and explorer.VIEWER not in deleted and ("scale", 1) in calls
    assert killed == [202] and explorer._MINE == {"viewer": [101]}
    explorer.cleanup(s, 1, teardown_viewer=True)
    assert explorer.VIEWER in [a for a in calls if a[:2] == ("delete", "pod")][-1] and killed == [202, 101]


def test_restore_viewer_reloads_the_laptop_copies(monkeypatch, tmp_path):
    """A deleted viewer comes back with every capture kept in .state/aws/profiles/, without re-profiling."""
    monkeypatch.setattr(aws, "STATE", tmp_path)
    for name in ("train", "vllm-decode"):
        (tmp_path / "profiles" / name).mkdir(parents=True)
        (tmp_path / "profiles" / name / "trace.json").write_text("{}")
    (tmp_path / "profiles" / "empty").mkdir()
    done = []
    monkeypatch.setattr(explorer, "viewer_up", lambda s: done.append("up"))
    monkeypatch.setattr(explorer, "upload_profile", lambda s, local, name: done.append(("upload", name)))
    monkeypatch.setattr(explorer, "ingest", lambda s, name: done.append(("ingest", name)))
    monkeypatch.setattr(explorer, "port_forward_viewer", lambda s: done.append("forward"))
    assert explorer.restore_viewer(aws.Settings(profile="p")) == ["train", "vllm-decode"]
    assert done == ["up", ("upload", "train"), ("ingest", "train"), ("upload", "vllm-decode"),
                    ("ingest", "vllm-decode"), "forward"]


def test_vllm_up_replaces_an_earlier_pod(monkeypatch):
    """A failed vllm-neuron pod stays in Error; applying over it changes nothing (or fails: pod specs are immutable)."""
    calls = []
    monkeypatch.setattr(explorer, "_kubectl", lambda s, *a, **kw: calls.append(a) or "condition met")
    monkeypatch.setattr(explorer, "_apply", lambda s, doc: calls.append(("apply",)))
    explorer.vllm_up(aws.Settings(profile="p"), {})
    assert calls[0] == ("delete", "pod", explorer.VLLM, "--ignore-not-found", "--wait=true") and calls[1] == ("apply",)
