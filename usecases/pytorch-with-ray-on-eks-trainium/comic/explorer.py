"""Neuron Explorer on the series' EKS cluster: used by part-3-neuron-explorer.ipynb. BILLABLE (the cluster is).

The cluster is the one Part 1 or Part 2 created; nothing here creates AWS resources.

    viewer_up(s)                                  # Pod `neuron-explorer` on the system node: `neuron-explorer view`
    port_forward_viewer(s)                        # 127.0.0.1:3001 (UI) + 3002 (API): BOTH, or the UI shows no data
    copy_profile(s, pod, "ray-worker", src, "train")   # worker pod -> laptop (.state) -> viewer pod
    ingest(s, "train"); summary(s, "train")       # into the viewer's data path; MFU/HFU, HBM/DMA utilization

Why a pod and kubectl port-forward: `neuron-explorer view` listens on localhost only (Neuron Explorer docs, Get
Started), and kubectl port-forward connects to the pod's own localhost, so it plays the role of the docs' SSH tunnel.

Part B (inference) serves panel 10's model with vLLM-Neuron in a Pod on the Trainium node and captures prefill and
decode through vLLM's /start_profile and /stop_profile (the neuron-framework-profiling-vllm-neuron skill's method 1).
The Trainium RayCluster's workers hold every Neuron device, so they are scaled to 0 first and restored after.
Not run on hardware yet. VLLM_IMAGE in the notebook defaults to AWS's vLLM-Neuron DLC for the cluster's Neuron SDK.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from . import aws

VIEWER = "neuron-explorer"
VLLM = "vllm-neuron"
PROFILES = "/profiles"           # in the viewer pod: one folder per capture, named like the display name
DATA = "/data"                   # the viewer's --data-path (processed profiles)
# Panel 10's defaults (serve_llm_engine.py): the same model, name and shared system prompt.
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_ID = "support-assistant"
SYSTEM_PROMPT = "You are the support assistant for Example Corp. Answer in one sentence."
LABELS = {"project": "who-really-runs-your-training-job", "part": "neuron-explorer"}

_PATH = "export PATH=/opt/aws/neuron/bin:$PATH"      # aws-neuronx-tools' bin dir, in case the image's PATH lacks it
VIEWER_START = f"""{_PATH}
if ! command -v neuron-explorer >/dev/null; then
  echo "neuron-explorer is not in this image: it comes with aws-neuronx-tools (Neuron SDK >= 2.27)" >&2; exit 3
fi
neuron-explorer --version
mkdir -p {PROFILES} {DATA}
exec neuron-explorer view --data-path {DATA}"""


def _kubectl(s: aws.Settings, *args: str, check: bool = True, quiet: bool = True, input: str | None = None) -> str:
    return aws.run(s, ["kubectl", *args], check=check, quiet=quiet, input=input)


def _apply(s: aws.Settings, doc: dict) -> None:
    _kubectl(s, "apply", "-f", "-", input=json.dumps(doc), quiet=False)


_MINE: dict[str, list[int]] = {}   # "viewer"/"vllm" -> port-forwards this module started (Part 1's and 2's stay up)


def _remember(p: subprocess.Popen, kind: str) -> None:
    """Track it here, and in aws's list too so Tear down stops it as well."""
    _MINE.setdefault(kind, []).append(p.pid)
    pids = json.loads(aws._PF.read_text()) if aws._PF.exists() else []
    aws._PF.write_text(json.dumps(pids + [p.pid]))


def stop_port_forwards(kinds: tuple[str, ...] = ("viewer", "vllm")) -> None:
    for kind in kinds:
        for pid in _MINE.pop(kind, []):
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass


# --------------------------------------------------------------------------- the viewer
def viewer_pod() -> dict:
    """`neuron-explorer view` in the Neuron image (it ships aws-neuronx-tools), on the system node: no Neuron
    device needed to process and serve profiles, and the Trainium node's CPUs belong to the Ray workers."""
    listening = ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/3001 && exec 4<>/dev/tcp/127.0.0.1/3002"]
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": VIEWER, "labels": {**LABELS, "app": VIEWER}},
        "spec": {
            "nodeSelector": {"role": "system"},
            "restartPolicy": "Always",
            "containers": [{
                "name": "explorer", "image": aws.TRN_IMAGE,
                "command": ["/bin/bash", "-lc", "--"], "args": [VIEWER_START],
                "ports": [{"containerPort": 3001, "name": "ui"}, {"containerPort": 3002, "name": "api"}],
                # localhost-only server: probe from inside the pod, not with tcpSocket on the pod IP
                "readinessProbe": {"exec": {"command": listening}, "periodSeconds": 5, "failureThreshold": 60},
                "resources": {"requests": {"cpu": "1", "memory": "4Gi"}, "limits": {"cpu": "3", "memory": "12Gi"}},
                "volumeMounts": [{"name": "profiles", "mountPath": PROFILES}, {"name": "data", "mountPath": DATA}]}],
            "volumes": [{"name": "profiles", "emptyDir": {}}, {"name": "data", "emptyDir": {}}]}}


def viewer_up(s: aws.Settings, timeout_s: int = 600) -> None:
    _apply(s, viewer_pod())
    out = _kubectl(s, "wait", "--for=condition=Ready", f"pod/{VIEWER}", f"--timeout={timeout_s}s", check=False)
    if "condition met" not in out:
        print(_kubectl(s, "logs", VIEWER, "--tail=40", check=False))
        raise RuntimeError(f"pod/{VIEWER} not Ready after {timeout_s}s: see its log above "
                           f"(kubectl describe pod {VIEWER} for scheduling or image problems)")
    print(_kubectl(s, "exec", VIEWER, "--", "bash", "-lc", f"{_PATH}; neuron-explorer --version").strip())


def port_forward_viewer(s: aws.Settings, ui: int = 3001, api: int = 3002) -> None:
    """Both ports. The UI calls the API at localhost:3002 from your browser, so keep the same numbers."""
    p = subprocess.Popen(["kubectl", "port-forward", f"pod/{VIEWER}", f"{ui}:3001", f"{api}:3002"], env=aws.env(s),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    _remember(p, "viewer")
    for _ in range(30):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{ui}/", timeout=2)
            print(f"Neuron Explorer: http://127.0.0.1:{ui}/  (API on 127.0.0.1:{api})")
            return
        except Exception:
            time.sleep(1)
    print(f"warning: the Neuron Explorer UI isn't answering on 127.0.0.1:{ui} yet")


def copy_profile(s: aws.Settings, pod: str, container: str, src_dir: str, name: str, *, tries: int = 3) -> Path:
    """Copy ``src_dir`` from ``pod`` into the viewer's /profiles/<name>, keeping a copy in .state/aws/profiles/<name>.

    Two hops through this laptop, because one long kubectl-exec stream between two pods breaks on large captures
    (the device trace alone is ~60 MB): ``kubectl cp --retries`` resumes the download after a dropped stream, and
    the upload is a plain tar into the viewer, retried from scratch (it clears the destination first).
    """
    import shutil

    local = aws.STATE / "profiles" / name
    shutil.rmtree(local, ignore_errors=True)
    local.parent.mkdir(parents=True, exist_ok=True)
    _kubectl(s, "cp", "--retries=20", "-c", container, f"{pod}:{src_dir}", str(local), quiet=False)
    files = [f for f in local.rglob("*") if f.is_file()]
    if not files:
        raise RuntimeError(f"nothing copied from {pod}:{src_dir} (is the path right, and did the capture finish?)")
    print(f"downloaded {sum(f.stat().st_size for f in files) / 1e6:.1f} MB, {len(files)} files -> {local}")
    return upload_profile(s, local, name, tries=tries)


def upload_profile(s: aws.Settings, local: Path, name: str, *, tries: int = 3) -> Path:
    """A capture on this laptop -> the viewer's /profiles/<name> (a plain tar, retried from scratch)."""
    import tarfile
    import tempfile

    dst = f"{PROFILES}/{name}"
    with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
        with tarfile.open(tmp.name, "w") as t:          # uncompressed: the NTFF/NEFF files barely compress
            t.add(local, arcname=".")
        for attempt in range(1, tries + 1):
            with open(tmp.name, "rb") as f:
                p = subprocess.run(["kubectl", "exec", "-i", VIEWER, "--", "sh", "-c",
                                    f"rm -rf {shlex.quote(dst)} && mkdir -p {shlex.quote(dst)} && "
                                    f"tar xf - -C {shlex.quote(dst)}"],
                                   env=aws.env(s), stdin=f, capture_output=True, text=True, timeout=1800)
            if p.returncode == 0:
                break
            print(f"upload to {VIEWER} failed (attempt {attempt}/{tries}): {(p.stderr or p.stdout).strip()[-300:]}")
        else:
            raise RuntimeError(f"copy {local} -> {VIEWER}:{dst} failed {tries} times")
    print(_kubectl(s, "exec", VIEWER, "--", "sh", "-c", f"du -sh {shlex.quote(dst)}; "
                   f"find {shlex.quote(dst)} -type f | sed 's|.*/||' | sort | uniq -c | sort -rn | head -12").rstrip())
    return local


def restore_viewer(s: aws.Settings) -> list[str]:
    """A new viewer with every capture this laptop kept (.state/aws/profiles/<name>), for when the viewer pod was
    deleted (an older Clean up) or replaced: its /profiles and data path are emptyDirs, gone with the pod."""
    viewer_up(s)
    names = sorted(d.name for d in (aws.STATE / "profiles").glob("*") if d.is_dir() and any(d.rglob("*")))
    for name in names:
        upload_profile(s, aws.STATE / "profiles" / name, name)
        ingest(s, name)
    stop_port_forwards(("viewer",))
    port_forward_viewer(s)
    print(f"restored {len(names)} capture(s): {', '.join(names) or 'none on this laptop'}")
    return names


def ingest(s: aws.Settings, name: str) -> str:
    """`neuron-explorer view -d <dir> --ingest-only` into the running server's data path; prints the profile link."""
    return _kubectl(s, "exec", VIEWER, "--", "bash", "-lc",
                    f"{_PATH}; neuron-explorer view -d {PROFILES}/{name} --ingest-only --display-name {name} "
                    f"--data-path {DATA}", quiet=False)


def summary(s: aws.Settings, name: str) -> str:
    """The Summary page as text: MFU/HFU, HBM and DMA bandwidth utilization (HBU/MBU), arithmetic intensity."""
    return _kubectl(s, "exec", VIEWER, "--", "bash", "-lc",
                    f"{_PATH}; neuron-explorer view -d {PROFILES}/{name} --output-format summary-text",
                    quiet=False, check=False)


# --------------------------------------------------------------------------- part B: vLLM-Neuron inference
def scale_trn_workers(s: aws.Settings, n: int) -> None:
    """The ray-trn worker pods request every Neuron device on their node: 0 frees them for the vLLM pod."""
    patch = [{"op": "replace", "path": f"/spec/workerGroupSpecs/0/{k}", "value": n} for k in ("replicas", "minReplicas")]
    _kubectl(s, "patch", "raycluster", "ray-trn", "--type", "json", "-p", json.dumps(patch), quiet=False)
    if n == 0:
        _kubectl(s, "wait", "--for=delete", "pod", "-l", "ray.io/cluster=ray-trn,ray.io/node-type=worker",
                 "--timeout=600s", check=False, quiet=False)


def vllm_args(model: str, tp: int, max_model_len: int, max_num_seqs: int) -> list[str]:
    """`vllm serve` with the Neuron profiler mounted on /start_profile and /stop_profile. "cuda" is not a typo:
    it's the ProfilerKind slot vLLM-Neuron reinterprets. max_iterations >= 2, or collectives come out empty."""
    neuron_profiler = {"activities": ["device_profile", "system_profile"], "output_dir": f"{PROFILES}/raw"}
    return ["vllm", "serve", model, "--host", "0.0.0.0", "--port", "8000", "--served-model-name", MODEL_ID,
            "--tensor-parallel-size", str(tp), "--max-model-len", str(max_model_len),
            "--max-num-seqs", str(max_num_seqs),
            "--additional-config", json.dumps({"neuron_profiler": neuron_profiler}),
            "--profiler-config", json.dumps({"profiler": "cuda", "delay_iterations": 0, "max_iterations": 2})]


def vllm_pod(s: aws.Settings, pre: dict, image: str, model: str = MODEL, tp: int = 1,
             max_model_len: int = 2048, max_num_seqs: int = 8) -> dict:
    t, _ = s.groups["trn"]
    it = pre["info"][t]
    devices, cores = aws.neuron_layout(it)
    if tp > cores:
        raise ValueError(f"tensor parallel {tp} > {cores} logical NeuronCores on one {t}")
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": VLLM, "labels": {**LABELS, "app": VLLM}},
        "spec": {
            "nodeSelector": {"role": "trn-worker"}, "restartPolicy": "Never",
            "tolerations": [{"key": "aws.amazon.com/neuron", "operator": "Exists", "effect": "NoSchedule"}],
            "containers": [{
                "name": "vllm", "image": image, "command": vllm_args(model, tp, max_model_len, max_num_seqs),
                "env": [{"name": "NEURON_LOGICAL_NC_CONFIG", "value": str(aws.LNC)},
                        {"name": "HF_HOME", "value": "/models"},
                        # workers get time to flush their trace buffers on stop (else zero-byte .pb files)
                        {"name": "VLLM_NEURON_WORKER_TERMINATION_TIMEOUT", "value": "60"},
                        # vLLM-Neuron pins CPUs near the node's EFA NICs, and fails at start when the pod has none
                        # ("No EFA device found ... set NEURON_SKIP_EFA_AFFINITY=1"). One node, no EFA requested.
                        {"name": "NEURON_SKIP_EFA_AFFINITY", "value": "1"}],
                "ports": [{"containerPort": 8000, "name": "http"}],
                # first start downloads the model and compiles the NEFFs: give it up to 45 min
                "startupProbe": {"httpGet": {"path": "/health", "port": 8000}, "periodSeconds": 15,
                                 "failureThreshold": 180},
                "readinessProbe": {"httpGet": {"path": "/health", "port": 8000}, "periodSeconds": 10},
                "resources": aws._worker_resources(it, {"aws.amazon.com/neuron": str(devices)}),
                "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}, {"name": "models", "mountPath": "/models"},
                                 {"name": "profiles", "mountPath": PROFILES}]}],
            "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
                        {"name": "models", "emptyDir": {}}, {"name": "profiles", "emptyDir": {}}]}}


def vllm_up(s: aws.Settings, doc: dict, timeout_s: int = 2700) -> None:
    # A pod's spec is immutable and an exited one never turns Ready: replace any earlier vLLM pod, don't apply over it.
    _kubectl(s, "delete", "pod", VLLM, "--ignore-not-found", "--wait=true", quiet=False, check=False)
    _apply(s, doc)
    out = _kubectl(s, "wait", "--for=condition=Ready", f"pod/{VLLM}", f"--timeout={timeout_s}s", check=False)
    if "condition met" not in out:
        print(_kubectl(s, "logs", VLLM, "--tail=60", check=False))
        raise RuntimeError(f"pod/{VLLM} not Ready after {timeout_s}s: see its log above")


def port_forward_vllm(s: aws.Settings, port: int = 8010) -> None:
    p = subprocess.Popen(["kubectl", "port-forward", f"pod/{VLLM}", f"{port}:8000"], env=aws.env(s),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    _remember(p, "vllm")
    for _ in range(30):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            print(f"vLLM-Neuron: http://127.0.0.1:{port}/v1/chat/completions")
            return
        except Exception:
            time.sleep(1)
    print(f"warning: vLLM isn't answering on 127.0.0.1:{port} yet")


def _post(url: str, body: dict | None = None, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    return json.loads(raw) if raw.strip().startswith(b"{") else {}


def chat(port: int, question: str, max_tokens: int) -> dict:
    t0 = time.time()
    r = _post(f"http://127.0.0.1:{port}/v1/chat/completions",
              {"model": MODEL_ID, "max_tokens": max_tokens, "ignore_eos": True,
               "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]})
    return {"s": time.time() - t0, "tokens": r.get("usage", {}).get("completion_tokens", 0)}


def _sessions(s: aws.Settings) -> set[str]:
    """Session dirs under the vLLM profiler's output_dir: <instance>_pid_<pid>/<timestamp>, unknowable in advance."""
    out = _kubectl(s, "exec", VLLM, "--", "sh", "-c",
                   f"mkdir -p {PROFILES}/raw; find {PROFILES}/raw -mindepth 2 -maxdepth 2 -type d", check=False)
    return {l for l in out.splitlines() if l.startswith(f"{PROFILES}/raw/")}


def _collect(s: aws.Settings, before: set[str], phase: str, wait_s: int = 180) -> str:
    """Wait for the new session's device trace, then move it to /profiles/<phase> in the vLLM pod."""
    dst = f"{PROFILES}/{phase}"
    for _ in range(wait_s // 5):
        new = sorted(_sessions(s) - before)
        if new and "ntff" in _kubectl(s, "exec", VLLM, "--", "sh", "-c",
                                      f"find {' '.join(new)} -name '*.ntff' -size +0", check=False):
            moves = "; ".join(f"mkdir -p {dst}/{n.split('/')[-2]} && mv {n} {dst}/{n.split('/')[-2]}/" for n in new)
            _kubectl(s, "exec", VLLM, "--", "sh", "-c", f"rm -rf {dst}; {moves}")
            return dst
        time.sleep(5)
    raise RuntimeError(f"no device trace from the {phase} capture after {wait_s}s: "
                       f"kubectl logs {VLLM} | grep -i profil (zero-byte traces: HBM headroom; see the skill's traps)")


def capture_prefill(s: aws.Settings, port: int) -> str:
    """Arm while idle, one request with 1 output token, stop: the trace is (almost only) prefill."""
    before = _sessions(s)
    _post(f"http://127.0.0.1:{port}/start_profile")
    chat(port, "How do I reset my password? I tried the link in the email and it says expired.", 1)
    _post(f"http://127.0.0.1:{port}/stop_profile")
    return _collect(s, before, "vllm-prefill")


def capture_decode(s: aws.Settings, port: int, batch: int, max_tokens: int = 256) -> tuple[str, dict]:
    """``batch`` requests in flight, arm once they're decoding, stop. Also the client's view: tokens/s."""
    questions = [f"Customer #{i}: my order hasn't arrived and the tracking page is blank. What now?" for i in range(batch)]
    before = _sessions(s)
    t0 = time.time()
    with ThreadPoolExecutor(batch) as pool:
        futs = [pool.submit(chat, port, q, max_tokens) for q in questions]
        time.sleep(3)                              # past the prefills: the batch is decoding
        _post(f"http://127.0.0.1:{port}/start_profile")
        time.sleep(2)
        _post(f"http://127.0.0.1:{port}/stop_profile")
        res = [f.result() for f in futs]
    wall = time.time() - t0
    toks = sum(r["tokens"] for r in res)
    client = {"requests": batch, "completion_tokens": toks, "wall_s": round(wall, 2),
              "tokens_per_s": round(toks / wall, 1), "per_request_tokens_per_s":
              round(sum(r["tokens"] / r["s"] for r in res if r["s"]) / len(res), 1)}
    return _collect(s, before, "vllm-decode"), client


# --------------------------------------------------------------------------- clean up
def cleanup(s: aws.Settings, trn_workers: int, teardown_viewer: bool = False) -> None:
    """Delete the vLLM pod and give ray-trn its workers back. Neuron Explorer (pod and port-forward) stays up unless
    ``teardown_viewer``. The cluster itself: Tear down (which also ends the viewer)."""
    stop_port_forwards(("viewer", "vllm") if teardown_viewer else ("vllm",))
    pods = [VIEWER, VLLM] if teardown_viewer else [VLLM]
    _kubectl(s, "delete", "pod", *pods, "--ignore-not-found", "--wait=false", quiet=False, check=False)
    scale_trn_workers(s, trn_workers)
    if not teardown_viewer:
        print(f"Neuron Explorer is still up: http://127.0.0.1:3001/ (pod/{VIEWER}). After a kernel restart, re-run "
              "the viewer cell to forward it again; explorer.cleanup(S, TRN_WORKERS, teardown_viewer=True) removes it.")
