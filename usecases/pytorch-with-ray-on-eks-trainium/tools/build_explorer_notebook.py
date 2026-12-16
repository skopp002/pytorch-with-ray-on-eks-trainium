"""Build part-3-neuron-explorer.ipynb (the series' Part 3): Neuron Explorer on the Trainium node (billable cluster).

    python tools/build_explorer_notebook.py        # writes the notebook, never executes it

It uses the EKS cluster Part 1 or Part 2 created (it creates
no AWS resources), runs a Neuron Explorer viewer in a pod, and profiles (A) panel 12's Ray Train step on Trainium
and, opt-in, (B) panel 10's model served by vLLM-Neuron. Driver code: comic/explorer.py, comic/neuron_profile.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NB = ROOT / "part-3-neuron-explorer.ipynb"
cells: list = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def py(s: str, hide: bool = False) -> None:
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if hide:
        c.metadata["jupyter"] = {"source_hidden": True}
        c.metadata["tags"] = ["hide-input"]
    cells.append(c)


# =============================================================================== intro
md("""
# Who Really Runs Your Training Job?
## Part 3 · How efficiently does it use the NeuronCores? Neuron Explorer
[Part 1 · Training](part-1-training.ipynb) · [Part 2 · Inference](part-2-inference.ipynb) · **Part 3 · Neuron Explorer** (this notebook)

Panel 12 shows that Ray **places** work on Trainium2 NeuronCores. This notebook asks how well that work **uses**
them, with [Neuron Explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html),
the Neuron SDK's profiler. Its Summary page shows **MFU / HFU** (Model and Hardware FLOPs Utilization on the Tensor
Engine), **HBM and DMA bandwidth utilization** (HBU, MBU) and **arithmetic intensity**, which together tell you
whether a workload is compute-bound or memory-bound. Its trace viewers show where the gaps are: host,
device, DMA or collectives.

| Part | What runs on the trn2 node | How it's captured | Status |
|---|---|---|---|
| **A · training step** | panel 12's `ray_on_trainium.py --profile-dir`: Ray Train, TorchNeuron, FSDP2 | `torch.profiler` + `NeuronConfig` (rank 0, after warm-up) | not run on hardware yet |
| **B · inference** | panel 10's model (`Qwen/Qwen2.5-0.5B-Instruct`) served by **vLLM-Neuron** (AWS's SDK 2.34 DLC) in a Pod | vLLM's `/start_profile` + `/stop_profile`: one prefill and one steady-state decode capture | not run on hardware yet |

Both parts run by default and land in **one viewer**: *train-step*, *vllm-prefill* and *vllm-decode* side by side.

> **A sample, not a load test.** Part A profiles the tiny decoder (≈0.9 M parameters, 256 tokens per step), which
> barely loads a Trainium2 chip: expect HBM utilization around 0.5 % and an MFU near zero. That shows *how* to capture
> and read a profile, not what a tuned workload looks like. The README's *Why the NeuronCores look idle* section lists
> the model sizes, batch sizes and tensor parallelism that make a real load test.

> **Is this the right tool?** For "how efficient is my model on the NeuronCores", yes: Neuron Explorer reads the
> hardware's own counters. It is **not** a serving benchmark (TTFT, inter-token latency, requests/s; use
> `vllm bench serve` or Ray Serve's metrics), and it **can't see GPUs**: the GPU path of panels 9 and 10 needs
> Nsight / the PyTorch profiler instead. Part B moves inference onto Trainium so there is something to profile.

**Before you start:** run Part 1 (or Part 2) through *Create the cluster* with `ENABLE_TRAINIUM = True` (the defaults; `TEARDOWN_AT_END = False` keeps it up).
This notebook reads the cluster from `.state/aws/settings.json` and the private kubeconfig, creates **no AWS resources**,
and only adds pods to the cluster. It is billed as the cluster is, so stop when you're done: *Clean up* below, then
*Tear down* (the last section: set `TEARDOWN_AT_END = True`, or run `aws.teardown(S)`).

**The viewer.** `neuron-explorer view` serves a UI (port 3001) and an API (port 3002) on **localhost only**. Here it
runs in a pod on the system node, and `kubectl port-forward` plays the role of the docs' SSH tunnel: open
http://127.0.0.1:3001 on your laptop. Both ports must be forwarded, or the page loads with no data.
""")
py("""
# Kernel check: this notebook needs the use case's venv (ray, boto3, yaml).
import os, sys
from pathlib import Path
here = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "comic" / "explorer.py").exists()), None)
assert here, f"Open this notebook from usecases/pytorch-with-ray-on-eks-trainium (cwd is {Path.cwd()})"
os.chdir(here); sys.path.insert(0, str(here))
missing = [m for m in ("ray", "boto3", "yaml") if __import__("importlib.util").util.find_spec(m) is None]
assert not missing, (f"Wrong kernel: {sys.executable} has no {missing}. Select Kernel -> 'Python 3.12 (comic-ray venv)' "
                     f"or the interpreter {here / 'venv' / 'bin' / 'python'} (README: Setup).")
""", hide=True)

md("## 0 · Settings (edit these)")
py("""
PROFILE               = "default"  # AWS CLI profile; "" = the one saved when Part 1 / Part 2 created the cluster
TEARDOWN_AT_END       = False      # True = after Clean up, delete the whole cluster (the last part of the series)
TEARDOWN_EXPLORER     = False      # True = Clean up deletes the Neuron Explorer viewer too; False = it stays up
RUN_TRAINING_PROFILE  = True     # Part A: panel 12's training step
PROFILE_STEPS         = 3        # steps recorded, after panel 12's 3 warm-up steps (the compile happens there)

RUN_INFERENCE_PROFILE = True     # Part B: serve with vLLM-Neuron on the trn2 node (frees the Ray workers until Clean up)
VLLM_IMAGE            = "public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04"
                                 # AWS's vLLM-Neuron DLC for Neuron SDK 2.34 (the training image's SDK); or your own build
MODEL                 = "Qwen/Qwen2.5-0.5B-Instruct"   # panel 10's default MODEL_SOURCE (small, ungated); any you can download
TENSOR_PARALLEL       = 1        # NeuronCores per model copy (trn2.3xlarge has 4 at LNC=2)
BATCH                 = 8        # concurrent requests in the decode capture (= --max-num-seqs)
""")
py("""
import json, re, subprocess
from comic import aws, explorer
from comic.run import sh

saved = aws.STATE / "settings.json"
assert saved.exists() and (aws.STATE / "kubeconfig").exists(), (
    "No cluster yet: run part-1-training.ipynb (or part 2) through 'Create the cluster' first.")
d = json.loads(saved.read_text())
if PROFILE and PROFILE != d["profile"]:
    print(f"⚠️ PROFILE={PROFILE!r}, but the cluster was created with {d['profile']!r}: set PROFILE = {d['profile']!r} "
          "(or \\"\\") if the next cell can't find it.")
S = aws.Settings(profile=PROFILE or d["profile"], region=d["region"], cluster=d["cluster"], size=d["size"],
                 enable_gpu=d["enable_gpu"], enable_trainium=d["enable_trainium"], spot=d["spot"],
                 node_az=d.get("node_az"), bucket=d.get("bucket"))
assert "trn" in S.groups, "the cluster has no Trainium node group (Part 1 ran with ENABLE_TRAINIUM = False)"
E = aws.env(S)
who = subprocess.run(["aws", "sts", "get-caller-identity", "--profile", S.profile, "--output", "text",
                      "--query", "Account"], capture_output=True, text=True)
if who.returncode:
    raise RuntimeError(f"profile {S.profile!r} can't authenticate: {who.stderr.strip()[:300]}\\n"
                       f"Run in a terminal:  aws sso login --profile {S.profile}, then re-run this cell.")
assert who.stdout.strip() == d["account"], f"profile {S.profile} is account {who.stdout.strip()}, the cluster is in {d['account']}"
status = subprocess.run(["aws", "eks", "describe-cluster", "--name", S.cluster, "--region", S.region, "--profile", S.profile,
                         "--query", "cluster.status", "--output", "text"], capture_output=True, text=True).stdout.strip()
assert status == "ACTIVE", (f"cluster {S.cluster} in {S.region} is {status or 'not found'}: run Part 1 "
                            "through 'Create the cluster' first.")
print(f"cluster {S.cluster} in {S.region}, account {d['account']}; node groups {S.groups}")
sh(["kubectl", "get", "raycluster", "ray-trn"], env=E, check=False)
""")
py("""
PRE = aws.preflight(S)            # read-only: the trn instance's Neuron layout, from EC2's own data
t, n = S.groups["trn"]
TRN_WORKERS = n
TRN_CORES = aws.neuron_layout(PRE["info"][t])[1] * n
aws.port_forward(S, "ray-trn", {8266: 8265})
TRN_ADDR = "http://127.0.0.1:8266"
print(f"{n} x {t}: {TRN_CORES} logical NeuronCores")
""")

md("""
## 1 · Start the viewer
A pod `neuron-explorer` on the system node, from the same Neuron image as the Ray workers (it ships
`aws-neuronx-tools`, which provides `neuron-explorer`). It runs `neuron-explorer view --data-path /data`. Profiles are
copied into its `/profiles/<name>` folder and ingested from there.
""")
py("""
explorer.viewer_up(S)
explorer.port_forward_viewer(S)
""")
md("**Expect:** `pod/neuron-explorer created`, a `neuron-explorer` version line, then `Neuron Explorer: http://127.0.0.1:3001/`. Open it: the Profile Manager is empty for now.")

# =============================================================================== A
md("""
---
## A · Profile panel 12's training step
The same `ray job submit` as panel 12, plus `--profile-dir`. All workers run 3 warm-up steps (the NEFFs compile here)
and then `PROFILE_STEPS` more. Rank 0 records its steps under `torch.profiler` with a `NeuronConfig`
(`comic/neuron_profile.py`): device trace (`*.ntff` + NEFFs), Neuron Runtime system trace (`ntrace.pb`), host CPU and memory,
and the framework trace. The other ranks run the same steps without recording, because FSDP2's collectives need every rank.
The job prints `SUCCESS` only if the device trace, NEFFs and system trace are on disk.
""")
py("""
if not RUN_TRAINING_PROFILE:
    print("RUN_TRAINING_PROFILE is False: skipped")
else:
    out = aws.job(S, ["python", "panels/12_the_muscle_underneath/ray_on_trainium.py", "--num-workers", str(TRN_CORES),
                      "--cores-per-worker", "1", "--storage-path", f"s3://{S.bucket}/trn-results",
                      "--profile-dir", "/tmp/neuron-profiles/train", "--profile-steps", str(PROFILE_STEPS)],
                  address=TRN_ADDR, keep=[r"^\\[ray\\]", r"\\[trainium\\]", r"\\[profile\\]", r"SUCCESS"])
    m = re.search(r"\\[profile\\] pod=(\\S+) dir=(\\S+)", out)
    TRAIN_POD, TRAIN_DIR = m.group(1), m.group(2)
    print(f"\\nrank 0's capture: {TRAIN_POD}:{TRAIN_DIR}")
""")
md("""
**Expect:** panel 12's lines, then
`[profile] pod=ray-trn-trn-workers-… dir=/tmp/neuron-profiles/train/rank0 steps=3 files={'*.ntff': 1+, '*.neff': 1+, 'ntrace.pb': 1, …} complete=True`
and `SUCCESS`. If `complete=False`: no `*.neff` means the NEFF cache wasn't copied (`TORCH_NEURONX_NEFF_CACHE_DIR` is set on
the workers by Part 1's RayCluster). No `*.ntff` means the device profile didn't start (look at the worker log
for `NeuronConfig`).
""")
py("""
if RUN_TRAINING_PROFILE:
    explorer.copy_profile(S, TRAIN_POD, "ray-worker", TRAIN_DIR, "train-step")
    explorer.ingest(S, "train-step")
    explorer.summary(S, "train-step")
""")
md("""
**Reading it** (http://127.0.0.1:3001 → *train-step*):
* **Summary**: expect a **low MFU**. The tiny decoder is a few MB of weights on a chip built for billions, so most of the step is
  launch, DMA and host overhead, not Tensor Engine work. That's the lesson at this size: utilization comes from the
  model and batch filling the hardware. Compare **HBM vs DMA HBU/MBU** to see which resource limits data movement.
* **System Trace**: gaps between `nc_exec_running` events are time the NeuronCore waited on the host (Python, the
  framework, Ray). With FSDP2 you'll also see the all-gather and reduce-scatter collectives between the steps.
* **Device Trace**: the Tensor, Vector, Scalar and GpSimd engine rows and the DMA queues for one NEFF execution.
""")

# =============================================================================== B
md("""
---
## B · Profile inference: panel 10's model on vLLM-Neuron
Panel 10 serves with vLLM on **GPUs**, which Neuron Explorer can't see. Here the same model is served by **vLLM-Neuron**
(the Neuron backend plugin for vLLM) in a Pod on the trn2 node. The Pod uses this method from the Neuron agentic
development skill
[`neuron-framework-profiling-vllm-neuron`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/developer_guides/neuron-framework-profiling-vllm-neuron.html):
`--profiler-config '{"profiler": "cuda", …}'` mounts `/start_profile` and `/stop_profile` (on Neuron the "cuda" slot
dispatches to the Neuron profiler), and a `neuron_profiler` block in `--additional-config` says where traces go.

Two captures, because they stress the hardware differently:
* **prefill**: arm while idle, send one request with 1 output token, stop. Big matmuls over the whole prompt, usually compute-bound.
* **decode**: `BATCH` requests in flight, arm once they're decoding, stop. One token per sequence per step, usually HBM-bound.

The `ray-trn` workers hold every Neuron device on the node, so this part scales them to 0 first. *Clean up* gives them
back. The first start downloads the model and compiles the NEFFs, so allow 10 to 30 minutes.
""")
py("""
if not RUN_INFERENCE_PROFILE:
    print("RUN_INFERENCE_PROFILE is False: skipped")
else:
    assert VLLM_IMAGE, "set VLLM_IMAGE in Settings: a vLLM-Neuron image for Neuron SDK 2.34"
    explorer.scale_trn_workers(S, 0)
    explorer.vllm_up(S, explorer.vllm_pod(S, PRE, VLLM_IMAGE, model=MODEL, tp=TENSOR_PARALLEL,
                                          max_num_seqs=BATCH))
    explorer.port_forward_vllm(S, 8010)
    print(explorer.chat(8010, "How do I reset my password?", 32))     # warm-up, and a check that it answers
""")
md("**Expect:** the RayCluster patched, the old worker pod deleted, `pod/vllm-neuron created`, a wait while it compiles, then `vLLM-Neuron: http://127.0.0.1:8010/…` and a warm-up answer with ~32 tokens.")
py("""
if RUN_INFERENCE_PROFILE:
    PREFILL = explorer.capture_prefill(S, 8010)
    DECODE, CLIENT = explorer.capture_decode(S, 8010, BATCH)
    print("client side:", CLIENT)
    for name, path in (("vllm-prefill", PREFILL), ("vllm-decode", DECODE)):
        explorer.copy_profile(S, explorer.VLLM, "vllm", path, name)
        explorer.ingest(S, name)
        explorer.summary(S, name)
""")
md("""
**Reading it:**
* **prefill vs decode MFU**: prefill should be much higher. Decode at small batch spends its time streaming weights and the
  KV-cache from HBM, so look at **HBM MBU** there. High MBU with low MFU means memory-bound, and the usual fix is more
  sequences per step (raise `BATCH`), not more cores.
* **client side** (`tokens_per_s`) is what users feel. The profile explains it: in the decode System Trace, the share of each
  step in `nc_exec_running` versus host time is the share the device is actually working.
* To go further, run the agentic skill
  [`neuron-framework-profile-analysis-vllm-neuron`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/developer_guides/neuron-framework-profile-analysis-vllm-neuron.html)
  on these captures. It localizes the bottleneck to compute, collective or host (below).
""")

# =============================================================================== agentic
md("""
---
## Going further · Neuron agentic development (Claude Code / Kiro)
[Neuron agentic development](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-agentic-development/index.html)
is a set of agents and skills for coding assistants, and their profiling and analysis skills drive Neuron Explorer.
The ones that fit here:

| Skill | Use it for |
|---|---|
| `neuron-framework-profiling-vllm-neuron` | the captures of Part B, automated (prefill/decode isolation, capture checks, `manifest.json`) |
| `neuron-framework-profile-analysis-vllm-neuron` | "where is the decode step's time going?": compute, collective or host |
| `neuron-parallelism-planner`, `neuron-hardware-entitlement` | pick TP and batch **before** paying for hardware, and the roofline to compare MFU/MBU against |
| `neuron-nki-profiling`, `neuron-nki-profile-querying` | if you write NKI kernels for the tiny decoder |

They expect to run **on a Trn instance** (Neuron DLAMI, `aws-neuronx-tools`, the Python packages) with the assistant
co-located, not on a laptop driving EKS. On a trn2 dev box:
```bash
pip install --upgrade neuron-agentic-development --extra-index-url https://pip.repos.neuron.amazonaws.com
deploy-neuron-agentic-development-to-claude      # or: deploy-neuron-agentic-development-to-kiro
```
Every capture is also on this laptop, in `.state/aws/profiles/<name>/` (the cell below lists them). Copy one over and ask, for example,
*"analyze the vLLM-Neuron decode profile in ./vllm-decode"*.
""")
py("""
for d in sorted((aws.STATE / "profiles").glob("*")):   # copy_profile keeps a local copy of every capture
    files = [f for f in d.rglob("*") if f.is_file()]
    print(f"{d}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")
""")

# =============================================================================== clean up
md("""
---
## Clean up
Deletes the vLLM pod and gives `ray-trn` its workers back so Part 1's panel 12 runs again. With `TEARDOWN_EXPLORER = False`
(the default) the **Neuron Explorer viewer stays up** at http://127.0.0.1:3001/; `True` deletes it too. The captures
stay on this laptop either way, in `.state/aws/profiles/`.
""")
py("""
explorer.cleanup(S, TRN_WORKERS, teardown_viewer=TEARDOWN_EXPLORER)   # stops only this notebook's port-forwards
""")
md("""
Viewer gone (deleted, or this kernel restarted and lost its port-forward)? `explorer.restore_viewer(S)` starts a new
one, loads every capture from `.state/aws/profiles/` into it, and forwards http://127.0.0.1:3001/ again. No re-profiling.
""")
md("""
---
## Tear down (stops the billing)
The same *Tear down* as Parts 1 and 2: RayClusters, `eksctl delete cluster`, the S3 bucket, then a list of anything left.
""")
py("""
if TEARDOWN_AT_END:
    aws.teardown(S, delete_bucket=True)
else:
    print("TEARDOWN_AT_END is False: the cluster is still running and billing. Run aws.teardown(S) when done.")
    aws.leftovers(S)
""")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "comic-ray", "display_name": "Python 3.12 (comic-ray venv)", "language": "python"},
                   "language_info": {"name": "python"}, "title": "Who Really Runs Your Training Job? Part 3: Neuron Explorer"}
    return nb


def main(argv: list[str] | None = None) -> int:
    import argparse

    from tools.nb_outputs import carry_outputs
    ap = argparse.ArgumentParser(description="Write Part 3, keeping the outputs of unchanged cells.")
    ap.add_argument("--outputs-from", type=Path, action="append", default=[],
                    help="also take outputs from this executed notebook; repeatable")
    ap.add_argument("--clear-outputs", action="store_true", help="write the notebook without any outputs")
    a = ap.parse_args(argv)
    nb = build()
    kept = 0 if a.clear_outputs else carry_outputs(nb, NB, *a.outputs_from)
    nbf.validate(nb)
    nbf.write(nb, NB)
    print(f"wrote {NB.relative_to(ROOT)} ({sum(c.cell_type == 'code' for c in nb.cells)} code cells, outputs kept for {kept})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
