"""Build the series notebooks: part-1-training.ipynb and part-2-inference.ipynb (the 13 panels, run on AWS, billable).

    python tools/build_notebook.py        # writes both notebooks, never executes them

Both share one prelude (settings, preflight, create-or-reuse the EKS cluster, port-forwards) and end with Tear down;
each runs its own panels. Part 3 (Neuron Explorer) is tools/build_explorer_notebook.py. CREATE_CLUSTER = True and
TEARDOWN_AT_END = False by default: Run All creates the cluster (or reuses one that's already up) and leaves it running.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from comic import story  # noqa: E402

# The series. Panel numbers are drawn into the art, so a part's panels needn't be contiguous.
PARTS = {
    1: dict(file="part-1-training.ipynb", name="Training", panels=[1, 2, 3, 4, 5, 6, 7, 8, 11, 12],
            intro="From racked servers to a fine-tuning job that survives a dead worker: who hands out the machines "
                  "(Kubernetes, EKS), who does the math (PyTorch), who runs and heals the job (Ray Train), what "
                  "HyperPod takes off your plate, and the accelerators underneath."),
    2: dict(file="part-2-inference.ipynb", name="Inference", panels=[9, 10, 13],
            intro="The fine-tuned model goes live on the same trn2 node that trained it: Ray Serve replicas, one "
                  "NeuronCore each, load panel 12's checkpoint from S3 and autoscale (or panel 7's on GPUs), an "
                  "inference engine (vLLM or SGLang) owns the token hot path inside each replica, and the whole "
                  "stack is watched end to end."),
}
SERIES_FILES = {**{n: p["file"] for n, p in PARTS.items()}, 3: "part-3-neuron-explorer.ipynb"}
SERIES_NAMES = {**{n: p["name"] for n, p in PARTS.items()}, 3: "Neuron Explorer"}
NB = {n: ROOT / p["file"] for n, p in PARTS.items()}
cells: list = []        # (section, cell): section is "prelude", a panel number, or "teardown"
SECTION: object = "prelude"


def series_nav(part: int) -> str:
    return " · ".join(f"**Part {n} · {SERIES_NAMES[n]}** (this notebook)" if n == part
                      else f"[Part {n} · {SERIES_NAMES[n]}]({SERIES_FILES[n]})" for n in SERIES_FILES)


def md(s: str) -> None:
    cells.append((SECTION, nbf.v4.new_markdown_cell(s.strip("\n"))))


def py(s: str, hide: bool = False) -> None:
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if hide:
        c.metadata["jupyter"] = {"source_hidden": True}
        c.metadata["tags"] = ["hide-input"]
    cells.append((SECTION, c))


def gpu_cell(panel: str, src: str) -> None:
    """A cell that needs the GPU node group: with ENABLE_GPU = False it prints why it's skipped and moves on."""
    body = "\n".join("    " + l if l.strip() else l for l in src.strip("\n").splitlines())
    py(f"if not ENABLE_GPU:\n    gpu_skipped({panel!r})\nelse:\n{body}\n")


# What each panel does on the default Trainium-only run (ENABLE_GPU = False), shown under its header.
TRN_ONLY = {
    1: "runs: every node, including the trn2 worker", 2: "runs on the Trainium RayCluster (`ray-trn`)",
    3: "runs on the Trainium RayCluster (`ray-trn`)", 4: "runs (cluster-level, no accelerator needed)",
    5: "runs (cluster-level, no accelerator needed)", 6: "⏸ GPU only (FSDP2 over NCCL): skipped",
    7: "⏸ GPU only (Ray Train on GPUs + S3 checkpoints): skipped", 8: "runs on the Trainium RayCluster (`ray-trn`)",
    9: "runs on the Trainium RayCluster: Serve replicas on NeuronCores, serving panel 12's checkpoint", 10: "runs (a local config check, no cluster)",
    11: "⏸ GPU only (the DIY submit targets `ray-gpu`): skipped",
    12: "runs: Ray Train on 4 NeuronCores, saves the model for panel 9 (the cuda/nccl half is skipped)", 13: "runs: the Trainium cluster's metrics",
}


def panel_header(n: int, title: str, goal: str) -> None:
    """The panel image (a relative path, so it renders on GitHub too), its facts, and what the cell shows."""
    global SECTION
    SECTION = n
    p = story.PANELS[n]
    assert p["title"] == title, (n, p["title"], title)
    img = story.art(n).relative_to(ROOT).as_posix()
    md(f"---\n## {n} · {title}\n![Panel {n}: {p['subtitle']}]({img})\n\n"
       f"> **The facts:** {p['facts']}\n\n**On AWS:** {goal[0].upper() + goal[1:]}\n\n"
       f"**Trainium-only run:** {TRN_ONLY[n]}")


# =============================================================================== intro
md(f"""
> ☁️ **This creates billable resources in your account.** Your laptop only drives AWS (`eksctl`, `kubectl`, `helm`,
> `ray job submit` through port-forwards); every panel runs on the EKS nodes.
>
> 🧪 **Step by step** (prerequisites, cost, troubleshooting): [README → Running it](README.md#running-it).

**What it builds** (all in one region, all tagged `project=who-really-runs-your-training-job`):

| | `SIZE="small"` (default) | `SIZE="comic"` (full size, as in the story) |
|---|---|---|
| system node (both Ray heads) | 1 × m7i.2xlarge | 1 × m7i.2xlarge |
| GPU workers | 1 × g5.12xlarge (4 × A10G) | 2 × p5.48xlarge (8 × H100, 32 EFA) |
| Trainium workers | 1 × trn2.3xlarge (1 × Trainium2, 4 NeuronCores) | 2 × trn2.48xlarge (16 × Trainium2, 16 EFA) |
| also | EKS control plane, a VPC with NAT (eksctl), S3 bucket `comic-ray-<account>-<region>`, IRSA role for S3, KubeRay 1.4.0 | same + EFA placement groups |

The preflight cell prints **live on-demand prices** for your region. `small` is a few dollars to ~$10 per hour.
`comic` costs hundreds of dollars per hour and usually needs Capacity Blocks or ODCRs.

**Safety model**
* Every command uses the AWS profile you set below, and a **private kubeconfig** (`.state/aws/kubeconfig`).
  Your `~/.kube/config` and its contexts are never read or changed.
* Cells up to *Preflight* are **read-only**, and preflight prints the identity and account `PROFILE` resolves to.
  `CREATE_CLUSTER = True` by default: **Run All creates the cluster** (billing starts) or reuses one that's already up.
  Set it to `False` to stop at the *Create* cell and review preflight first.
* `TEARDOWN_AT_END = False` by default: the cluster **keeps running and billing** after the last panel, so the next
  part reuses it. Set it to `True` in the last part you run (or call `aws.teardown(S)`); the last section then deletes
  everything and lists anything left behind.

**What runs for real:** Kubernetes and its kubelets (panels 1 and 4), the devices
(`nvidia.com/gpu`, `aws.amazon.com/neuron`), real IAM (the Ray pods reach S3 through IRSA), NCCL on the GPUs,
the TorchNeuron backend on Trainium, and a real Prometheus endpoint on the Ray head.

> **Trainium by default, GPUs optional.** The defaults below build the **Trainium path** (`ENABLE_TRAINIUM = True`,
> `ENABLE_GPU = False`): one trn2.3xlarge on Spot in Melbourne (`ap-southeast-4c`, ≈ $1.80/h with the system node).
> The same trn2 node **trains** the model (panel 12, Part 1) and **serves** it (panel 9, Part 2: Ray Serve replicas on
> NeuronCores). The **GPU-only panels (6, 7, 11, the GPU half of 9 and the CUDA half of 12)** print a skip note and the
> run carries on; 2 and 8 need no GPU and use `ray-trn`. They
> need a g5/p5 node group in the **same AZ** as trn2, and on 2026-12-08 no such AZ had GPU Spot capacity (sa-east-1:
> placement score 1/10). To run them: set `ENABLE_GPU = True` and a `REGION`/`NODE_AZ` where preflight shows both
> types offered and Spot scores ≥ 4 (or `SPOT = False` for on-demand GPUs where trn2 isn't involved).
>
> **Status:** the Trainium path **ran end to end on AWS on 2026-12-08** (ap-southeast-4c, trn2.3xlarge Spot): Create,
> panels 1, 3, 4, 5, 12 (Ray Train, 4 workers × 1 NeuronCore) and 13, then Tear down with no leftovers (panels 2 and 8 on
> `ray-trn`, panel 12's checkpoint and serving it on NeuronCores in panel 9 are new and not yet run on hardware). The GPU panels
> are generated and statically checked but **not yet run on AWS**. Each cell says what it should print.
""")
py("""
# Kernel check: this notebook needs the use case's venv (torch, ray, boto3, yaml).
import os, sys
from pathlib import Path
here = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "comic" / "aws.py").exists()), None)
assert here, f"Open this notebook from the folder that holds comic/ and panels/ (cwd is {Path.cwd()})"
os.chdir(here); sys.path.insert(0, str(here))
missing = [m for m in ("torch", "ray", "boto3", "yaml") if __import__("importlib.util").util.find_spec(m) is None]
assert not missing, (f"Wrong kernel: {sys.executable} has no {missing}. Select Kernel -> 'Python 3.12 (comic-ray venv)' "
                     f"or the interpreter {here / 'venv' / 'bin' / 'python'} (README: Setup).")
""", hide=True)

md("## 0 · Settings (edit these)")
py("""
PROFILE          = "default"     # AWS CLI profile (~/.aws/config), e.g. "my-sandbox". "" = $AWS_PROFILE from the kernel's env
REGION           = "ap-southeast-4"  # Melbourne: trn2.3xlarge Spot (score 9/10 on 2026-12-08), no g5. With GPUs:
                                     # sa-east-1 has g5 + trn2 in one AZ; "comic" size: try us-east-2.
CLUSTER          = "comic-ray"
SIZE             = "small"       # "small" | "comic"  (see the table above)
ENABLE_GPU       = False         # Trainium-only for now: the GPU panels print a skip note (see the top)
ENABLE_TRAINIUM  = True
SPOT             = True          # accelerators on Spot: trn2 has no on-demand price in most regions. Cheaper, but a
                                 # request may go unfilled or be interrupted (Ray Train resumes from the S3 checkpoint)
NODE_AZ          = "ap-southeast-4c"  # pin the accelerator AZ (the only one with trn2.3xlarge here); "" = first shared AZ
HYPERPOD_CLUSTER = ""            # optional: an existing Ray-enabled HyperPod cluster name for panel 11

CREATE_CLUSTER   = True          # create the (billable) cluster, or reuse it; False = stop at Create after preflight
TEARDOWN_AT_END  = False         # True = delete everything in the last section (set it in the last part you run)
""")
py("""
import json, os, time
from comic import aws, style
from comic.run import sh


def gpu_skipped(panel):
    print(f"⏸ panel {panel}: GPU only, skipped as expected on a Trainium-only run (ENABLE_GPU = False).")

import subprocess
_saved = aws.STATE / "settings.json"          # written at Create: which account the running cluster is in
if not PROFILE and _saved.exists():
    PROFILE = json.loads(_saved.read_text()).get("profile", "")
    print(f"PROFILE not set in the cell: using {PROFILE!r}, saved when this cluster was created ({_saved.name})")
if _saved.exists() and PROFILE != (_was := json.loads(_saved.read_text()).get("profile")) and _was:
    print(f"⚠️ PROFILE={PROFILE!r}, but the running cluster was created with {_was!r}. Tear down needs that profile: "
          f"set PROFILE = {_was!r} (or \\"\\").")
if not PROFILE and os.environ.get("AWS_PROFILE"):
    PROFILE = os.environ["AWS_PROFILE"]
    print(f"PROFILE not set in the cell: using AWS_PROFILE={PROFILE} from the kernel's environment")
if not PROFILE:
    profiles = subprocess.run(["aws", "configure", "list-profiles"], capture_output=True, text=True).stdout.split()
    raise ValueError(
        "No AWS profile. Set PROFILE in the Settings cell above to one of: " + ", ".join(profiles or ["(none found)"])
        + ".  (Exporting AWS_PROFILE in a terminal doesn't reach this kernel unless the editor was started from that "
        "terminal.)")
# Fail now, with a clear message, if the profile's login has expired (SSO tokens do).
who = subprocess.run(["aws", "sts", "get-caller-identity", "--profile", PROFILE, "--output", "text",
                      "--query", "Arn"], capture_output=True, text=True)
if who.returncode:
    raise RuntimeError(f"profile {PROFILE!r} can't authenticate: {who.stderr.strip()[:300]}\\n"
                       f"Run in a terminal:  aws sso login --profile {PROFILE}   (or aws login), then re-run this cell.")
print(f"profile    : {PROFILE} -> {who.stdout.strip()}")
S = aws.Settings(profile=PROFILE, region=REGION, cluster=CLUSTER, size=SIZE,
                     enable_gpu=ENABLE_GPU, enable_trainium=ENABLE_TRAINIUM, spot=SPOT, node_az=NODE_AZ or None)
E = aws.env(S)                                  # real account, private kubeconfig, no ambient AWS_* settings
print("node groups:", S.groups)
print("kubeconfig :", E["KUBECONFIG"], "(private to this notebook)")
""")

md("""
## 0 · Preflight (read-only)
Checks the tools (`aws`, `eksctl`, `kubectl`, `helm`), **who you are**, which AZs in the region offer each instance type,
your **EC2 vCPU quotas**, the supported EKS versions, and **live hourly prices** from the AWS Pricing API.
Nothing is created.
""")
py("""
PRE = aws.preflight(S)
low = [name for name, (have, need, ok) in PRE["quotas"].items() if not ok]
if low:
    print("\\n⚠️ raise these quotas first (Service Quotas console, EC2):", low)
""")
md("""
The manifests this notebook will apply, rendered for your sizes from **EC2's own instance data**: GPU counts,
Neuron devices and cores, EFA interfaces, vCPU and memory. They're the panel 5, 7 and 12 manifests, filled in.
""")
py("""
FILES = aws.write_manifests(S, PRE)
style.code(".state/aws/cluster.yaml", lines=80, note="eksctl: node groups only, plus IRSA for S3 (panel 5)")
""")
py("""
for f in ("raycluster-gpu.yaml", "raycluster-trn.yaml"):
    if (aws.STATE / f).exists():
        style.code(f".state/aws/{f}", lines=90, note="KubeRay RayCluster (panels 7, 12)")
""")

md("""
## 0 · Create the cluster (billable, ~25–35 min)
`eksctl create cluster` (control plane, VPC, node groups, IRSA), then a check that the nodes advertise their devices
(eksctl installs the NVIDIA and Neuron device plugins; the cell falls back to their Helm charts), then KubeRay
and the two RayClusters. Each Ray pod `pip install`s Ray 2.58 into its image before `ray start`, so the first pods
take a few minutes.
""")
py("""
assert CREATE_CLUSTER, "CREATE_CLUSTER is False: stopped after preflight. Set it to True to create the cluster."
print(f"creating {S.cluster} in account {PRE['account']}, {S.region} (profile {PROFILE})")
t0 = time.time()
aws.create_cluster(S)
print(f"\\ncluster ready in {(time.time() - t0) / 60:.0f} min; estimated ${PRE['hourly_usd']:.2f}/h while it runs")
""")
py("""
# Ray dashboards and Prometheus endpoints, forwarded to this laptop
if ENABLE_GPU:
    aws.port_forward(S, "ray-gpu", {8265: 8265, 8080: 8080})
if ENABLE_TRAINIUM:
    aws.port_forward(S, "ray-trn", {8266: 8265, 8081: 8080})
GPU_ADDR, TRN_ADDR = "http://127.0.0.1:8265", "http://127.0.0.1:8266"
if ENABLE_GPU:
    t, n = S.groups["gpu"]
    GPUS_PER_NODE = sum(g["Count"] for g in PRE["info"][t]["GpuInfo"]["Gpus"]); TOTAL_GPUS = GPUS_PER_NODE * n
if ENABLE_TRAINIUM:
    t, n = S.groups["trn"]
    TRN_CORES = aws.neuron_layout(PRE["info"][t])[1] * n
print({k: v for k, v in globals().items() if k in ("GPUS_PER_NODE", "TOTAL_GPUS", "TRN_CORES")})
""")

# =============================================================================== 1
panel_header(1, "Racks Go In", "what the handoff looks like on a real cluster: every node Ready, with its OS, kernel, "
             "runtime and kubelet.")
py('out = sh("panels/01_racks_go_in/check_handoff.sh", env=E)')
md("""
**Expect:** one line per node (`system` and `trn-workers`, plus `gpu-workers` with GPUs) with *Amazon Linux 2023*, a 6.x kernel, containerd,
and a kubelet matching the EKS version, then `SUCCESS: handoff complete`.
""")

# =============================================================================== 2
panel_header(2, "The ML Engineer Logs In", "one `ray job submit` from your laptop reaching every node of a real "
             "cluster, through a port-forward and with no SSH.")
py("""
# No accelerator needed: a task on every Ray node. Trainium-only runs submit to ray-trn, otherwise to ray-gpu.
out = sh("panels/02_ml_engineer_logs_in/submit.sh", env=E if ENABLE_GPU else {**E, "RAY_ADDRESS": TRN_ADDR},
         keep=[r"^Ray sees", r"ran on node", r"^SUCCESS$", r"Job .* (submitted|succeeded)"])
""")
md("**Expect:** the head pod with no accelerators, and each worker pod with its accelerators (`{'neuron_cores': 4}` on trn2, `{'GPU': N}` on GPU workers). Node names are pod IPs, not hostnames you SSH into. On Trainium: not run on hardware yet.")

# =============================================================================== 3
panel_header(3, "Meet the Layers", "the same three questions, answered by a real Kubernetes, the model, and a real Ray cluster.")
py("""
if ENABLE_TRAINIUM:   # all three layers answer: Kubernetes (every node), PyTorch (the model), Ray (ray-trn's workers)
    out = sh("panels/03_meet_the_layers/who_owns_what.py", env={**E, "RAY_ADDRESS": TRN_ADDR})
if ENABLE_GPU:        # the GPU RayCluster: only Ray's answer differs (Kubernetes and PyTorch already answered)
    out = sh("panels/03_meet_the_layers/who_owns_what.py", env=E, keep=[r"^\\[Ray\\]"] if ENABLE_TRAINIUM else None)
""")
md("**Expect:** `[Kubernetes]` lines with real allocatable devices from the device plugins (`{'aws.amazon.com/neuron': '1'}` on the trn2 node), the `[PyTorch]` model line, then `[Ray] 2 node(s), workers available: … neuron_cores=4` and `SUCCESS`.")

# =============================================================================== 4
panel_header(4, "Kubernetes Sets the Table", "what a managed control plane looks like from inside: health checks pass, "
             "but there are no control-plane nodes or pods for you to see.")
py('out = sh("panels/04_kubernetes_sets_the_table/inspect_control_plane.sh", env=E)')
md("**Expect:** `/readyz` checks including etcd, API server IPs on port 443, **no** `tier=control-plane` pods, and a server dry-run that places the pod on a worker. This is panel 5's point, seen from Kubernetes.")

# =============================================================================== 5
panel_header(5, "On AWS, EKS Runs the Brain", "that on real AWS the control plane is an endpoint, and the node groups "
             "you own are real Auto Scaling groups of EC2 instances.")
py('out = sh("panels/05_eks_runs_the_brain/eks_brain.sh", env={**E, "CLUSTER_CONFIG": str(aws.STATE / "cluster.yaml")})')
py("""
import boto3
ec2 = boto3.Session(profile_name=PROFILE, region_name=REGION).client("ec2")
res = ec2.describe_instances(Filters=[{"Name": "tag:eks:cluster-name", "Values": [CLUSTER]},
                                      {"Name": "instance-state-name", "Values": ["running"]}])["Reservations"]
for i in (i for r in res for i in r["Instances"]):
    tags = {t["Key"]: t["Value"] for t in i.get("Tags", [])}
    print(f"{i['InstanceId']}  {i['InstanceType']:14s} {i['Placement']['AvailabilityZone']}  "
          f"nodegroup={tags.get('eks:nodegroup-name')}  launched by ASG {tags.get('aws:autoscaling:groupName', '?')[:40]}")
""")
md("**Expect:** only worker instances, each launched by its node group's Auto Scaling group: no API server or etcd host is in your account.")

# =============================================================================== 6
panel_header(6, "PyTorch Wants to Do Science", "FSDP2 over NCCL on real GPUs, and the same hang when one rank goes silent.")
md("Both runs go through a Ray job whose *driver* reserves the GPUs of one worker node (`--entrypoint-num-gpus`), so `torchrun` runs there.")
gpu_cell("6", """
out = aws.job(S, ["torchrun", "--nproc-per-node", str(GPUS_PER_NODE),
                      "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py"],
                  entrypoint_num_gpus=GPUS_PER_NODE, keep=[r"\\[rank", r"succeeded|failed"])
""")
md("""
#### ▶️ Now lose one rank
> ✅ **This job is supposed to fail.** The lesson is that the healthy ranks block in the collective, then the whole job dies.
""")
gpu_cell("6 (lose one rank)", """
out = aws.job(S, ["torchrun", "--nproc-per-node", str(GPUS_PER_NODE),
                      "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py",
                      "--kill-rank", str(GPUS_PER_NODE - 1), "--timeout-s", "30"],
                  entrypoint_num_gpus=GPUS_PER_NODE, keep=[r"\\[rank", r"FAILED|failed|Timeout|watchdog"], check=False)
assert "succeeded" not in out, "the job should NOT succeed with a rank missing"
print("\\n✅ As expected: one silent rank and the whole NCCL job is dead. No automatic recovery.")
""")

# =============================================================================== 7
panel_header(7, "Ray Steps In", "Ray Train fine-tuning on real GPUs, with checkpoints to real S3 through IRSA, "
             "surviving a worker crash.")
md("> ✅ The crash at step 60 is injected. Look for `RESUMED from checkpoint`.")
gpu_cell("7", """
STORAGE = f"s3://{S.bucket}/ray-results"
out = aws.job(S, ["python", "panels/07_ray_steps_in/ray_train_fsdp.py", "--use-gpu", "--num-workers", str(TOTAL_GPUS),
                      "--storage-path", STORAGE, "--kill-worker", "1", "--kill-at-step", "60"],
                  keep=[r"\\[ray-train\\] (step|worker|RESUMED|DONE|checkpoint URI)", r"health check failed"], check=False)
assert "RESUMED from checkpoint" in out, "expected a crash + resume"
CKPT = out.split("URI for Ray Serve: ")[1].split()[0]
print("\\n✅ checkpoint for panel 9:", CKPT)
""")
gpu_cell("7 (checkpoint in S3)", """
s3 = boto3.Session(profile_name=PROFILE, region_name=REGION).client("s3")
bucket, key = CKPT[5:].split("/", 1)
for o in s3.list_objects_v2(Bucket=bucket, Prefix=key.rsplit("/", 1)[0] + "/").get("Contents", []):
    if o["Key"].endswith("state.pt"):
        print(f"s3://{bucket}/{o['Key']}  ({o['Size']/1e6:.1f} MB)")
""")
md("**Real IAM at work:** the workers wrote to S3 with the `ray-s3` service account's IRSA role, which is scoped to this one bucket.")

# =============================================================================== 8
panel_header(8, "Ray's Two Tools: Tasks & Actors", "the same stateless/stateful split, on real pods.")
py("""
# CPU only: Trainium-only runs use ray-trn, otherwise ray-gpu.
out = aws.job(S, ["python", "panels/08_tasks_and_actors/tasks_and_actors.py"], address=GPU_ADDR if ENABLE_GPU else TRN_ADDR,
              keep=[r"^\\[(task|actor)\\]", "SUCCESS"])
""")
md("**Expect:** `[task]` lines that keep no state between calls, `[actor]` lines whose counter grows, and a restarted actor starting over; then `SUCCESS`. On Trainium: not run on hardware yet.")

# =============================================================================== 9
panel_header(9, "Ray Serve Takes It Live", "Serve replicas loading the fine-tuned checkpoint from real S3, and "
             "autoscaling under load: on NeuronCores (panel 12's model) and, with GPUs, on the GPU cluster (panel 7's).")
md("""
#### ▶️ Serving on Trainium (the trn2 node that trained it)
Each replica asks Ray for `neuron_cores: 1`, the resource Ray Train asked for in panel 12, so training and serving
share one node and one scheduler. A replica pins the core Ray gave it, then compiles the model's graph once, at
start-up. Every request is padded to the same length, so later requests reuse that graph and replicas the autoscaler
adds load it from the pod's NEFF cache.
""")
py("""
if ENABLE_TRAINIUM:
    if "TRN_CKPT" not in globals():   # panel 12 ran in Part 1 (another kernel): its newest checkpoint from S3
        TRN_CKPT = aws.latest_checkpoint(S, "trn-results/")
        print("checkpoint from panel 12:", TRN_CKPT)
    out = aws.job(S, ["python", "panels/09_ray_serve_takes_it_live/serve_chat.py", "--device", "neuron"],
                  address=TRN_ADDR, env_vars={"MODEL_URI": TRN_CKPT}, keep=[r"^\\[serve\\]", r"^SUCCESS"])
else:
    print("ENABLE_TRAINIUM is False: Trainium serving skipped")
""")
md("**Expect:** `[serve] cluster has neuron_cores=4; each replica takes 1`, a `graph ready in …s` line per replica (the first compiles; minutes, not seconds), `one chat -> replica … on neuron:0 <core>`, then `answered by 2 replica(s)` on different cores, and `SUCCESS`. The reply is gibberish-ish: panel 12 trains 3 steps.")
md("#### ▶️ Serving on GPUs (panel 7's checkpoint)")
gpu_cell("9 (GPU half)", """
if "CKPT" not in globals():   # panel 7 ran in Part 1 (another kernel): take its newest checkpoint from S3
    CKPT = aws.latest_checkpoint(S)
    print("checkpoint from panel 7:", CKPT)
out = aws.job(S, ["python", "panels/09_ray_serve_takes_it_live/serve_chat.py"], env_vars={"MODEL_URI": CKPT},
                  keep=[r"^\\[serve\\]", r"^SUCCESS"])
""")

# =============================================================================== 10
panel_header(10, "The Engine Inside the Replica", "where vLLM and SGLang plug in. This edition checks the config; "
             "running the engine needs the Ray Serve LLM image.")
py('out = sh(["panels/10_engine_inside_the_replica/serve_llm_engine.py", "--engine", "vllm", "--check"], env=E)')
md("""
To run the engine itself on this cluster, apply `panels/10_engine_inside_the_replica/rayservice.yaml` with its image set
to the AWS Ray Serve LLM DLC (`public.ecr.aws/deep-learning-containers/ray:serve-llm-cuda-*`) and a model you can
download. It's not automated here (model choice, size and licence are yours). On **Trainium** the engine is vLLM with
its Neuron backend: [Part 3](part-3-neuron-explorer.ipynb) runs it on the trn2 node to profile it.
""")

# =============================================================================== 11
panel_header(11, "Or Let HyperPod Run Ray", "that the submit command doesn't change between DIY KubeRay and HyperPod.")
gpu_cell("11 (DIY KubeRay)", """
out = sh("panels/11_or_let_hyperpod_run_ray/submit.sh", env={**E, "TARGET": "diy", "RAY_CLUSTER": "ray-gpu"},
         keep=[r"^>>", r"\\[hyperpod\\]", r"^SUCCESS"])
""")
py("""
if HYPERPOD_CLUSTER:   # your own Ray-enabled SageMaker HyperPod (EKS) cluster
    sh("panels/11_or_let_hyperpod_run_ray/submit.sh", env={**E, "TARGET": "hyperpod", "RAY_CLUSTER": HYPERPOD_CLUSTER},
       keep=[r"^>>", r"\\[hyperpod\\]", r"^SUCCESS"])
else:
    print("HYPERPOD_CLUSTER not set: skipped. Creating HyperPod is out of scope here (Studio or the HyperPod CLI).")
""")
md("**Expect (DIY):** the hang-detection registration warns that there's no HyperPod agent, because this is plain EKS. On HyperPod it registers, and hangs show up in CloudWatch.")

# =============================================================================== 12
panel_header(12, "The Muscle Underneath", "Ray Train on real Trainium2 NeuronCores, and (with GPUs) the same loop on real `cuda/nccl`.")
md("""
#### ▶️ Ray on real Trainium
Ray Train asks for `neuron_cores`. On Trainium the workers use the native TorchNeuron device and the `neuron`
process-group backend (Neuron SDK 2.34 image). The first steps compile the graph (NEFF), so expect minutes, not seconds.
""")
py("""
if ENABLE_TRAINIUM:
    out = aws.job(S, ["python", "panels/12_the_muscle_underneath/ray_on_trainium.py", "--num-workers", str(TRN_CORES),
                          "--cores-per-worker", "1", "--storage-path", f"s3://{S.bucket}/trn-results"],
                      address=TRN_ADDR, keep=[r"^\\[ray\\]", r"\\[trainium\\]", r"SUCCESS"])
    TRN_CKPT = aws.latest_checkpoint(S, "trn-results/")
    print("model for panel 9 (Part 2):", TRN_CKPT)
    sh(["kubectl", "get", "nodes", "-l", "role=trn-worker", "-o",
        "custom-columns=NODE:.metadata.name,TYPE:.metadata.labels.node\\\\.kubernetes\\\\.io/instance-type,"
        "NEURON:.status.allocatable.aws\\\\.amazon\\\\.com/neuron"], env=E, check=False)
""")
md("**Expect (ran 2026-12-08):** `[ray] cluster has neuron_cores=4; asking for 4 workers x 1 cores`, four `RayTrainWorker`s on the trn2 node (world ranks 0–3), `[trainium] worker 1: NEURON_RT_VISIBLE_CORES=1 device=neuron:1 ... loss=…`, then `SUCCESS` (~1 min).")
md("#### ▶️ The same loop on GPUs (`cuda/nccl`)")
gpu_cell("12 (cuda/nccl half)", """
out = aws.job(S, ["torchrun", "--nproc-per-node", "2", "panels/12_the_muscle_underneath/device_agnostic_train.py"],
                  entrypoint_num_gpus=2, keep=[r"\\[cuda", r"SUCCESS"])
""")

# =============================================================================== 13
panel_header(13, "The Whole Stack, Together", "the real metrics that Grafana (or the HyperPod dashboards) would read.")
py("""
import urllib.request
for name, port in [(n, p) for n, p, on in (("ray-gpu", 8080, ENABLE_GPU), ("ray-trn", 8081, ENABLE_TRAINIUM)) if on]:
    try:
        m = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
    except Exception as e:
        print(f"{name}: {type(e).__name__}"); continue
    fams = ["ray_node_cpu_utilization", "ray_node_gpus_utilization", "ray_tasks", "ray_actors",
            "ray_serve_deployment_request_counter_total"]
    print(f"{name}: " + ", ".join(f"{f}={sum(l.startswith(f) for l in m.splitlines())}" for f in fams))
print("dashboards:", ", ".join(u for u, on in (("http://127.0.0.1:8266 (Trainium cluster)", ENABLE_TRAINIUM),
                                               ("http://127.0.0.1:8265 (GPU cluster)", ENABLE_GPU)) if on))
print("cost so far:", aws.elapsed_cost(), f"at ≈ ${PRE['hourly_usd']:.2f}/h")
""")
md("For a persistent setup, install the Prometheus operator and apply `panels/13_the_whole_stack/podmonitor.yaml`. HyperPod does this for you (panel 11).")

# =============================================================================== teardown
SECTION = "teardown"
md("""
---
## Tear down (stops the billing)
Deletes the RayClusters, then `eksctl delete cluster` (node groups, VPC, IRSA role and the CloudFormation stacks),
then the S3 bucket, and lists anything still around. Takes ~10–15 min. It's safe to re-run, and it also
works from a fresh kernel after running only the Settings cells.

> **Done with the series?** `TEARDOWN_AT_END = False` by default, so the cluster is still up here and the next part's
> *Create* reuses it in a minute instead of building a new one in ~30 (Part 2 also finds panel 12's checkpoint in S3).
> In the last part you run, set `TEARDOWN_AT_END = True` (or run `aws.teardown(S)`) to stop the billing.
""")
py("""
if TEARDOWN_AT_END:
    aws.teardown(S, delete_bucket=True)
else:
    print("TEARDOWN_AT_END is False: the cluster is still running and billing. Run aws.teardown(S) when done.")
    aws.leftovers(S)
""")


def build(part: int) -> nbf.NotebookNode:
    """Part ``part``: its title, the shared prelude, its panels in order, then Tear down."""
    P = PARTS[part]
    by_section: dict = {}
    for sec, c in cells:
        by_section.setdefault(sec, []).append(c)
    missing = [n for n in P["panels"] if n not in by_section]
    assert not missing, f"part {part}: no cells for panels {missing}"
    nums = ", ".join(map(str, P["panels"]))
    title = nbf.v4.new_markdown_cell(
        f"# {story.TITLE}\n## Part {part} · {P['name']}\n{series_nav(part)}\n\n{P['intro']}\n\n"
        f"Panels {nums}, each run on a real Amazon EKS cluster with AWS Trainium2 and, optionally, NVIDIA GPU nodes. "
        f"Every part creates the cluster or **reuses it if it's already up**, and ends with *Tear down*.")
    nb = nbf.v4.new_notebook()
    nb.cells = [title, *by_section["prelude"], *(c for n in P["panels"] for c in by_section[n]), *by_section["teardown"]]
    nb.metadata = {"kernelspec": {"name": "comic-ray", "display_name": "Python 3.12 (comic-ray venv)", "language": "python"},
                   "language_info": {"name": "python"}, "title": f"{story.TITLE} Part {part}: {P['name']}"}
    return nb


def main(argv: list[str] | None = None) -> int:
    import argparse

    from tools.nb_outputs import carry_outputs
    ap = argparse.ArgumentParser(description="Write the part notebooks, keeping the outputs of unchanged cells.")
    ap.add_argument("--outputs-from", type=Path, action="append", default=[],
                    help="also take outputs from this executed notebook (e.g. an older run copy); repeatable")
    ap.add_argument("--clear-outputs", action="store_true", help="write the notebooks without any outputs")
    a = ap.parse_args(argv)
    placed = {n for P in PARTS.values() for n in P["panels"]}
    assert placed == set(story.PANELS), f"panels in no part: {set(story.PANELS) - placed}"
    for part in PARTS:
        nb = build(part)
        kept = 0 if a.clear_outputs else carry_outputs(nb, NB[part], *a.outputs_from)
        nbf.validate(nb)
        nbf.write(nb, NB[part])
        print(f"wrote {NB[part].relative_to(ROOT)} ({sum(c.cell_type == 'code' for c in nb.cells)} code cells, "
              f"outputs kept for {kept})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
