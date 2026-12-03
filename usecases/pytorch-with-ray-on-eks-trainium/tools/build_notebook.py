"""Build (and optionally execute) emulator-who-really-runs-your-training-job.ipynb.

    python tools/build_notebook.py              # write the notebook, no outputs
    python tools/build_notebook.py --execute    # write it, then run every cell on the laptop stack

The notebook is generated, so edit this file rather than the .ipynb. Each of the
13 panels follows the same rhythm:

    the comic panel  ->  why it matters  ->  read the code  ->  try it (laptop)
                     ->  what just happened  ->  on real AWS
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "emulator-who-really-runs-your-training-job.ipynb"

cells: list = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def py(s: str, hide: bool = False) -> None:
    c = nbf.v4.new_code_cell(s.strip("\n"))
    if hide:  # the comic panels: show the art, fold the call
        c.metadata["jupyter"] = {"source_hidden": True}
        c.metadata["tags"] = ["hide-input"]
    cells.append(c)


def panel_header(n: int, title: str, goal: str) -> None:
    md(f"---\n## {n} · {title}\n> **You'll learn:** {goal}")
    py(f"story.show({n})", hide=True)


def real_aws(s: str) -> None:
    md("#### ☁️ On real AWS\n" + s.strip("\n"))


# =============================================================================== intro
py("""
# Kernel check: this notebook needs the use case's .venv (torch, ray, moto). Fail clearly, not 20 cells later.
import os, sys
from pathlib import Path
here = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "comic" / "laptop.py").exists()), None)
assert here, f"Open this notebook from usecases/pytorch-with-ray-on-eks-trainium (cwd is {Path.cwd()})"
os.chdir(here); sys.path.insert(0, str(here))
missing = [m for m in ("torch", "ray", "moto", "boto3") if __import__("importlib.util").util.find_spec(m) is None]
assert not missing, (f"Wrong kernel: {sys.executable} has no {missing}. Pick the kernel "
                     f"'Python 3.12 (comic-ray .venv)' or interpreter {here / '.venv/bin/python'} -- see README.")
from comic import story
story.show_cover()
""", hide=True)
md("""
# Who Really Runs Your Training Job?
### PyTorch + Ray on Amazon EKS, SageMaker HyperPod and AWS Trainium: the comic, runnable

> 💻 **Laptop edition.** Everything below runs on this machine against an AWS emulator and a local Ray cluster.
> No account, no cost. The same panels on **real EKS with real GPU and Trainium instances** are in
> [`who-really-runs-your-training-job.ipynb`](who-really-runs-your-training-job.ipynb).

This notebook is the comic *Ray-EKS-Sagemaker-Comic.pdf*, panel by panel, with each
panel's claim backed by code you run. One storyline goes through all of it: we
**fine-tune a small customer-support decoder with Ray Train, checkpoint it to S3, and
serve it with Ray Serve**, and along the way we ask each layer what it actually owns.

| Layer | Owns | Panels |
|---|---|---|
| DevOps / AWS | the metal, the network, the managed control plane | 1, 4, 5 |
| **Kubernetes** (EKS, or HyperPod) | *allocates* machines and devices | 3, 4, 5, 12 |
| **PyTorch** | *computes* the model and gradients | 6, 12 |
| **Ray** (Train, Serve, Core) | *coordinates* workers and survives failures | 2, 7, 8, 9, 10, 11 |
| vLLM / SGLang | the token hot path inside a Serve replica | 10 |
| Ray Dashboard · Prometheus · Grafana | watches all of it | 13 |

**How to read it:** each panel follows the same rhythm, **🖼 comic → 📖 read the code → ▶️ try it →
🔍 what just happened → ☁️ on real AWS**. The code cells call the real scripts in
`panels/NN_*/`, the same ones `run_all_local.sh` and `tests/` run, so the notebook and
the scripts can't drift apart.
""")

md("""
## 0 · The laptop stack: AWS, EKS and a GPU/Trainium cluster, emulated on one machine

Nothing in this notebook needs an AWS account, a GPU or Docker. `comic.laptop` brings up:

| On real AWS | On this laptop | Real or emulated? |
|---|---|---|
| Amazon S3 (checkpoints) | **moto** server on `127.0.0.1:4566`, bucket `comic-ray-ckpt` | real S3 API; Ray Train writes checkpoints through it |
| EKS control plane + node groups | moto EKS: cluster `comic-ray` with `system` / `gpu-workers` (p5.48xlarge) / `trn-workers` (trn2.48xlarge) | API only, no kubelets |
| EC2 instance facts | moto's instance-type catalog (real vCPU / memory / GPU / Neuron / EFA counts) | real data |
| SageMaker HyperPod | moto: cluster `hp-ray`, EKS-orchestrated, `ml.trn1.32xlarge` × 2 | API only |
| Ray head on a system node | `ray start --head`: 0 GPUs, resource `system`, dashboard `:8265`, metrics `:8080` | **real Ray** |
| GPU worker node | Ray node `gpu-worker-0` advertising `GPU: 2` | real Ray, emulated GPUs |
| Trainium worker node | Ray node `trn-worker-0` advertising `neuron_cores: 8` | real Ray, emulated NeuronCores |

The emulated accelerators are bookkeeping only. Ray schedules against them and sets
`CUDA_VISIBLE_DEVICES` / `NEURON_RT_VISIBLE_CORES` exactly as it does on real nodes,
but the math runs on the CPU over `gloo`.

> 🔒 **Isolation.** `laptop.activate()` gives this kernel, and every script it starts,
> fake AWS credentials, `AWS_ENDPOINT_URL` → the emulator, and a *private* `KUBECONFIG`
> that points nowhere. Nothing here can reach your real AWS account or the cluster in
> your normal `~/.kube/config`.
""")
py("""
import os, json, sys, time
sys.path.insert(0, os.getcwd())                     # this use case's root
from comic import laptop, story, style
from comic.run import sh

STARTED_HERE = not laptop.ray_up()                  # only tear down what this notebook started
info = laptop.up()                                  # emulator + seeded "AWS account" + 3-node Ray
laptop.activate()                                   # this kernel now talks to the laptop stack only
os.environ["PIP_IN_RUNTIME_ENV"] = "0"              # deps are in the venv; panel 11 explains the pip path

# Shared by several panels, so any panel can run right after this cell, in any order.
TORCHRUN = ["torchrun", "--master-addr", "127.0.0.1"]
def latest_checkpoint():
    \"\"\"The S3 URI panel 7 (or 13) last wrote; None until one of them has run.\"\"\"
    f = laptop.STATE / "latest_checkpoint"
    return f.read_text().strip() if f.exists() else None
print(json.dumps(info, indent=2))
""")
md("""
### How representative is this emulator?
Measured, not assumed. The check below compares the emulator with the AWS docs, and also asserts the
*known gaps*, so a gap can't go unnoticed. The full write-up, with what each gap means for each
panel, is in **[EMULATOR.md](EMULATOR.md)**. In short:

* ✅ **Faithful:** EC2 instance facts (p5 / trn2 / trn1 vCPU, memory, accelerators, EFA), S3 as Ray uses it,
  the API response shapes, and the AWS CLI and boto3 themselves. **Ray, PyTorch and Serve are the real software.**
* ⚠️ **Record-keeping only:** EKS and HyperPod have no Kubernetes or nodes behind them and are `ACTIVE`
  instantly. **IAM isn't enforced at all**, so permission mistakes only show up on real AWS.
* 🧪 **Emulated hardware:** `GPU` and `neuron_cores` are counts. The math runs on CPU with gloo, so timings mean nothing.
""")
py('out = sh("tools/check_emulator_fidelity.py")')
py("""
import boto3
sts, eks = boto3.client("sts"), boto3.client("eks")
print("AWS account (emulated):", sts.get_caller_identity()["Account"], "via", os.environ["AWS_ENDPOINT_URL"])
print("EKS clusters:", eks.list_clusters()["clusters"])
print("Kubernetes reachable from this kernel:", laptop.k8s_reachable(), "(opt-in: laptop/k8s_up.sh)")
""")

# =============================================================================== 1
panel_header(1, "Racks Go In", "what \"handing the cluster to software\" concretely means: every node "
             "Ready, with OS, kernel, container runtime and kubelet reported to the API server.")
md("""
#### 📖 Read the code
DevOps's last job is a cluster where every node has registered. `check_handoff.sh`
is the checklist: it's read-only, and it only needs `kubectl get nodes`.
""")
py('style.code("panels/01_racks_go_in/check_handoff.sh", start=r"^set ", lines=20)')
md("""
#### ▶️ Try it
This panel needs a real Kubernetes API, and the AWS emulator doesn't provide one. With the
opt-in KWOK cluster (`laptop/k8s_up.sh`, see the README) it runs against fake `system`,
`p5` and `trn2` nodes. Without it, the cell explains itself and moves on.
""")
py("""
if laptop.k8s_reachable():
    sh("panels/01_racks_go_in/check_handoff.sh")
else:
    print("No Kubernetes API on this laptop (KWOK is opt-in), so the handoff check is skipped.")
    print("What DevOps installed it with is still real config:")
    style.code("panels/01_racks_go_in/kubeadm-init.yaml", lines=30)
""")
real_aws("""
```bash
aws eks update-kubeconfig --name <cluster> --region <region>
./panels/01_racks_go_in/check_handoff.sh       # read-only: kubectl get nodes -o json
```
On EKS there is no `kubeadm init`: the control plane is AWS's (panel 5), and "racks
go in" means **node groups join**.
""")

# =============================================================================== 2
panel_header(2, "The ML Engineer Logs In", "how one `ray job submit` from a laptop places work on every "
             "node, with no SSH and no hostnames.")
md("#### 📖 Read the code\n`hello_cluster.py` pins one zero-CPU task to each node and asks it where it landed:")
py('style.code("panels/02_ml_engineer_logs_in/hello_cluster.py", start=r"^ray.init", lines=22)')
md("#### ▶️ Try it\n`submit.sh` is the only command the engineer types. It goes to the Ray **job server** (dashboard port 8265).")
py(r"""
out = sh("panels/02_ml_engineer_logs_in/submit.sh",
         keep=[r"^Ray sees", r"ran on node", r"^SUCCESS$", r"Job '.*' (submitted|succeeded)"])
""")
md("""
#### 🔍 What just happened
* `ray job submit` uploaded `--working-dir` to the head node, and the head ran `hello_cluster.py` **as the driver**.
* Each task landed on a different node: `head`, `gpu-worker-0` and `trn-worker-0`. Each one reported the
  accelerators its node **advertises to Ray**: `GPU` on one, `neuron_cores` on the other, none on the head.
* The engineer never typed a hostname.
""")
real_aws("""
```bash
kubectl port-forward svc/<raycluster>-head-svc 8265:8265 &      # KubeRay on EKS (panel 7)
RAY_ADDRESS=http://127.0.0.1:8265 ./panels/02_ml_engineer_logs_in/submit.sh
```
On SageMaker HyperPod the address becomes an IAM-authenticated endpoint, with no port-forward (panel 11).
""")

# =============================================================================== 3
panel_header(3, "Meet the Layers", "that each layer can only answer *its own* question: which machines "
             "(Kubernetes), what model (PyTorch), which workers (Ray).")
md("#### 📖 Read the code\nThree questions, three layers. Kubernetes reports *allocatable* device counts; it has never heard of a tensor.")
py('style.code("panels/03_meet_the_layers/who_owns_what.py", start=r"^# --- Kubernetes", lines=40)')
md("#### ▶️ Try it")
py('out = sh("panels/03_meet_the_layers/who_owns_what.py")')
md("""
#### 🔍 What just happened
* **Kubernetes** (emulated EKS node groups) knows only resource counts: `p5.48xlarge` → `nvidia.com/gpu: 8`,
  `trn2.48xlarge` → `aws.amazon.com/neuron: 16`, plus EFA interfaces. These come from the real EC2 instance catalog.
* **PyTorch** knows only the model. It's the comic's decoder, scaled down: embedding → N transformer blocks → LM head.
* **Ray** knows only its workers. The laptop's 3 Ray nodes stand in for the pods Kubernetes would hand it.

Nobody is "in charge". Each layer does one job and hands the rest to the layer next to it.
""")

# =============================================================================== 4
panel_header(4, "Kubernetes Sets the Table", "the control plane vs worker split, the well-known ports, and "
             "why a training pod can never land on the control plane.")
md("""
#### 📖 Read the code
A worker pod declares what it needs. The scheduler puts it on a node that has those resources,
and **control-plane nodes are tainted**, so it never lands there.
""")
py('style.code("panels/04_kubernetes_sets_the_table/worker_pod.yaml", lines=30)')
py('style.code("panels/04_kubernetes_sets_the_table/inspect_control_plane.sh", start=r"readyz", lines=20)')
md("#### ▶️ Try it")
py("""
if laptop.k8s_reachable():
    sh("panels/04_kubernetes_sets_the_table/inspect_control_plane.sh")
else:
    print("No Kubernetes API on this laptop (KWOK is opt-in): skipped.")
    print("The ports the comic lists are the upstream defaults:")
    for c, p in [("kube-apiserver", "6443"), ("etcd", "2379/2380"), ("kube-scheduler", "10259"),
                 ("kube-controller-manager", "10257"), ("kubelet", "10250")]:
        print(f"   {c:24s} :{p}")
""")
real_aws("""
`./panels/04_kubernetes_sets_the_table/inspect_control_plane.sh` against any cluster you're allowed to read.
It only runs `GET /readyz?verbose` and a **server-side dry-run** of `worker_pod.yaml`, so nothing gets created.
On EKS you'll see the API server endpoint, but no control-plane *nodes*. Why is panel 5.
""")

# =============================================================================== 5
panel_header(5, "On AWS, EKS Runs the Brain", "that the EKS control plane is just an endpoint in your "
             "account: only the worker EC2 instances are yours.")
md("""
#### 📖 Read the code
Ask AWS what the cluster is (an endpoint and a version) and which EC2 instances belong to it
(only workers). Then look at the cluster declaration: it has **node groups and no control-plane section**.
""")
py('style.code("panels/05_eks_runs_the_brain/eks_cluster.yaml", start=r"^managedNodeGroups|^nodeGroups", lines=30)')
md("#### ▶️ Try it, against the emulated AWS account")
py('out = sh("panels/05_eks_runs_the_brain/eks_brain.sh")')
md("You can ask the same AWS APIs from this kernel. `boto3` is already pointed at the emulator:")
py("""
ec2 = boto3.client("ec2")
types = ec2.describe_instance_types(InstanceTypes=["p5.48xlarge", "trn2.48xlarge"])["InstanceTypes"]
for t in types:
    acc = t.get("GpuInfo", {}).get("Gpus") or t.get("NeuronInfo", {}).get("NeuronDevices") or [{}]
    print(f"{t['InstanceType']:14s} vCPU={t['VCpuInfo']['DefaultVCpus']:3d} "
          f"accelerators={acc[0].get('Count')} x {acc[0].get('Name')} "
          f"EFA={t['NetworkInfo'].get('EfaInfo', {}).get('MaximumEfaInterfaces')}")
""")
md("""
#### 🔍 What just happened
* `describe-cluster` returned an **endpoint**, not a machine. The API servers and etcd are spread across ≥3 AZs in an AWS-owned account.
* `describe-instances` in *your* account lists only worker instances (`m7i`, `p5`, `trn2`). There's no host to SSH into for etcd.
* `eks_cluster.yaml` declares node groups only. That's the "you own the workers, AWS owns the brain" line from the panel.

> 🧪 **Emulator note, so you don't over-trust this cell.** The *instance facts* (192 vCPU, 8 × H100, 16 × Trainium2,
> EFA counts) are real AWS data and match the EC2 docs. The *cluster* is a record: moto marks it `ACTIVE` instantly,
> there's no Kubernetes API behind the endpoint, and **its node groups launch no instances**. The worker instances
> listed above were created by `comic.laptop` to mirror what a real managed node group does. On real EKS the same
> commands show instances launched by each node group's Auto Scaling group. See [EMULATOR.md](EMULATOR.md).
""")
real_aws("""
```bash
COMIC_LAPTOP=0 ./panels/05_eks_runs_the_brain/eks_brain.sh        # read-only describe calls
eksctl create cluster -f panels/05_eks_runs_the_brain/eks_cluster.yaml --dry-run
```
""")

# =============================================================================== 6
panel_header(6, "PyTorch Wants to Do Science", "how FSDP shards a model across ranks, and why one lost "
             "rank hangs every other rank in plain torch.distributed.")
md("""
#### 📖 Read the code
The science is small: shard each transformer block, then the whole model. The plumbing is everything around
it: `init_process_group`, a device mesh, and ranks that must all show up for every collective.
""")
py('style.code("panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py", start=r"backend = ", lines=22)')
md("#### ▶️ Try it: 4 ranks, FSDP2 over gloo")
py("""
out = sh(TORCHRUN + ["--nproc-per-node", "4", "--master-port", "29510", "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py"],
         keep=[r"^\\[rank"])
""")
md("""
#### ▶️ Now lose one rank
Rank 3 goes silent at step 3, like a node that died mid all-reduce. Watch the other three.

> ✅ **This cell is supposed to show a failure.** `RuntimeError`, `collective failed` and `FAILED` below are the
> lesson of the panel, not a bug. The cell only raises if the failure *doesn't* happen the way the comic says.
""")
py("""
out = sh(TORCHRUN + ["--nproc-per-node", "4", "--master-port", "29511", "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py",
                     "--kill-rank", "3", "--timeout-s", "15"],
         keep=[r"^\\[rank", r"FAILED$"], check=False)
survivors = out.count("collective failed")
assert survivors == 3, f"expected 3 blocked survivors, got {survivors}"
print(f"\\n✅ As expected: {survivors} healthy ranks sat blocked in the collective for 15s, then the whole job died.")
""")
md("""
#### 🔍 What just happened
* Each rank held **~¼ of the parameters** (`local shard=…`). That's FSDP: parameters, gradients and optimizer state are sharded.
* When one rank stopped answering, the all-reduce **could not complete**. The three healthy ranks waited out the
  process-group timeout and then crashed. Plain `torch.distributed` has no notion of "replace the dead worker and resume".
""")
real_aws("""
The same file runs unchanged with `nccl` on GPU nodes (`torchrun --nnodes N --nproc-per-node 8 ...`). The failure
mode is identical, except that on real hardware the default NCCL timeout is minutes, not 15 seconds.
""")

# =============================================================================== 7
panel_header(7, "Ray Steps In", "how Ray Train's TorchTrainer runs the same FSDP loop, checkpoints to S3, "
             "and survives a worker crash with `FailureConfig`.")
md("""
#### 📖 Read the code
The training function is almost the panel 6 loop. What changes: **Ray** has already called `init_process_group`, and
`ray.train.report(..., checkpoint=...)` saves a checkpoint. The trainer config says how many workers to run,
how many failures to absorb, and where checkpoints go (`s3://comic-ray-ckpt/...`, which is the emulator here).
""")
py('style.code("panels/07_ray_steps_in/ray_train_fsdp.py", start=r"def train_func", lines=30, note="the science")')
py('style.code("panels/07_ray_steps_in/ray_train_fsdp.py", start=r"trainer = TorchTrainer", lines=18, note="the plumbing Ray owns")')
md("""
#### ▶️ Try it: 4 workers, 150 steps, worker 1 killed at step 60
> ✅ **The crash is deliberate.** `worker 1 died` and `A worker health check failed` are injected. What matters is
> the next line, `RESUMED from checkpoint`.
""")
py(r"""
out = sh(["panels/07_ray_steps_in/ray_train_fsdp.py", "--kill-worker", "1", "--kill-at-step", "60"],
         keep=[r"\[ray-train\] (step|worker|RESUMED|DONE|checkpoint URI)", r"health check failed"], check=False)
assert "RESUMED from checkpoint" in out and "URI for Ray Serve: s3://" in out, "expected a crash + resume"
CKPT = out.split("URI for Ray Serve: ")[1].split()[0]
print("\n✅ crashed, recovered, finished. Checkpoint for panel 9:", CKPT)
""")
md("The checkpoints really are in (emulated) S3:")
py("""
s3 = boto3.client("s3")
CKPT = globals().get("CKPT") or latest_checkpoint()
bucket, prefix = CKPT[5:].split("/", 1)
run_prefix = prefix.rsplit("/", 1)[0] + "/"
objs = s3.list_objects_v2(Bucket=bucket, Prefix=run_prefix)["Contents"]
for o in sorted(objs, key=lambda o: o["Key"]):
    if o["Key"].endswith("state.pt"):
        print(f"s3://{bucket}/{o['Key']}  ({o['Size']/1e6:.1f} MB)")
""")
md("""
> 🧪 **Emulator note:** S3 here is the real S3 API (moto), so the upload and download code is what runs on AWS.
> But **IAM isn't enforced**: on EKS the Ray pods also need an IRSA or Pod Identity role allowed to read and write this bucket.

#### 🔍 What just happened
1. `TorchTrainer` started **4 Ray Train workers** (Ray actors) and formed the torch process group for them.
2. Every 25 steps, rank 0 reported a checkpoint and Ray uploaded it to S3.
3. At step 60, worker 1 died. Ray's health check caught it, tore down the group, **started a new group**,
   and the training function resumed from the latest checkpoint (`RESUMED from checkpoint at step …`).
4. Nobody got paged. Compare that with panel 6, where the job just died.
""")
real_aws("""
`panels/07_ray_steps_in/raycluster.yaml` (KubeRay on EKS GPU nodes) and `rayjob.yaml` (cluster per job). Both are
validated against the KubeRay v1.4.0 CRD schema. Then:
```bash
ray job submit --address http://127.0.0.1:8265 --working-dir . -- \\
  python panels/07_ray_steps_in/ray_train_fsdp.py --use-gpu --num-workers 16 --storage-path s3://<your-bucket>/ray-results
```
Use IRSA or EKS Pod Identity for S3 access. The code doesn't change.
""")

# =============================================================================== 8
panel_header(8, "Ray's Two Tools: Tasks & Actors", "when to use a stateless task (`@ray.remote def`) and when "
             "a stateful actor (`@ray.remote class`), and what a dead actor loses.")
py('style.code("panels/08_tasks_and_actors/tasks_and_actors.py", start=r"^@ray.remote", lines=26)')
md("#### ▶️ Try it")
py('out = sh("panels/08_tasks_and_actors/tasks_and_actors.py")')
md("""
#### 🔍 What just happened
* **Tasks** tokenized 4 ticket shards on pooled worker processes. Nothing carried over between calls, so a failed task just reruns.
* **Actors** kept `steps` and their shard across calls. That memory is why a Ray Train worker *is* an actor.
* After the kill and restart, `train wk 1` **started over** (`steps: 1`). State dies with the actor, which is exactly why
  panel 7 checkpoints.
""")

# =============================================================================== 9
panel_header(9, "Ray Serve Takes It Live", "how a Serve Deployment loads the panel 7 checkpoint from S3 into "
             "long-lived replicas (actors) and autoscales them under load.")
py('style.code("panels/09_ray_serve_takes_it_live/serve_chat.py", start=r"@serve.deployment", lines=35)')
md("#### ▶️ Try it: serve the checkpoint panel 7 just wrote")
py(r"""
CKPT = globals().get("CKPT") or latest_checkpoint()
assert CKPT, "no checkpoint yet: run panel 7 first"
os.environ["MODEL_URI"] = CKPT
out = sh("panels/09_ray_serve_takes_it_live/serve_chat.py", keep=[r"^\[serve\]", r"^SUCCESS"])
""")
md("""
#### 🔍 What just happened
* Each replica loaded the checkpoint **once**, straight from S3, in its constructor.
* The first `/chat` went through the HTTP proxy to one replica. Our tiny model answers in support-desk tone
  (it was trained on 150 steps of support snippets, so expect some typos).
* Under concurrent load, the autoscaler added replicas, and the answers came back from **several replica IDs**.
  There was no redeploy.
* Same primitive as training: a replica is an actor holding a model, and a Train worker is an actor holding gradients.
""")
real_aws("""
On EKS, put the same app in a `RayService` (see panel 10's `rayservice.yaml`) and give each replica
`ray_actor_options={"num_gpus": 1}` (or `{"resources": {"neuron_cores": 2}}` on Trainium).
""")

# =============================================================================== 10
panel_header(10, "The Engine Inside the Replica", "where vLLM and SGLang sit: *inside* a Serve replica, "
             "owning the token hot path, while Ray Serve still owns routing and scaling.")
md("""
#### 📖 Read the code
`ray.serve.llm` takes an `LLMConfig`: which model, which engine, engine knobs (prefix caching!), and the same
autoscaling block as panel 9. `rayservice.yaml` carries **the same config** for KubeRay.
""")
py('style.code("panels/10_engine_inside_the_replica/serve_llm_engine.py", start=r"def llm_config_dict", lines=30)')
md("""
#### ▶️ Try it: config check
vLLM and SGLang ship Linux and CUDA wheels only, and since Ray 2.60 `ray.serve.llm` won't even import without one
of them. On this laptop we check the config **as data**: that the script and `rayservice.yaml` agree.
""")
py('out = sh(["panels/10_engine_inside_the_replica/serve_llm_engine.py", "--engine", "vllm", "--check"])')
md("""
#### 🔍 What just happened
The check confirmed that `serveConfigV2` in `rayservice.yaml` imports `ray.serve.llm:build_openai_app` and carries
exactly the script's `model_loading_config`, `engine_kwargs` (with `enable_prefix_caching: true`) and
`deployment_config`. So you deploy the same thing you tested.
""")
real_aws("""
On a GPU node with the Ray Serve LLM image:
```bash
python panels/10_engine_inside_the_replica/serve_llm_engine.py --engine vllm     # or --engine sglang
kubectl apply -f panels/10_engine_inside_the_replica/rayservice.yaml             # KubeRay on EKS
```
""")

# =============================================================================== 11
panel_header(11, "Or Let HyperPod Run Ray", "that the job you submit to SageMaker HyperPod is the same "
             "`ray job submit` (only `--address` changes), and what HyperPod adds on top.")
py('style.code("panels/11_or_let_hyperpod_run_ray/submit.sh", start=r"^case", lines=45)')
md("#### ▶️ Try it: emulated HyperPod API + the same submit + hang-detection registration")
py(r"""
out = sh("panels/11_or_let_hyperpod_run_ray/submit.sh",
         keep=[r"^>>", r"^   ", r"\[hyperpod\]", r"^SUCCESS"])
""")
md("""
#### 🔍 What just happened
* The emulated SageMaker API described `hp-ray`: an EKS-orchestrated HyperPod cluster with 2 × `ml.trn1.32xlarge`.
* The job went in with `ray job submit`, the **same command** as panels 2 and 7. Only `--address` differs between
  `local`, `diy` (KubeRay plus a port-forward) and `hyperpod`.
* The job tried to register HyperPod **hang-detection** rules. On the laptop there's no HyperPod monitoring agent,
  so it logged a warning and carried on. On HyperPod the agent picks the rules up and surfaces hangs in CloudWatch
  and the Ray Train Grafana dashboard.
* 🧪 The HyperPod cluster is an **API record only**. It's `InService` instantly, with no nodes, Ray or monitoring agent
  behind it, and moto omits `Orchestrator`/`NodeRecovery`. The job itself ran on the laptop Ray. So this panel proves
  the *command* is unchanged, not HyperPod's managed features.
* With `PIP_IN_RUNTIME_ENV=1` (the default outside this notebook), dependencies come via `runtime_env` → **no image rebuild**.
""")
real_aws("""
```bash
pip install toolkit-for-ray-on-sagemaker-ai
TARGET=hyperpod HYPERPOD_CLUSTER=<name> ./panels/11_or_let_hyperpod_run_ray/submit.sh
```
""")

# =============================================================================== 12
panel_header(12, "The Muscle Underneath", "how one PyTorch loop picks `cuda/nccl`, `neuron` or `cpu/gloo`, "
             "and how Ray pins Trainium cores per worker with `NEURON_RT_VISIBLE_CORES`.")
py('style.code("panels/12_the_muscle_underneath/device_agnostic_train.py", start=r"^def pick_device", lines=16)')
md("#### ▶️ Try it: same loop, whatever silicon is here")
py("""
out = sh(TORCHRUN + ["--nproc-per-node", "2", "--master-port", "29512",
         "panels/12_the_muscle_underneath/device_agnostic_train.py"])
""")
md("""
#### ▶️ Ray on (emulated) Trainium
Ask Ray Train for `neuron_cores` and it lands workers on the `trn-worker-0` node, giving each one **its own cores**:
""")
py('style.code("panels/12_the_muscle_underneath/ray_on_trainium.py", start=r"    result = TorchTrainer\(", lines=10)')
py(r"""
out = sh("panels/12_the_muscle_underneath/ray_on_trainium.py", keep=[r"^\[ray\]", r"\[trainium\]", r"^SUCCESS"])
""")
md("""
#### 🔍 What just happened
* `device_agnostic_train.py` asked torch for the default collective backend for whatever device it found. Here that's
  `gloo` on CPU (Apple's MPS has no collective backend). On a p5 it's `nccl`, and on a trn node it's `neuron`.
* Ray scheduled 2 workers × 2 `neuron_cores` and set `NEURON_RT_VISIBLE_CORES=0,1` and `2,3`, which is what the
  Neuron runtime reads to pick cores. Kubernetes counts devices (`aws.amazon.com/neuron`); Ray counts cores.
""")
md("""
> ⚠️ **Not run on Trainium hardware.** With `torch-neuronx` installed, `ray_on_trainium.py` switches to
> `TorchXLAConfig` and the XLA device, following the Ray and Neuron docs, but that path has not run on a trn
> instance in this repo. `raycluster_trainium.yaml` is CRD-schema-valid but not yet applied.
""")
real_aws("""
`panels/12_the_muscle_underneath/raycluster_trainium.yaml` (trn2.48xlarge workers requesting `aws.amazon.com/neuron: 16`
and `vpc.amazonaws.com/efa: 16`), then:
```bash
ray job submit --address http://127.0.0.1:8265 --working-dir . -- \\
  python panels/12_the_muscle_underneath/ray_on_trainium.py --num-workers 64 --cores-per-worker 2
```
""")

# =============================================================================== 13
panel_header(13, "The Whole Stack, Together", "the full loop bottom to top, ending with the Prometheus metrics "
             "that Grafana or the HyperPod dashboards read.")
md("""
#### ▶️ Try it: train (with a crash) → S3 → serve → scrape metrics
> ✅ The `worker 1 died` line is the injected crash again. This run takes ~80 s.
""")
py('out = sh("panels/13_the_whole_stack/run_whole_stack.sh")')
md("The Ray head exports Prometheus metrics on `:8080`. That's what a `PodMonitor` (`panels/13_the_whole_stack/podmonitor.yaml`) scrapes on EKS:")
py("""
import urllib.request
metrics = urllib.request.urlopen("http://127.0.0.1:8080/metrics").read().decode()
for fam in ["ray_node_cpu_utilization", "ray_serve_deployment_request_counter_total",
            "ray_serve_deployment_replica_healthy", "ray_serve_deployment_processing_latency_ms_count"]:
    lines = [l for l in metrics.splitlines() if l.startswith(fam)]
    print(f"{fam:52s} {len(lines):3d} series   e.g. {lines[0][:90] if lines else '-'}")
print("\\nRay dashboard:", info["ray_dashboard"])
""")
md("""
#### ✅ Every manifest, checked
The manifests can't be applied without a cluster, but they *can* be checked strictly against the KubeRay v1.4.0
and Prometheus-operator CRD schemas, where unknown fields fail:
""")
py('out = sh("tools/validate_manifests.py")')

# =============================================================================== wrap up
md("""
---
## What you ran, and what it means

| | Ran here, for real | Emulated | Not run here |
|---|---|---|---|
| PyTorch FSDP2 / DDP, collectives | ✅ (gloo) | | nccl / neuron |
| Ray Core, Train (crash + resume), Serve (autoscaling) | ✅ 3-node Ray | GPU / NeuronCore counts | |
| S3 checkpoints | ✅ real S3 API | moto | |
| EKS, EC2, HyperPod | | ✅ moto APIs (describe) | real control plane, kubelets |
| Kubernetes API (panels 1, 4) | opt-in KWOK | | |
| vLLM / SGLang engines (panel 10) | config only | | ✅ needs a Linux GPU node |
| Trainium XLA path (panel 12) | | | ✅ needs a trn instance |

Next: run the same panels against a real cluster (each panel's *On real AWS* box), or open a new
issue on the project board to have the coding agent build the next use case.
""")
md("## Tear down\nStops Ray and the emulator, but only if this notebook started them. The emulator is in-memory, so this resets the \"AWS account\".")
py("""
if STARTED_HERE:
    laptop.down()
    print("laptop stack stopped")
else:
    print("laptop stack was already running before this notebook; leaving it up (python -m comic.laptop down)")
""")


# =============================================================================== build
def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "comic-ray", "display_name": "Python 3.12 (comic-ray .venv)", "language": "python"},
        "language_info": {"name": "python"},
        "title": "Who Really Runs Your Training Job?",
    }
    return nb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="run every cell on the laptop stack and save outputs")
    ap.add_argument("--timeout", type=int, default=1200, help="per-cell timeout, seconds")
    args = ap.parse_args()
    nb = build()
    nbf.validate(nb)
    if args.execute:
        from nbclient import NotebookClient
        t0 = time.time()
        NotebookClient(nb, timeout=args.timeout, kernel_name="comic-ray",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        print(f"executed {sum(c.cell_type == 'code' for c in nb.cells)} code cells in {time.time() - t0:.0f}s")
    nbf.write(nb, NB)
    print(f"wrote {NB.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
