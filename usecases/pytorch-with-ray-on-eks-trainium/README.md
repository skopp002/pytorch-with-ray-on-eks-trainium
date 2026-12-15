# Who Really Runs Your Training Job? — PyTorch + Ray on EKS, HyperPod and Trainium

Runnable companion to [**Who Really Runs Your Training Job?**](https://medium.com/@sunitakoppar/who-really-runs-your-training-job-cfd9d124a43f),
a 13-panel tour of the distributed-training stack on AWS: Kubernetes allocates, PyTorch computes, Ray coordinates,
and the accelerators do the math. Every panel is backed by a script that runs on a real Amazon EKS cluster with
AWS Trainium2 and, optionally, NVIDIA GPU nodes.

![Panel 13: the whole stack](comic/art/panel-13.png)

One storyline runs through it: fine-tune a small customer-support decoder with **Ray Train** (surviving an injected
worker crash), checkpoint it to **S3**, serve it with **Ray Serve** (autoscaling under load), and ask
**Kubernetes/EKS**, **SageMaker HyperPod**, **PyTorch** and the **GPU/Trainium** layer what each one owns.

The series has three parts, one notebook each. They share one EKS cluster in **your AWS account** (billable): each
part creates it, or reuses it if it's already up, and ends with *Tear down*.

| Part | Notebook | Panels | Status |
|---|---|---|---|
| 1 · Training | [`part-1-training.ipynb`](part-1-training.ipynb) | 1–8, 11, 12: Kubernetes/EKS, PyTorch, Ray Train, HyperPod, GPU/Trainium | Trainium path ran on AWS (2026-12-08, -14, -15); GPU panels not yet |
| 2 · Inference | [`part-2-inference.ipynb`](part-2-inference.ipynb) | 9, 10, 13: Ray Serve (on the trn2 NeuronCores by default, GPUs optional), vLLM/SGLang, the whole stack | Serve on Trainium and panel 13 ran on AWS (2026-12-15) |
| 3 · Neuron Explorer | [`part-3-neuron-explorer.ipynb`](part-3-neuron-explorer.ipynb) | profiles panel 12's training step and panel 10's model on vLLM-Neuron (inference), both in one viewer | training capture + viewer ran on trn2 (2026-12-15); vLLM-Neuron inference capture: not yet |

Your laptop only drives AWS (`eksctl`, `kubectl`, `helm`, `ray job submit` through port-forwards). Training runs on
the EKS nodes, with a private kubeconfig (`.state/aws/kubeconfig`): your `~/.kube/config` is never touched.

## Setup
```bash
uv venv -p 3.12 venv && uv pip install -p venv/bin/python pip -r requirements.txt
venv/bin/python -m ipykernel install --user --name comic-ray --display-name "Python 3.12 (comic-ray venv)"
venv/bin/python -m pytest -q      # offline, ~30 s: manifests vs CRD/eksctl schemas, preflight on recorded EC2 data
```
Open the notebook with the **"Python 3.12 (comic-ray venv)"** kernel (the first cell stops with "Wrong kernel"
otherwise), or run `uv pip install -p venv/bin/python jupyterlab && venv/bin/jupyter lab`.

You also need eksctl **≥ 0.230** (Kubernetes 1.36), kubectl, helm, AWS CLI v2, a profile that can create
EKS/EC2/IAM/S3 with a login that lasts 2–3 h, and a Trn **Spot** quota of ≥ 12 vCPU. Keep the laptop awake
(`caffeinate -dims &`): port-forwards and job logs are live connections.

## Running it

**Cost.** The default (`SIZE="small"`, Trainium-only) is one trn2.3xlarge Spot node plus an m7i.2xlarge system
node: ≈ $1.80/h in `ap-southeast-4`, about 1–1.5 h from Create to Tear down. `SIZE="comic"` (2 × p5.48xlarge +
2 × trn2.48xlarge) costs hundreds of dollars per hour. Preflight prints live prices before anything is created.

1. **Settings cell.** The defaults work as is; change `PROFILE` if you don't use the `default` AWS profile:
   ```python
   PROFILE          = "default"
   REGION           = "ap-southeast-4"     # trn2.3xlarge Spot, no GPUs
   NODE_AZ          = "ap-southeast-4c"    # the only AZ there with trn2.3xlarge
   ENABLE_GPU       = False                # GPU panels print a skip note
   CREATE_CLUSTER   = True                 # Run All creates the cluster (False: stop after preflight)
   TEARDOWN_AT_END  = False                # the cluster stays up for the next part
   ```
2. **Run All. Billing starts at *Create*.** To check first, set `CREATE_CLUSTER = False`: Run All then stops at
   *Create*, after the read-only **preflight**: the `account` line (the account you'll bill), the Neuron AMI line,
   every `quota : OK`, the Spot placement score and the hourly total. **Don't create if the Spot score is below 4**:
   pick another `REGION`/`NODE_AZ`.
3. *Create* takes ~25–35 min (a minute if the cluster is already up) and ends with `cluster ready in N min`.
4. The panels run one by one (expected output is under each panel; see the table below).
5. **Tear down** is off by default (`TEARDOWN_AT_END = False`): the cluster keeps running and billing so the next
   part reuses it. In the last part you run, set `TEARDOWN_AT_END = True` (or run `aws.teardown(S)`); it must end with
   `leftovers: EKS=none  EC2=none  CloudFormation=none  S3=none`. If the kernel died, run only the
   Settings cells, then Tear down.

Steps 1–5 are the same in Parts 1 and 2 (open Part 1 first). Part 3 reads the cluster from `.state/aws/` and needs
only `PROFILE`.

**GPU panels** need `ENABLE_GPU = True` and a region/AZ where preflight shows both `g5.12xlarge` and `trn2.3xlarge`
with Spot scores ≥ 4 (or `SPOT = False`). No AZ had both on 2026-12-08, so they're untested: expect first-run fixes.

## What a run looks like

Screenshots from the Trainium-only run on 2026-12-15 (`ap-southeast-4c`, one trn2.3xlarge Spot node). The Ray
dashboard is the `ray-trn` cluster's, forwarded to http://127.0.0.1:8266; Neuron Explorer is Part 3's viewer on
http://127.0.0.1:3001.

**Ray dashboard → Overview.** Part 1's jobs on the Trainium RayCluster: panel 2's `hello_cluster.py`, panel 8's tasks
and actors, and panel 12's Ray Train run. *Resource Status* shows the four logical NeuronCores Ray schedules
(`0.0/4.0 neuron_cores` once the jobs are done). *Recent failures* lists worker pods that were replaced earlier in
the day (pods recreated after a spec change, or freed for Part 3): Ray records every node it lost, so a few are normal.

![Ray dashboard overview: recent jobs, neuron_cores, node status](screenshots/Trn-Ray-Succeededjobs.png)

**Ray dashboard → Jobs.** Each panel is one `ray job submit` from the laptop: entrypoint, status and duration. Panel 12
(4 Ray Train workers × 1 NeuronCore, FSDP2 over the `neuron` backend) took 51 s. On a cold node the first steps also compile
the NEFFs, so the first run takes longer.

![Ray dashboard jobs: panels 2, 8 and 12 succeeded](screenshots/Trn-Ray-Jobs.png)

**Neuron Explorer → System Timeline** (*train-step*, Part 3). Rank 0's profiled steps from panel 12: framework
(`torch.profiler`) events on the host above, the device timeline of the same steps below. The gaps between events are
time the NeuronCore waited on the host.

![Neuron Explorer system timeline of panel 12's training step](screenshots/NeuronExplorer-train-step.png)

**Neuron Explorer → Device Timeline.** One NEFF execution on NeuronCores 0 and 1: DMA queues, Sync, and the Tensor,
TensorMatrix, Vector, Scalar and GpSimd engine rows. Hover an instruction for its opcode, operands and duration (here a
796 ns `MATMUL`). With the tiny decoder most of the timeline is idle: a few MB of weights don't fill a chip built for
billions of parameters, which is what the *Summary* tab's MFU says too.

![Neuron Explorer device timeline: engine rows and a MATMUL instruction](screenshots/NeuronExplorer-2.png)

## The panels

| # | Panel (Part) | What the code shows | On AWS (Trainium-only run) |
|---|---|---|---|
| 1 | Racks Go In (1) | every node Ready with OS, kernel, runtime and kubelet | ✅ |
| 2 | The ML Engineer Logs In (1) | one `ray job submit` lands a task on every node, no SSH | ✅ on `ray-trn` (2026-12-15) |
| 3 | Meet the Layers (1) | Kubernetes lists devices, PyTorch the model, Ray the workers | ✅ Trainium half |
| 4 | Kubernetes Sets the Table (1) | `/readyz`, API server on 443, no control-plane pods, a worker pod (dry-run) | ✅ |
| 5 | On AWS, EKS Runs the Brain (1) | the control plane is an endpoint; only worker EC2 is in your account | ✅ |
| 6 | PyTorch Wants to Do Science (1) | FSDP2 over torchrun: one lost rank hangs every survivor | GPU: not yet |
| 7 | Ray Steps In (1) | `TorchTrainer` + `FailureConfig`: crash at step 60, resume from the S3 checkpoint | GPU: not yet |
| 8 | Tasks & Actors (1) | stateless tasks vs stateful actors; a restarted actor starts over | ✅ on `ray-trn` (2026-12-15) |
| 9 | Ray Serve Takes It Live (2) | replicas (1 NeuronCore each) load panel 12's checkpoint on the trn2 node that trained it, or panel 7's on GPUs; autoscaling 1 → 3 | ✅ Trainium (2026-12-15) · GPU: not yet |
| 10 | The Engine Inside the Replica (2) | `ray.serve.llm` `LLMConfig` for vLLM / SGLang = `rayservice.yaml` | config check (offline) |
| 11 | Or Let HyperPod Run Ray (1) | the same `ray job submit`, only `--address` changes | GPU: not yet |
| 12 | The Muscle Underneath (1) | one loop picks `cuda/nccl`, `neuron` or `cpu/gloo`; 4 Ray workers × 1 NeuronCore; saves the model for panel 9 | ✅ Trainium, model save too (2026-12-15) |
| 13 | The Whole Stack, Together (2) | train (crash) → S3 → serve → Prometheus metrics | ✅ Trainium metrics |

Offline (`pytest`), every change is checked against the KubeRay v1.4.0 and prometheus-operator CRD schemas, the
eksctl schema, and EC2/EKS answers recorded from a real account (`tests/data/aws_facts.json`, re-record with
`tools/record_aws_facts.py`). Not run on hardware yet: the GPU panels, the vLLM/SGLang engines on GPUs, and
Part 3's vLLM-Neuron inference capture.

## If something fails

| Symptom | Do |
|---|---|
| `Wrong kernel: … has no ['torch', 'ray']` | select "Python 3.12 (comic-ray venv)" |
| `profile 'default' can't authenticate` | `aws sso login --profile <profile>`, or set `PROFILE` to the profile you use |
| *Create* times out; the ASG shows `UnfulfillableCapacity` | no Spot capacity there: tear down, pick a region/AZ with score ≥ 4 |
| `devices never showed up`; the Neuron device plugin says `neuron driver is not running` | the node has a non-Neuron AMI: re-run preflight (it pins the Neuron AMI) and recreate `trn-workers` |
| `ray-trn` worker stuck in `Init:0/1` (`ray: command not found`) | re-run *Create*: it turns off KubeRay's injected GCS check (the Neuron image has no Ray) |
| `Failed to connect to Ray at … 127.0.0.1:8265` on a Trainium-only run | the job went to the GPU cluster's port: use `address=TRN_ADDR` |
| Laptop slept mid-run | re-run the port-forward cell, then the panel (the cluster keeps billing) |
| `job did not succeed` | the error shows the job's last 30 lines; for more, the Ray dashboard's **Logs** tab has every node's `raylet`, `gcs_server` and worker logs |
| `nothing answers on http://127.0.0.1:8266` | the port-forward died and this kernel never started one: re-run the port-forward cell (`aws.job` restarts one it started) |
| `ACCESS_DENIED during HeadBucket` at the start of a Ray Train job | a transient credentials failure in the pod (it fell back to the node role): re-run the cell |
| Neuron Explorer page is gone | `explorer.restore_viewer(S)` in Part 3: a new viewer with every capture kept in `.state/aws/profiles/` |

The Ray dashboard's **Logs** tab (http://127.0.0.1:8266 for `ray-trn`) lists each node's log files: `raylet.out`,
`gcs_server.out`, and every worker's stdout/stderr. *Download log file* gets the whole file when the viewer truncates it.

![Ray dashboard Logs tab: gcs_server.out on the head node](screenshots/Trn-Ray-Logs.png)

From a terminal, with the notebook's kubeconfig:
```bash
export KUBECONFIG=$PWD/.state/aws/kubeconfig AWS_PROFILE=default AWS_REGION=ap-southeast-4
kubectl get nodes -L role,node.kubernetes.io/instance-type
kubectl get raycluster,pods -o wide
```

## Gotchas found while making it run
- On trn2.3xlarge, eksctl picks the standard AL2023 AMI (no Neuron driver) and its Neuron device plugin doesn't
  cover the type: the driver pins the Neuron AMI from SSM and installs the Neuron Helm chart instead.
- The Neuron DLC has no Ray: its pods `pip install ray` before `ray start`, and KubeRay's injected `wait-gcs-ready`
  init container is replaced by a busybox `wait-for-head`.
- The Ray CLI prefers `RAY_ADDRESS` over `--address`, so each job sets both. Ray ≥ 2.5x turns on token auth:
  local clients need `RAY_AUTH_MODE=token`.
- Ray's State API counts nodes before a server-side filter, so `list_nodes(filters=[("state", "=", "ALIVE")])` on a
  cluster with dead pods reports false "data truncation": filter in Python.
- Ray Train v2 returns `Result.metrics` only from reports that carry a checkpoint, and registers a checkpoint when the
  controller polls (every 2 s): a crash right after `report()` resumes from the one before.
- Ray 2.60 counts Serve requests as `ray_serve_deployment_request_counter_total`.
- On macOS, torchrun `--standalone` hangs on hostname resolution: use `--master-addr 127.0.0.1` and gloo on `lo0`.
- KubeRay doesn't roll running pods when a RayCluster's template changes (e.g. new pip packages): *Create* deletes
  the pods of a RayCluster that `kubectl apply` reports as `configured`, and KubeRay recreates them from the new spec.
- In eval mode without grad, `nn.MultiheadAttention` takes PyTorch's fast path, and Neuron's version of it rejects a
  causal mask tensor ("Arbitrary mask tensors not yet supported"). Training never hits it (train mode); Serve replicas
  turn it off (`torch.backends.mha.set_fastpath_enabled(False)`).
- Serve pickles a deployment defined in a script's `__main__` by value, and `torch.backends` is a `ModuleType`
  subclass cloudpickle can't pickle. Device setup lives in `comic/neuron_device.py`, shipped by reference.
- Serve replicas have no `LOCAL_RANK` and the Trainium pods tell Ray not to set `NEURON_RT_VISIBLE_CORES` (torch-neuronx
  picks cores by `LOCAL_RANK` under Ray Train), so each replica pins the core Ray reserved for it.
- Generation pads every step to one fixed length: Neuron compiles a graph per input shape, so one shape is one compile.

## Committing notebooks with their outputs

The notebooks are committed **with** outputs, so the repo shows a real run, but **redacted**: `tools/redact_notebook.py`
runs as a git clean filter (`.gitattributes`). What git stores has your account id replaced by AWS's documentation id
`111122223333`, IAM role/session and profile names, the EKS endpoint, EC2/VPC ids, access keys, e-mails and your home
directory masked, and the Settings cells reset to the defaults (`PROFILE = "default"`, `CREATE_CLUSTER = True`, `TEARDOWN_AT_END = False`). Your working copy
keeps the real values. Set it up once per clone:
```bash
tools/setup_git_redaction.sh                        # registers the filter; without it, git stores notebooks as they are
python3 tools/redact_notebook.py --check *.ipynb    # what would be redacted (line numbers only, never the values)
python3 tools/check_no_account_ids.py              # what's staged: your account id anywhere, any id in a notebook
```
The setup script also installs `check_no_account_ids.py` as a pre-commit hook, unless `core.hooksPath` points to a
managed hooks directory (it never replaces one): then run it by hand before committing.
`pytest` fails if a notebook in the git index isn't redacted. Images aren't filtered: the screenshots above were
cropped (no browser bar) and the EC2 instance id painted over before they were added; do the same for new ones. Rebuilding (`python tools/build_notebook.py`) keeps the
outputs of every cell whose code didn't change; `--outputs-from <run copy>` takes outputs from another file.

## Layout
```
part-1-training.ipynb, part-2-inference.ipynb   generated by tools/build_notebook.py (driver: comic/aws.py)
part-3-neuron-explorer.ipynb                    generated by tools/build_explorer_notebook.py (comic/explorer.py)
panels/NN_<panel>/                       each panel's scripts and manifests
comic/                                   shared code: AWS driver, tiny_decoder model, S3 storage, panel text + art
tests/                                   offline only; data/aws_facts.json holds the recorded EC2/EKS answers
tools/                                   notebook builders, redact_notebook.py (git filter), check_no_account_ids.py, manifest validator
screenshots/                             the README's screenshots (cropped, instance id masked)
```
Edit the builders, not the `.ipynb` files, then run `python tools/build_notebook.py`.

MIT-0 licensed ([LICENSE](LICENSE)). Built with Claude Opus 5.5 in Claude Code.
