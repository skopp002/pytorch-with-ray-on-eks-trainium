# Who Really Runs Your Training Job? — PyTorch + Ray on EKS, HyperPod and Trainium

Runnable companion to [**Who Really Runs Your Training Job?**](https://medium.com/@sunitakoppar/who-really-runs-your-training-job-cfd9d124a43f),
a 13-panel tour of the distributed-training stack on AWS: Kubernetes allocates, PyTorch computes, Ray coordinates,
and the accelerators do the math. Every panel is backed by a script that runs on a real Amazon EKS cluster with
AWS Trainium2 and, optionally, NVIDIA GPU nodes.

![Panel 13: the whole stack](comic/art/panel-13.png)

One storyline runs through it: fine-tune a small customer-support decoder with **Ray Train** (surviving an injected
worker crash), checkpoint it to **S3**, serve it with **Ray Serve** (autoscaling under load), and ask
**Kubernetes/EKS**, **SageMaker HyperPod**, **PyTorch** and the **GPU/Trainium** layer what each one owns.

| Notebook | What it does | Status |
|---|---|---|
| [`who-really-runs-your-training-job.ipynb`](who-really-runs-your-training-job.ipynb) | creates an EKS cluster in **your AWS account** (billable), runs the 13 panels on it, tears it down | Trainium path ran on AWS (2026-12-08); GPU panels not yet |
| [`neuron-explorer-supplement.ipynb`](neuron-explorer-supplement.ipynb) | on the same cluster: profiles panel 12's training step (and, opt-in, panel 10's model on vLLM-Neuron) in Neuron Explorer | not run on hardware yet |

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
   CREATE_CLUSTER   = False                # first pass stops before anything is created
   CONFIRM_ACCOUNT  = ""
   ```
2. **Run All.** It stops on purpose at *Create*. Check the read-only **preflight** above it: the Neuron AMI
   line, every `quota : OK`, the Spot placement score and the hourly total. **Don't create if the Spot score is
   below 4**: pick another `REGION`/`NODE_AZ`.
3. Set `CREATE_CLUSTER = True` and `CONFIRM_ACCOUNT = "<12-digit account id>"` (quoted, as preflight printed it),
   then re-run from Settings. **Billing starts here.** *Create* takes ~25–35 min and ends with `cluster ready in N min`.
4. The panels run one by one (expected output is under each panel; see the table below).
5. **Tear down** runs last (`TEARDOWN_AT_END = True`) and must end with
   `leftovers: EKS=none  EC2=none  CloudFormation=none  S3=none`. If the kernel died, run only the Settings cells,
   then Tear down.

**GPU panels** need `ENABLE_GPU = True` and a region/AZ where preflight shows both `g5.12xlarge` and `trn2.3xlarge`
with Spot scores ≥ 4 (or `SPOT = False`). No AZ had both on 2026-12-08, so they're untested: expect first-run fixes.

## The panels

| # | Panel | What the code shows | On AWS (2026-12-08) |
|---|---|---|---|
| 1 | Racks Go In | every node Ready with OS, kernel, runtime and kubelet | ✅ |
| 2 | The ML Engineer Logs In | one `ray job submit` lands a task on every node, no SSH | GPU: not yet |
| 3 | Meet the Layers | Kubernetes lists devices, PyTorch the model, Ray the workers | ✅ Trainium half |
| 4 | Kubernetes Sets the Table | `/readyz`, API server on 443, no control-plane pods, a worker pod (dry-run) | ✅ |
| 5 | On AWS, EKS Runs the Brain | the control plane is an endpoint; only worker EC2 is in your account | ✅ |
| 6 | PyTorch Wants to Do Science | FSDP2 over torchrun: one lost rank hangs every survivor | GPU: not yet |
| 7 | Ray Steps In | `TorchTrainer` + `FailureConfig`: crash at step 60, resume from the S3 checkpoint | GPU: not yet |
| 8 | Tasks & Actors | stateless tasks vs stateful actors; a restarted actor starts over | GPU: not yet |
| 9 | Ray Serve Takes It Live | replicas load panel 7's checkpoint; autoscaling 1 → 3 | GPU: not yet |
| 10 | The Engine Inside the Replica | `ray.serve.llm` `LLMConfig` for vLLM / SGLang = `rayservice.yaml` | config check (offline) |
| 11 | Or Let HyperPod Run Ray | the same `ray job submit`, only `--address` changes | GPU: not yet |
| 12 | The Muscle Underneath | one loop picks `cuda/nccl`, `neuron` or `cpu/gloo`; 4 Ray workers × 1 NeuronCore | ✅ Trainium |
| 13 | The Whole Stack, Together | train (crash) → S3 → serve → Prometheus metrics | ✅ Trainium metrics |

Offline (`pytest`), every change is checked against the KubeRay v1.4.0 and prometheus-operator CRD schemas, the
eksctl schema, and EC2/EKS answers recorded from a real account (`tests/data/aws_facts.json`, re-record with
`tools/record_aws_facts.py`). Not run on hardware yet: the GPU panels, the vLLM/SGLang engines, and the Neuron
Explorer supplement.

## If something fails

| Symptom | Do |
|---|---|
| `Wrong kernel: … has no ['torch', 'ray']` | select "Python 3.12 (comic-ray venv)" |
| `profile 'default' can't authenticate` | `aws sso login --profile <profile>`, or set `PROFILE` to the profile you use |
| `CONFIRM_ACCOUNT must be …` | quote the account id and re-run from Settings |
| *Create* times out; the ASG shows `UnfulfillableCapacity` | no Spot capacity there: tear down, pick a region/AZ with score ≥ 4 |
| `devices never showed up`; the Neuron device plugin says `neuron driver is not running` | the node has a non-Neuron AMI: re-run preflight (it pins the Neuron AMI) and recreate `trn-workers` |
| `ray-trn` worker stuck in `Init:0/1` (`ray: command not found`) | re-run *Create*: it turns off KubeRay's injected GCS check (the Neuron image has no Ray) |
| `Failed to connect to Ray at … 127.0.0.1:8265` on a Trainium-only run | the job went to the GPU cluster's port: use `address=TRN_ADDR` |
| Laptop slept mid-run | re-run the port-forward cell, then the panel (the cluster keeps billing) |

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

## Layout
```
who-really-runs-your-training-job.ipynb  generated by tools/build_notebook.py (driver: comic/aws.py)
neuron-explorer-supplement.ipynb        generated by tools/build_explorer_notebook.py (comic/explorer.py)
panels/NN_<panel>/                       each panel's scripts and manifests
comic/                                   shared code: AWS driver, tiny_decoder model, S3 storage, panel text + art
tests/                                   offline only; data/aws_facts.json holds the recorded EC2/EKS answers
tools/                                   notebook builders, manifest validator, record_aws_facts.py
```
Edit the builders, not the `.ipynb` files, then run `python tools/build_notebook.py`.

MIT-0 licensed ([LICENSE](LICENSE)). Built with Claude Opus 5.5 in Claude Code.
