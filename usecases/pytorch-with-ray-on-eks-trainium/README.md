# Who Really Runs Your Training Job? — PyTorch + Ray on EKS, HyperPod and Trainium

> **Disclaimer.** This use case was built with **Claude Opus 5.5** (in Claude Code), not by the repo's
> Ergo-powered board agent. The agent extends it through merge requests; see the [root README](../../README.md).

The comic *Ray-EKS-Sagemaker-Comic.pdf*, as a notebook you can run. Each of its 13 panels
is backed by a script, and **every script runs on this laptop**, against an emulated AWS
account and a local 3-node Ray cluster. You don't need an AWS account, a GPU or Docker.

One storyline runs through all of it. We fine-tune a small customer-support decoder with
**Ray Train** (surviving an injected worker crash), checkpoint it to **S3**, serve it with
**Ray Serve** (autoscaling under load), and ask **Kubernetes/EKS**, **SageMaker HyperPod**,
**PyTorch** and the **GPU/Trainium** layer what each one actually owns.

Two editions of the same notebook, both generated (edit the builders, not the `.ipynb`):

| Notebook | Runs on | Cost | Status |
|---|---|---|---|
| [`emulator-who-really-runs-your-training-job.ipynb`](emulator-who-really-runs-your-training-job.ipynb) | this laptop: AWS emulator + local 3-node Ray (`tools/build_notebook.py`) | none | executed end to end, outputs saved |
| [`who-really-runs-your-training-job.ipynb`](who-really-runs-your-training-job.ipynb) | **your AWS account**: real EKS, GPU (g5 / p5) and Trainium2 (trn2) nodes, S3 via IRSA, KubeRay (`tools/build_real_notebook.py`, `comic/realaws.py`) | billable; preflight prints live prices and Spot placement scores | **Trainium path ran on AWS** (2026-12-08, trn2.3xlarge Spot, ap-southeast-4c, ≈ $1.80/h): panels 1, 3, 4, 5, 12, 13. Defaults are Trainium-only; GPU panels skip with a note, **not yet run on AWS** |

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python pip -r requirements.txt
.venv/bin/python -m ipykernel install --sys-prefix --name comic-ray --display-name "Python 3.12 (comic-ray .venv)"
# open a notebook in VS Code and pick kernel "Python 3.12 (comic-ray .venv)" (or interpreter .venv/bin/python).
# The first cell stops with a clear message if the kernel is wrong. JupyterLab instead:
uv pip install -p .venv/bin/python jupyterlab && .venv/bin/jupyter lab
```
Laptop edition without the notebook:
```bash
./run_all_local.sh                                  # every panel, PASS/FAIL/SKIP + timings
.venv/bin/python -m pytest -q                       # same panels, each asserting the comic's claim (+ offline checks of the real edition)
.venv/bin/python -m pytest -q -m notebook           # execute the laptop notebook (~6 min)
.venv/bin/python -m comic.laptop down               # stop everything (the emulated account is in-memory)
```

### The real-AWS edition in one paragraph
**Trainium-only for now:** the defaults (`REGION="ap-southeast-4"`, `NODE_AZ="ap-southeast-4c"`, `ENABLE_GPU=False`, `SPOT=True`) build one trn2.3xlarge Spot node and the system node. The GPU panels (2, 6, 7, 8, 9, 11 and the CUDA halves of 3, 12, 13) print a skip note; they need a GPU node group in the same AZ as trn2 with Spot capacity, which no AZ had on 2026-12-08. Set `ENABLE_GPU=True` and a region/AZ where preflight shows both. Set `PROFILE` (and optionally `REGION`, `SIZE`). The read-only **preflight** checks your identity, which AZs offer each
instance type, your EC2 vCPU quotas, the EKS versions, and **live on-demand prices**. It then renders the eksctl
config and two RayClusters from EC2's own instance data. Nothing is created until you set `CREATE_CLUSTER = True` and
paste your account id into `CONFIRM_ACCOUNT`. Every panel then runs as a real `ray job submit` through a port-forward,
using a private kubeconfig (your `~/.kube/config` is never touched). The last section deletes everything and lists
leftovers. Images: the AWS Ray DLC `train-ml-cuda-v1.1.14` (Ray 2.58, Python 3.13) for GPU, and the Neuron DLC
`torch-neuronx:2.14.3.1-…-sdk2.34.0` for Trainium. The Neuron image has no Ray, so its pods `pip install ray==2.58.0`
before `ray start` (KubeRay `ray.io/overwrite-container-cmd`).

## Testing the real-AWS notebook end to end

How to run [`who-really-runs-your-training-job.ipynb`](who-really-runs-your-training-job.ipynb) against your account
and check that it works. It runs **from your laptop**: the laptop only drives AWS (`eksctl`, `kubectl`, `helm`,
`ray job submit` through port-forwards); training runs on the EKS nodes. Last verified 2026-12-08 on the Trainium-only
defaults: ≈ $1.80/h, about 1–1.5 h from Create to Tear down.

### 1. Offline checks first (no AWS, no cost)
```bash
.venv/bin/python -m pytest -q tests/test_realaws_offline.py   # manifests, eksctl schema, gates, Trainium layout, notebook sync
```
All must pass. They catch most configuration mistakes (quoting, AMI, init containers, Ray address) before anything bills.

### 2. Prerequisites (once)
| Need | Check |
|---|---|
| eksctl **≥ 0.230** (Kubernetes 1.36), kubectl, helm, aws CLI v2 | `eksctl version` (`brew upgrade eksctl`); preflight refuses older eksctl |
| An AWS profile that can create EKS/EC2/IAM/S3 | `aws sts get-caller-identity --profile <profile>` |
| A login that lasts the run (2–3 h) | `aws sso login --profile <profile>` right before you start |
| Trn **Spot** quota ≥ 12 vCPU in the region ("All Trn Spot Instance Requests") | preflight prints it |
| The laptop stays awake and online (port-forwards and job logs are live connections) | `caffeinate -dims &` on macOS |
| The use case's venv as the notebook kernel: **"Python 3.12 (comic-ray .venv)"** (`usecases/pytorch-with-ray-on-eks-trainium/.venv`), *not* the repo-root `.venv` | the first cell stops with "Wrong kernel" otherwise |

### 3. Settings cell
Keep the defaults and fill in two lines:
```python
PROFILE          = "<your-profile>"
REGION           = "ap-southeast-4"     # default: trn2.3xlarge Spot, no GPUs
ENABLE_GPU       = False                # default: GPU panels print a skip note
NODE_AZ          = "ap-southeast-4c"    # the only AZ there with trn2.3xlarge
SPOT             = True
CREATE_CLUSTER   = False                # first pass: stop before anything is created
CONFIRM_ACCOUNT  = ""
```

### 4. Run it
1. **Run All.** It stops on purpose at the *Create* cell. Check the **preflight** output above it:
   `ami : trn-workers -> ami-… (EKS-optimized AL2023 Neuron, k8s 1.36)`, every `quota : OK`,
   `spot : trn2.3xlarge placement score N/10 … (likely)` and the `≈ $… per hour` total.
   **Don't create if the Spot score is below 4**: the node will very likely never launch (sa-east-1 scored 1/10 and
   failed for 20 min). Pick another `REGION`/`NODE_AZ` instead.
2. Set `CREATE_CLUSTER = True` and `CONFIRM_ACCOUNT = "<12-digit account id>"` (a **quoted string**, exactly as
   preflight printed it), then re-run from the Settings cell down. **Billing starts here.**
3. *Create* takes ~25–35 min. It should end with `device plugins: aws.amazon.com/neuron advertised on trn-worker nodes`,
   `raycluster.ray.io/ray-trn condition met`, then `cluster ready in N min`.
4. The panels run one by one. What a passing Trainium-only run prints:

| Panel | Expect |
|---|---|
| 1 | every node `True` with Amazon Linux 2023, then `SUCCESS: handoff complete` |
| 2, 6, 7, 8, 9, 11 | `⏸ panel N skipped: needs the GPU node group` |
| 3 | `[Kubernetes] … accelerators={'aws.amazon.com/neuron': '1'}` and `[Ray] … neuron_cores=4` |
| 4 | `readyz check passed`, API server on port 443, no control-plane pods, `SUCCESS` |
| 5 | the EKS endpoint, and only `system` + `trn-workers` EC2 instances in your account |
| 10 | a local config check of the vLLM/SGLang `LLMConfig` (it doesn't use the cluster) |
| **12** | `[ray] cluster has neuron_cores=4; asking for 4 workers x 1 cores`, four `RayTrainWorker`s (world ranks 0–3), `[trainium] worker 1: NEURON_RT_VISIBLE_CORES=1 device=neuron:1 … loss=…`, `SUCCESS`, `Job '…' succeeded` (~1 min) |
| 13 | `ray-trn: ray_node_cpu_utilization=…, ray_tasks=…, ray_actors=…` |

5. **Tear down** (last section, runs by default with `TEARDOWN_AT_END = True`). It must end with
   `leftovers: EKS=none  EC2=none  CloudFormation=none  S3=none`. Anything else is still billing: re-run the cell.
   If the kernel died, open a fresh one, run only the Settings cells, then the Tear down cell.

### 5. If something fails
| Symptom | Cause | Do |
|---|---|---|
| `Wrong kernel: … has no ['torch', 'ray']` | the repo-root `.venv` (or another interpreter) is selected | pick "Python 3.12 (comic-ray .venv)" |
| `CONFIRM_ACCOUNT must be …` | empty, unquoted (a number), or the Settings cell wasn't re-run | quote it and re-run from Settings |
| `eksctl … too old` | eksctl < 0.230 | `brew upgrade eksctl` |
| *Create*: `exceeded max wait time for StackCreateComplete`; the ASG shows `UnfulfillableCapacity` | no Spot capacity for that type in that AZ | tear down; choose a region/AZ with a Spot score ≥ 4 |
| `devices never showed up: [('trn-worker', 'aws.amazon.com/neuron')]`; the `neuron-device-plugin` pod says `neuron driver is not running on the host` | the node runs a non-Neuron AMI | preflight must print the Neuron `ami` line; re-run it and recreate the `trn-workers` node group |
| `ray-trn` worker stuck in `Init:0/1`, init logs `ray: command not found` | KubeRay's injected GCS check (needs Ray in the Neuron image) | the driver turns injection off and adds `wait-for-head`; re-run *Create* (it reuses the cluster) |
| A panel says `Failed to connect to Ray at address: http://127.0.0.1:8265` on a Trainium-only run | a job went to the GPU cluster's port | `realaws.job(..., address=TRN_ADDR)` must be used; check `RAY_ADDRESS` |
| Laptop slept / VPN dropped mid-run | port-forwards and job log streams died; the cluster keeps billing | re-run the port-forward cell, then the panel; or tear down |

**Debugging from a terminal** (the notebook's private kubeconfig, never your `~/.kube/config`):
```bash
export KUBECONFIG=$PWD/.state/real/kubeconfig AWS_PROFILE=<profile> AWS_REGION=ap-southeast-4
kubectl get nodes -L role,node.kubernetes.io/instance-type
kubectl get raycluster,pods -o wide
kubectl get pods -n kube-system | grep neuron                  # then: kubectl logs -n kube-system <neuron-device-plugin-…>
aws autoscaling describe-scaling-activities --auto-scaling-group-name <eks-trn-workers-…> --max-items 3
```

### 6. The GPU panels
They need `ENABLE_GPU = True` and a region/AZ where preflight shows **both** `g5.12xlarge` and `trn2.3xlarge` offered,
with Spot scores ≥ 4 (or set `SPOT = False` and pay on-demand for the GPU). Not yet run on AWS: expect first-run fixes.

## The panels

| # | Panel | What the code shows | Laptop |
|---|---|---|---|
| 1 | Racks Go In | `check_handoff.sh`: every node Ready with OS, kernel, runtime and kubelet (read-only); `kubeadm-init.yaml` | opt-in KWOK |
| 2 | The ML Engineer Logs In | one `ray job submit`, with a task landing on every node and no SSH | ✅ |
| 3 | Meet the Layers | Kubernetes lists devices, PyTorch the model, Ray the workers | ✅ |
| 4 | Kubernetes Sets the Table | `/readyz?verbose`, control-plane ports, a worker pod (server dry-run) | opt-in KWOK |
| 5 | On AWS, EKS Runs the Brain | `describe-cluster` returns an endpoint; only worker EC2 is in your account; `eks_cluster.yaml` is node groups only | ✅ emulated AWS |
| 6 | PyTorch Wants to Do Science | FSDP2 over torchrun; **one lost rank hangs all survivors, then the job dies** | ✅ |
| 7 | Ray Steps In | `TorchTrainer` + `FailureConfig`: **crash at step 60 leads to a resume from the S3 checkpoint** | ✅ |
| 8 | Tasks & Actors | stateless tokenize tasks vs stateful train actors; a restarted actor starts over | ✅ |
| 9 | Ray Serve Takes It Live | replicas load panel 7's checkpoint from S3; autoscaling goes 1 → 3 | ✅ |
| 10 | The Engine Inside the Replica | `ray.serve.llm` `LLMConfig` (vLLM prefix caching / SGLang) = `rayservice.yaml` | config check |
| 11 | Or Let HyperPod Run Ray | same `ray job submit`, only `--address` changes; HyperPod API; hang detection | ✅ emulated HyperPod |
| 12 | The Muscle Underneath | one loop picks `cuda/nccl` / `neuron` / `cpu/gloo`; Ray pins `NEURON_RT_VISIBLE_CORES` per worker | ✅ emulated NeuronCores |
| 13 | The Whole Stack, Together | train (crash) → S3 → serve → Prometheus metrics; every manifest CRD-valid | ✅ |

## The laptop stack (`comic/laptop.py`)

**How representative is it?** Measured in [EMULATOR.md](EMULATOR.md) and checked by `tools/check_emulator_fidelity.py`. Instance facts and S3 are faithful. EKS and HyperPod are API records only. IAM is not enforced.


| On real AWS | On this laptop |
|---|---|
| S3 | `moto` server on `127.0.0.1:4566`. Ray Train writes real checkpoints through `pyarrow.fs.S3FileSystem` |
| EKS cluster + node groups (`system`, `gpu-workers` p5.48xlarge, `trn-workers` trn2.48xlarge) | moto EKS API (describe only, no kubelets) |
| EC2 instance facts (GPU/Neuron/EFA counts) | moto's instance catalog, which carries real AWS specs |
| SageMaker HyperPod (`hp-ray`, EKS-orchestrated, ml.trn1.32xlarge) | moto SageMaker cluster API |
| KubeRay head + GPU and Trainium worker pods | `ray start`: `head` (0 GPU, metrics :8080, dashboard :8265), `gpu-worker-0` (`GPU: 2`), `trn-worker-0` (`neuron_cores: 8`) |
| Kubernetes API | none by default. `laptop/k8s_up.sh` (opt-in) runs a KWOK API with fake p5/trn2 nodes |

The emulated accelerators are bookkeeping only. Ray schedules against them and sets
`CUDA_VISIBLE_DEVICES` / `NEURON_RT_VISIBLE_CORES` exactly as on real nodes, but the
math runs on the CPU over gloo.

**Isolation.** Everything runs under `comic.laptop.env()`: fake credentials,
`AWS_ENDPOINT_URL` → the emulator, `AWS_PROFILE` and session variables removed, and a
private `KUBECONFIG` that points at an unreachable address (or at the opt-in KWOK cluster).
Nothing here can reach your real AWS account or a cluster in `~/.kube/config`.

## What "tested" means

| | Status |
|---|---|
| Executed on the laptop stack (macOS arm64, Python 3.12, torch 2.15.0, Ray 2.60.1, moto 5.2.6) | panels 2, 3, 5, 6, 6b, 7, 8, 9, 10 (config), 11, 12, 12b, 13, and the notebook end to end (51 code cells, ~5 min) |
| Strict CRD-schema validation (KubeRay v1.4.0, prometheus-operator) | `raycluster.yaml`, `rayjob.yaml`, `rayservice.yaml`, `raycluster_trainium.yaml`, `podmonitor.yaml` |
| Skipped on the laptop without the opt-in Kubernetes | panels 1 and 4; server dry-run of the pod and PVC manifests |
| **Not run here** | the vLLM/SGLang engines (Linux + GPU wheels only; Ray ≥ 2.60's `ray.serve.llm` won't import without one), the Trainium `TorchXLAConfig` path, and `kubectl apply` of any manifest. `laptop/k8s_up.sh` is written but hasn't been executed. |

## Layout
```
emulator-who-really-runs-your-training-job.ipynb   laptop edition, generated by tools/build_notebook.py
who-really-runs-your-training-job.ipynb            real-AWS edition, generated by tools/build_real_notebook.py (+ comic/realaws.py)
panels/NN_<panel>/                         the scripts and manifests, one folder per comic panel
comic/                                     shared code: tiny_decoder, laptop stack, storage (S3), run helper, comic styling, story text
tests/                                     test_offline (no stack), test_panels (laptop stack), test_notebook (-m notebook)
specs/  context/  usecase.yaml  AGENT.md   for the board-driven coding agent (generated specs: tools/build_specs.py)
laptop/k8s_up.sh                           opt-in fake Kubernetes (KWOK)
run_all_local.sh                           the whole suite as a shell script
```

## Gotchas found while making these run
- Ray ≥ 2.5x `ray start` turns on token auth, so clients need `RAY_AUTH_MODE=token`. More than one Ray node on one Mac needs `RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER=1`.
- Ray auto-detects Apple MPS as a GPU, so every laptop node passes an explicit `--num-gpus`.
- A kubeconfig with no clusters makes kubectl fall back to `localhost:8080`, which is Ray's metrics port. The laptop kubeconfig therefore points at `127.0.0.1:1` with a token user, so kubectl fails fast instead of prompting.
- Ray 2.60 exports Serve request counts as `ray_serve_deployment_request_counter_total` (`ray_serve_num_http_requests` doesn't appear for handle traffic).
- Ray Train registers a checkpoint when its controller polls the workers (every 2 s). A crash right after `report()` resumes from the checkpoint before it.
- moto's HyperPod needs `ThreadsPerCore` and a lifecycle `SourceS3Uri` under an `s3://sagemaker*` bucket. It doesn't echo `Orchestrator` or `NodeRecovery`.
- On macOS, torchrun `--standalone` hangs on hostname resolution. Use `--master-addr 127.0.0.1` and pin gloo to `lo0`.
