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
