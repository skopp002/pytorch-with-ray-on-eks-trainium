# The laptop stack: what it emulates, and how representative it is

The notebook runs without an AWS account. That's only useful if you know which lessons
transfer to real AWS unchanged, and which ones the emulator is only *illustrating*. This
page answers that. Every claim below is checked by `tools/check_emulator_fidelity.py`, and
`tests/test_emulator_fidelity.py` runs it.

```bash
.venv/bin/python -m comic.laptop up
.venv/bin/python tools/check_emulator_fidelity.py          # emulator vs the AWS docs, and the known gaps
```

## What's running

| Piece | What it is | Port / location |
|---|---|---|
| **moto server** 5.2.6 | open-source AWS API emulator (`moto[server]`). It answers the real AWS wire protocol, so the unmodified AWS CLI v2, boto3 and pyarrow talk to it through `AWS_ENDPOINT_URL`. State lives in memory and is lost on `down`. | `127.0.0.1:4566` |
| **Seeded "account"** | `comic.laptop.seed_emulator()` creates: buckets `comic-ray-ckpt` and `sagemaker-comic-lifecycle`; IAM roles; a VPC with 3 subnets; EKS cluster `comic-ray` (1.36) with node groups `system` (m7i.xlarge ×1), `gpu-workers` (p5.48xlarge ×2), `trn-workers` (trn2.48xlarge ×2); EC2 instances tagged for those groups; HyperPod cluster `hp-ray` (ml.trn1.32xlarge ×2) | account `123456789012`, `us-east-2` |
| **Ray 2.60.1** | a *real* 3-node Ray cluster started with `ray start`: `head` (0 GPUs, resource `system`), `gpu-worker-0` (`--num-gpus 2`), `trn-worker-0` (`--resources {"neuron_cores": 8}`) | GCS `:6379`, dashboard and jobs `:8265`, metrics `:8080`, Serve `:8000` |
| **Isolation env** | `comic.laptop.env()` / `activate()`: fake credentials, `AWS_ENDPOINT_URL`, `AWS_PROFILE` and session variables removed, and a private `KUBECONFIG` that points at `127.0.0.1:1` | `.state/` |
| **Kubernetes** (opt-in) | `laptop/k8s_up.sh`: KWOK, which is a real kube-apiserver and etcd with fake nodes. **Not started by default, and not yet run here.** | `.state/kwok/kubeconfig` |

Why moto and not LocalStack: LocalStack needs Docker, which isn't on this laptop. moto is a
pip package. It listens on LocalStack's port (4566), so everything downstream (the CLI, boto3,
pyarrow) is unchanged if you run LocalStack instead. Only `start_emulator()` in `comic/laptop.py` changes. LocalStack's EKS mode can also start a real k3s cluster, which
would close the "no Kubernetes behind EKS" gap below, at the cost of Docker.

## Measured fidelity

### ✅ Faithful: you can rely on these
| What | Evidence |
|---|---|
| **EC2 instance facts** for p5.48xlarge, trn2.48xlarge, trn1.32xlarge: vCPUs, memory, accelerator model and count, max EFA interfaces, network cards, max ENIs | equal to the *Performance* and *Network specifications* tables in the [EC2 accelerated computing docs](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html) (retrieved 2026-12-02). moto ships a snapshot of the real `DescribeInstanceTypes` data. Check: `FACT` lines |
| **S3 object API** as Ray Train uses it (put, list, get, through `pyarrow.fs.S3FileSystem`; ~11 MB objects) | panel 7 writes real checkpoints and panel 9 loads them back. `test_07` does a `head_object` on the uploaded `state.pt` |
| **API shapes the panels read** (EKS `DescribeCluster` endpoint/status/version, `DescribeNodegroup` instanceTypes/scalingConfig/labels, SageMaker `DescribeCluster` status/instance groups) | `SHAPE` lines |
| **CLI and SDK behaviour**: the real AWS CLI v2 and boto3, unmodified | the same commands run on real AWS with the endpoint override removed |

### ⚠️ Gaps: the emulator is only a record-keeper here
| Gap (asserted by a `GAP` check) | Effect on the lesson | What real AWS does |
|---|---|---|
| **IAM is not enforced.** Any credentials work and no policy is evaluated. | Nothing on the laptop can catch a missing S3 permission, IRSA or Pod Identity role, or bucket policy. This is the most likely first failure on real AWS. | Every call is authorized. The Ray pods need an IRSA or Pod Identity role with `s3:GetObject`/`PutObject`/`ListBucket` on the checkpoint bucket. |
| **EKS clusters and node groups are `ACTIVE` instantly.** | You don't see the provisioning wait. | Roughly 10 min for the control plane and a few minutes per node group, and trn2 or p5 capacity may need a Capacity Block or ODCR. |
| **EKS node groups launch no EC2 instances, and there's no Kubernetes API behind the endpoint.** | Panel 5's "only worker instances are in your account" is **true of real EKS, but on the laptop it's illustrated by instances `comic.laptop` seeds itself**. It isn't evidence. Panels 1 and 4 need opt-in KWOK. | A managed node group creates an ASG, and its instances join as kubelets. The control-plane hosts live in an AWS-owned account. |
| **`DescribeClusterVersions` isn't implemented.** | `eksctl --dry-run` can't target the emulator, so panel 5 validates `eks_cluster.yaml` offline. | `eksctl create cluster -f eks_cluster.yaml --dry-run` renders the full config. |
| **HyperPod is `InService` instantly and omits `Orchestrator`/`NodeRecovery`.** There are no nodes, no Ray and no monitoring agent behind it. | Panel 11 shows the *API* and the *same submit command*. The job runs on the laptop Ray, not on HyperPod. Hang-detection registration reports "no monitoring agent". | The HyperPod EKS cluster runs KubeRay. `sagemaker_ray://` addresses resolve to it, and node recovery and hang detection are live. |
| *Not checked:* quotas, throttling, pricing, Region or AZ availability, eventual consistency, VPC networking. | None of these exist on the laptop. | Check `aws service-quotas` for P and Trn instance quotas before you start. |

### The Ray side: real software, emulated hardware
| | Laptop | Real cluster |
|---|---|---|
| Ray Core, Train, Serve, Jobs, autoscaling, fault-tolerance logic | **real** (the same Ray 2.60.1 code paths) | same |
| Multi-node | 3 Ray nodes on **one host**: no network partitions, no real node loss | separate pods or hosts |
| Worker crash (panels 7, 13) | process exit, injected by the script | node or pod loss. KubeRay or HyperPod also has to replace the node before Ray can re-form the group. |
| `GPU` / `neuron_cores` | **counts only**. Ray schedules on them and sets `CUDA_VISIBLE_DEVICES` / `NEURON_RT_VISIBLE_CORES`, but the math runs on CPU | real devices, detected automatically |
| Collectives | `gloo` over loopback | `nccl` (GPU) or `neuron` (Trainium) over EFA |
| Timings, throughput, memory pressure | **not representative** | — |

## Lesson by lesson

| Panel | Lesson | Does it carry over to real AWS as-is? |
|---|---|---|
| 2, 8 | one `ray job submit`; tasks vs actors | **Yes**: real Ray |
| 3 | each layer knows only its own facts | **Yes** for the device counts (real EC2 data). The Kubernetes view comes from node groups, not kubelets. |
| 5 | AWS owns the control plane, you own the workers | **Yes** as a fact about EKS. On the laptop it's *illustrated* by seeded instances. |
| 6 | a lost rank hangs the collective | **Yes**: real torch.distributed. With NCCL the default timeout is minutes, not 15 s. |
| 7, 13 | crash, then resume from the S3 checkpoint | **Yes** for Ray's logic and the S3 I/O. Real node loss also needs node replacement, and IAM must allow S3. |
| 9 | load once from S3, autoscale replicas | **Yes**: real Serve autoscaler. Replica start time on GPU is dominated by model load. |
| 10 | LLMConfig = `rayservice.yaml` | config only. The engine needs a Linux GPU node. |
| 11 | same submit, only `--address` changes | the command, **yes**. The managed features (recovery, hang detection) aren't exercised. |
| 12 | Ray pins NeuronCores per worker | **Yes** for Ray's bookkeeping. The XLA and Neuron path hasn't run on trn hardware. |

## Checking it against your own account (optional, read-only)

```bash
aws sso login --profile <your-profile>          # your normal login, outside the laptop env
.venv/bin/python tools/check_emulator_fidelity.py --real --profile <your-profile> --region us-east-2
```
This makes only `ec2:DescribeInstanceTypes` calls against your account and prints `SAME`/`DIFF`
per instance type against the emulator. It never runs unless you pass `--real --profile`.
