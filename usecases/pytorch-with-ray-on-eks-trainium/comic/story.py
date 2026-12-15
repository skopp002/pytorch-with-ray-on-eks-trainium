"""The 13 panels of "Who Really Runs Your Training Job?": the words behind each panel image.

The images are ``comic/art/panel-NN.png``. This module keeps what each panel says as text: the narrator
caption, the speech bubbles, and "The facts" its code must agree with. The notebook shows the facts under
each image, and ``tools/build_specs.py`` turns all of it into ``specs/``.
"""

from __future__ import annotations

from pathlib import Path

TITLE = "Who Really Runs Your Training Job?"
BLURB = ('A tour of the distributed PyTorch stack on AWS, from bare metal up through Kubernetes, PyTorch, Ray '
         'and the accelerators. It follows one real job down the stack and back up again: fine-tuning an ~8B '
         'open LLM into a customer-support assistant, then serving it.')
ART = Path(__file__).resolve().parent / "art"


def art(n: int) -> Path:
    """The image for panel ``n``."""
    return ART / f"panel-{n:02d}.png"


PANELS = {
    1: dict(
        title='Racks Go In', subtitle='The last human job',
        narrator='A truck of empty servers rolls into the data center. Nothing has been trained yet.',
        bubbles=[
            ('DevOps', ("Racks cabled. OS on. Kubernetes installed. That's my part of the job done — and the "
                        'last thing here a person has to touch.')),
            ('DevOps', 'From here, you three sort it out between yourselves.'),
        ],
        facts=('DevOps owns the metal: power, OS, network, and the Kubernetes install — then hands the keys to '
               'the software. Every layer after this one is handed its machines by the layer below it, with no '
               'human in the loop.')),
    2: dict(
        title='The ML Engineer Logs In', subtitle='Trusting the stack to run itself',
        narrator='Morning. One engineer, one model to fine-tune, one hundred idle machines.',
        bubbles=[
            ('ML Engineer', ('A hundred machines, all mine? I am not SSH-ing into them one at a time. I want to '
                             'fine-tune an 8B support assistant — you three can divide up the hardware between '
                             'yourselves.')),
            ('Kubernetes', "I'll hand out the machines."),
            ('PyTorch', "I'll define the model."),
            ('Ray', "I'll run the job and survive it."),
        ],
        facts=('From here the story follows the software. Each layer takes over from the human and leans on the '
               'layer beneath it — Kubernetes hands out machines, PyTorch defines the model, Ray runs the job. '
               "The engineer doesn't place a single process by hand.")),
    3: dict(
        title='Meet the Layers', subtitle='Each one has one job',
        narrator=('The roll-call. Three layers, one job each — and each one cheerfully refuses to do the other '
                  'two.'),
        bubbles=[
            ('Kubernetes', ('I own the machines. I schedule pods onto nodes all day and I could not tell you '
                            'what a tensor is.')),
            ('PyTorch', ('I own the math. Layers, gradients, loss. Do not ask me which machine any of it landed '
                         'on.')),
            ('Ray', ("And I'm the one who introduces you two — then keeps the job alive when a node dies mid-"
                     'epoch.')),
            ('ML Engineer', '…so which of you is actually in charge of my job?'),
        ],
        facts=('Three layers, three jobs: Kubernetes allocates, PyTorch computes, Ray coordinates. Everything '
               'from here on is about how they pass work to one another.')),
    4: dict(
        title='Kubernetes Sets the Table', subtitle='Control plane + worker nodes',
        narrator='First question of the day: where does the job actually run?',
        bubbles=[
            ('ML Engineer', 'So — where does my job actually run?'),
            ('Kubernetes', ('A hundred boxes, but not all equal. A few run my CONTROL PLANE — API server, '
                            'scheduler, controller-manager, and etcd (my brain and my memory). Every other box '
                            'becomes a WORKER.')),
            ('Kubernetes', 'Your pods land on the workers. Never on my brain.'),
        ],
        facts=('Default ports: `kube-apiserver` :6443 · `etcd` :2379/:2380 · `kube-scheduler` :10259 · `kube-'
               'controller-manager` :10257 · `kubelet` :10250. etcd needs an odd member count for quorum; three '
               'is the smallest highly available control plane — which leaves 97 of the 100 boxes as workers.')),
    5: dict(
        title='On AWS, EKS Runs the Brain', subtitle='Managed control plane',
        narrator='The awkward question every on-call engineer eventually asks.',
        bubbles=[
            ('ML Engineer', 'And who patches etcd at 3am? Me?'),
            ('Kubernetes', ('Not on AWS. Amazon EKS runs my control plane for me — API server and etcd, spread '
                            'across Availability Zones, patched and healed automatically. You just get an '
                            'endpoint.')),
            ('Kubernetes', 'You own the workers. AWS owns the brain. That line does not move.'),
        ],
        facts=('Amazon EKS runs a dedicated control plane for each cluster — at least two API server instances '
               'and three etcd instances across three Availability Zones. You never SSH into the API server or '
               'etcd. You own the data plane: the worker node groups.')),
    6: dict(
        title='PyTorch Wants to Do Science', subtitle='…but drowns in plumbing',
        narrator='The model is the easy part. Watch what happens when it stops fitting on one GPU.',
        bubbles=[
            ('PyTorch', ('Give me an 8-billion-parameter decoder — a token embedding, N transformer blocks '
                         '(self-attention + feed-forward each), then an LM head that predicts the next token. '
                         "That's a support assistant.")),
            ('PyTorch', ("Trouble is, 8B parameters don't fit on one GPU. So I shard parameters, gradients and "
                         'optimizer state across GPUs and nodes with FSDP, sync them by all-reduce every '
                         "backward pass — and now I'm hand-tracking which rank is alive. If ONE node dies the "
                         'whole thing just hangs. I wanted to do ML, not roll-call!')),
        ],
        facts=('A decoder-only LLM is a token embedding, a stack of N transformer blocks (self-attention + feed-'
               'forward), and an LM head that predicts the next token. Full fine-tuning with Adam in mixed '
               'precision needs roughly 16 bytes per parameter for weights, gradients, and optimizer state — '
               'about 128 GB at 8B, more than one 80 GB GPU. FSDP shards that state across GPUs and nodes and '
               'syncs it with all-gather and reduce-scatter every step (DDP, by contrast, replicates the model '
               'and all-reduces gradients). With plain `torch.distributed`, one dead rank hangs the collective, '
               'and recovery logic is yours to write.')),
    7: dict(
        title='Ray Steps In', subtitle='Running the training job',
        narrator='Enter the layer whose entire job is the thing PyTorch just complained about.',
        bubbles=[
            ('PyTorch', 'A node died. Everything hung. Again.'),
            ('Ray', ('Breathe. My HEAD node holds the control state (GCS :6379, dashboard :8265). I spread your '
                     'training WORKERS — one per GPU, each holding a shard of the 8B model — across the pods '
                     'Kubernetes handed us, and I wire up the process group for you. You just write the training'
                     ' function.')),
            ('Ray', 'Died? I reprovision it, re-form the group, resume from the last checkpoint.'),
        ],
        facts=("Ray Train's `TorchTrainer` launches one worker per GPU (`ScalingConfig`) and sets up the torch "
               'process group for you. With `RunConfig(failure_config=FailureConfig(max_failures=N))`, Ray Train'
               ' restarts the worker group and resumes from the latest checkpoint you reported with '
               '`ray.train.report(...)`, while KubeRay replaces the lost pod. Plain DDP gives you none of that '
               'out of the box.')),
    8: dict(
        title="Ray's Two Tools: Tasks & Actors", subtitle='Stateless vs stateful work',
        narrator="One question decides which of Ray's two primitives you want.",
        bubbles=[
            ('ML Engineer', 'Two ways to run work? Which one do I want?'),
            ('Ray', ('Ask yourself one thing: does the step need to REMEMBER anything between calls? TASKS '
                     'forget — fire-and-forget functions. ACTORS remember. Fine-tuning needs memory; tokenizing '
                     "your tickets doesn't.")),
        ],
        facts=("Ray's docs describe an actor as essentially a stateful worker (or service), created from a "
               '`@ray.remote` class; tasks are stateless `@ray.remote` functions. A Ray Train worker is an actor'
               ' running your training function, and Ray Tune runs each trial as an actor too. Ray was designed '
               "at UC Berkeley's RISELab to handle both kinds of work — stateless tasks and stateful actors — in"
               ' one framework.')),
    9: dict(
        title='Ray Serve Takes It Live', subtitle='Training ends, inference begins',
        narrator='The checkpoint is in S3. Now actual humans want to talk to it.',
        bubbles=[
            ('ML Engineer', "Training's done. Now people need to actually chat with it."),
            ('Ray', ('Same me, different job. I load the fine-tuned model into a few long-lived replicas, put an'
                     " HTTP proxy in front, and add replicas as the chat traffic climbs. You don't redeploy "
                     'anything.')),
        ],
        facts=('Ray Serve models an application as one or more deployments; each deployment runs replicas, and '
               'each replica is an actor. Requests arrive through an HTTP proxy and are routed to replicas, and '
               'the autoscaler adjusts the replica count with load. A Ray Train worker is an actor holding '
               'gradients and optimizer state; a Ray Serve replica is an actor holding the loaded model — same '
               'primitive, one trains, one answers.')),
    10: dict(
        title='The Engine Inside the Replica', subtitle='The token hot path',
        narrator="It works. It's also far too slow — and the fix is one layer further down.",
        bubbles=[
            ('ML Engineer', 'It answers! But every reply takes forever.'),
            ('Ray', ("Because you're calling the model's plain forward() once per chat turn — that wastes the "
                     'GPU. For an 8B+ LLM I hand token generation to a dedicated INFERENCE ENGINE inside each '
                     'replica, via ray.serve.llm. I still own the front door.')),
            ('vLLM', 'Paged KV-cache. Continuous batching. I keep the GPU packed.'),
            ('SGLang', "RadixAttention. I reuse the shared prompt prefix's KV."),
        ],
        facts=('vLLM owns the token hot path with PagedAttention (a paged KV cache), continuous batching, and '
               "prefix caching; SGLang's RadixAttention reuses the KV cache of shared prompt prefixes across "
               'requests. Engines handle generation, not orchestration — they sit inside each Ray Serve replica '
               'and matter only for LLM serving. Ray Serve LLM (`ray.serve.llm`, `build_llm_deployment`) wires '
               "the engine in. At the platform level, SageMaker HyperPod's Managed Tiered KV Cache keeps KV "
               "vectors in each node's CPU memory (L1) and in HyperPod Tiered Storage for cross-instance sharing"
               ' (L2).')),
    11: dict(
        title='Or Let HyperPod Run Ray', subtitle='SageMaker HyperPod — the managed path',
        narrator="Everything so far assumed you wire Ray up yourself. You don't have to.",
        bubbles=[
            ('Ray', ('Running me on raw Kubernetes means hand-written YAML, a Docker rebuild per dependency, '
                     'kubectl port-forward to see my own dashboard, and wiring Prometheus and Grafana by hand.')),
            ('ML Engineer', 'Is there a version where I do none of that?'),
            ('Ray', 'Yes. SageMaker HyperPod.'),
        ],
        facts=('Ray on SageMaker HyperPod (launched August 2026) works with open-source KubeRay (`RayCluster`, '
               "`RayJob`, `RayService`) and standard Ray APIs on HyperPod's EKS-based infrastructure, so "
               'existing Ray scripts run unmodified; `toolkit-for-ray-on-sagemaker-ai` handles remote job '
               'submission. Beyond the four conveniences above, it adds three training-resilience layers: '
               'automatic node recovery (paired with `FailureConfig` retries), a per-node job-monitoring agent '
               'that flags hung jobs in CloudWatch and the Ray Train Grafana dashboard, and tiered '
               'checkpointing.')),
    12: dict(
        title='The Muscle Underneath', subtitle='GPU or Trainium · EFA fabric',
        narrator='Every layer above this one is software. Down here is where the math actually happens.',
        bubbles=[
            ('GPU', 'CUDA + NCCL. I crunch the tensors, fast.'),
            ('Trainium', 'Neuron + XLA. Same math, purpose-built silicon.'),
            ('Kubernetes', "I don't care which — I just count nvidia.com/gpu and aws.amazon.com/neuron."),
        ],
        facts=('PyTorch runs on NVIDIA GPUs (CUDA / NCCL) or AWS Trainium (Neuron SDK / XLA). Kubernetes '
               'schedules them through device plugins that advertise `nvidia.com/gpu` and '
               '`aws.amazon.com/neuron`. A p5.48xlarge has 8× H100; a trn2.48xlarge has 16 Trainium2 chips. '
               "Node-to-node collectives ride EFA — OS-bypass networking over AWS's SRD protocol, which sprays a"
               ' single flow across many network paths and reorders packets at the far end.')),
    13: dict(
        title='The Whole Stack, Together', subtitle='Four layers + observability',
        narrator=('One system, bottom to top — every layer sitting on the band it owns, with the dashboards '
                  'watching all four.'),
        bubbles=[],
        facts=('Bottom-up, one system: the metal runs the math → Kubernetes (or SageMaker HyperPod) hands out '
               'the machines → PyTorch defines the model → Ray runs the job and survives failures → the '
               "dashboards watch all of it. Layout after the AWS Frameworks team's Building Blocks for "
               'Foundation Model Training and Inference on AWS.')),
}
