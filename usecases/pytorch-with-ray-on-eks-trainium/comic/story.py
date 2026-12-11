"""The 13 panels of "Who Really Runs Your Training Job?", transcribed for the notebook.

Narrator captions, speech bubbles and THE FACTS bands follow
Ray-EKS-Sagemaker-Comic.pdf page for page. The diagrams are redrawn with
``style.boxes``. ``show(n)`` renders panel n.
"""

from __future__ import annotations

from .style import boxes, cover, panel

TITLE = "Who Really Runs Your Training Job?"
BLURB = ("A comic-strip tour of the distributed PyTorch training stack on AWS, from bare metal up "
         "through Kubernetes, PyTorch, Ray and the accelerators. DevOps racks the servers and goes "
         "home; from there each software layer takes over the job the layer above hands it. Follow "
         "one real job down the stack and back up again: fine-tuning, then serving, a "
         "customer-support chat assistant. Every panel has a runnable snippet, and every snippet "
         "runs on a real EKS cluster.")

PANELS = {
    1: dict(
        title="Racks Go In", subtitle="The last human job",
        narrator="A truck of empty servers rolls into the data center. Nothing has been trained yet.",
        bubbles=[("DevOps", "Racks cabled. OS on. Kubernetes installed. That's my part of the job done — "
                            "and the last thing here a person has to touch."),
                 ("DevOps", "From here, you three sort it out between yourselves.")],
        diagram=boxes("100 servers cabled · OS + Kubernetes installed",
                      ["server|OS · kubelet", "server|OS · kubelet", "server|OS · kubelet", "…|97 more"],
                      "Laptop"),
        badge="18:02 — badge out →",
        facts="DevOps owns the metal: power, OS, network, and the Kubernetes install — then hands the "
              "keys to the software. Every layer after this one is handed its machines by the layer "
              "below it, with no human in the loop."),
    2: dict(
        title="The ML Engineer Logs In", subtitle="Trusting the stack to run itself",
        narrator="Morning. One engineer, one model to fine-tune, one hundred idle machines.",
        bubbles=[("ML Engineer", "A hundred machines, all mine? I am not SSH-ing into them one at a time. "
                                 "I want to fine-tune an 8B support assistant — you three can divide up "
                                 "the hardware between yourselves."),
                 ("Kubernetes", "I'll hand out the machines."),
                 ("PyTorch", "I'll define the model."),
                 ("Ray", "I'll run the job and survive it.")],
        facts="From here the story follows the software. Each layer takes over from the human and leans "
              "on the layer beneath it — Kubernetes hands out machines, PyTorch defines the model, Ray "
              "runs the job. The engineer does not place a single process by hand."),
    3: dict(
        title="Meet the Layers", subtitle="Each one has one job",
        narrator="The roll-call. Three layers, one job each — and each one cheerfully refuses to do the other two.",
        bubbles=[("Kubernetes", "I own the machines. I schedule pods onto nodes all day and I could not "
                                "tell you what a tensor is."),
                 ("PyTorch", "I own the math. Layers, gradients, loss. Do not ask me which machine any "
                             "of it landed on."),
                 ("Ray", "And I'm the one who introduces you two — then keeps the job alive when a node "
                         "dies mid-epoch."),
                 ("ML Engineer", "…so which of you is actually in charge of my job?")],
        diagram=boxes("one job each", ["Kubernetes|hands out the machines", "PyTorch|defines the model",
                                       "Ray|runs the training job"], "Laptop"),
        badge='all three: "me"',
        facts="The layers, their official logos, and the single job each one owns. The rest of this comic "
              "is only about how they pass work to one another: Kubernetes allocates, PyTorch computes, "
              "Ray coordinates."),
    4: dict(
        title="Kubernetes Sets the Table", subtitle="Control plane + worker nodes",
        narrator="First question of the day: where does the job actually run?",
        bubbles=[("ML Engineer", "So — where does my job actually run?"),
                 ("Kubernetes", "A hundred boxes, but not all equal. A few run my CONTROL PLANE — API "
                                "server, scheduler, controller-manager, and etcd (my brain and my memory). "
                                "Every other box becomes a WORKER."),
                 ("Kubernetes", "Your pods land on the workers. Never on my brain.")],
        diagram=boxes("Control plane", ["kube-apiserver|:6443 front door", "etcd|:2379 / :2380",
                                        "scheduler|:10259", "controller-mgr|:10257"], "Kubernetes",
                      "odd count for etcd quorum — 3 is the HA sweet spot")
                + boxes("Worker nodes", [f"worker {i}|kubelet :10250" for i in range(1, 6)], "Kubernetes",
                        "× the rest (…and 96 more)"),
        facts="kube-apiserver :6443 · etcd :2379/:2380 · scheduler :10259 · controller-manager :10257 · "
              "kubelet :10250 (official Kubernetes defaults). etcd wants an odd member count for quorum; "
              "three is the smallest real HA control plane."),
    5: dict(
        title="On AWS, EKS Runs the Brain", subtitle="Managed control plane",
        narrator="The awkward question every on-call engineer eventually asks.",
        bubbles=[("ML Engineer", "And who patches etcd at 3am? Me?"),
                 ("Kubernetes", "Not on AWS. Amazon EKS runs my control plane for me — API server and "
                                "etcd, spread across Availability Zones, patched and healed automatically. "
                                "You just get an endpoint."),
                 ("Kubernetes", "You own the workers. AWS owns the brain. That line does not move.")],
        diagram=boxes("Amazon EKS control plane — AWS-managed (you never SSH in)",
                      ["API server|≥ 2 instances", "etcd|3 across 3 AZs", "scheduler|managed",
                       "ctrl-mgr|managed"], "AWS", "one dedicated CP per cluster")
                + boxes("Your data plane", [f"EC2 worker {i}|kubelet :10250" for i in range(1, 6)],
                        "Kubernetes", "node groups you own"),
        badge="no SSH key exists",
        facts="EKS runs a dedicated control plane per cluster across at least three Availability Zones; "
              "you never SSH into apiserver or etcd. You own the data plane — the worker node groups."),
    6: dict(
        title="PyTorch Wants to Do Science", subtitle="…but drowns in plumbing",
        narrator="The model is the easy part. Watch what happens when it stops fitting on one GPU.",
        bubbles=[("PyTorch", "Give me an 8-billion-parameter decoder — a token embedding, N transformer "
                             "blocks (self-attention + feed-forward each), then an LM head that predicts "
                             "the next token. That's a support assistant."),
                 ("PyTorch", "Trouble is, 8B parameters don't fit on one GPU. So I shard parameters, "
                             "gradients and optimizer state across GPUs and nodes with FSDP, sync them by "
                             "all-reduce every backward pass — and now I'm hand-tracking which rank is "
                             "alive. If ONE node dies the whole thing just hangs. I wanted to do ML, not "
                             "roll-call!")],
        diagram=boxes("the science — this part is fine",
                      ["embed|tokens", "self-attention|× N blocks", "feed-forward|× N blocks",
                       "LM head|next token"], "PyTorch")
                + boxes("all-reduce every step", ["rank 0|alive", "rank 1|alive", "rank 2|alive",
                                                  "x rank 3|gone"], "PyTorch",
                        "one rank gone → the whole collective HANGS"),
        facts="A decoder-only LLM is a token embedding, a stack of N transformer blocks (each "
              "self-attention + a feed-forward layer), and an LM head that predicts the next token. At ~8B "
              "parameters the model and optimizer state don't fit on one GPU, so training shards them "
              "across GPUs and nodes (FSDP) and replicates data-parallel work (DDP), syncing gradients by "
              "all-reduce during the backward pass. With plain torch.distributed, a dead worker hangs the "
              "collective — there's no automatic recovery."),
    7: dict(
        title="Ray Steps In", subtitle="Running the training job",
        narrator="Enter the layer whose entire job is the thing PyTorch just complained about.",
        bubbles=[("PyTorch", "A node died. Everything hung. Again."),
                 ("Ray", "Breathe. My HEAD node holds the control state (GCS :6379, dashboard :8265). I "
                         "spread your training WORKERS — one per GPU, each holding a shard of the 8B model "
                         "— across the pods Kubernetes handed us, and I wire up the process group for you. "
                         "You just write the training function."),
                 ("Ray", "Died? I reprovision it, re-form the group, resume from the last checkpoint.")],
        diagram=boxes("Ray cluster (on the k8s pods)",
                      ["Ray HEAD|GCS :6379 · dash :8265", "worker 0|1 GPU · FSDP shard",
                       "x worker 1|node died", "worker 2|1 GPU · FSDP shard", "worker 3|1 GPU · FSDP shard",
                       "Amazon S3|report(checkpoint)"], "Ray", "TorchTrainer sets up the process group"),
        badge="no hang. no pager.",
        facts="Ray Train's TorchTrainer launches one worker per GPU and sets up the torch process group. "
              "FailureConfig(max_failures) reprovisions and resumes from the latest checkpoint — what "
              "plain DDP can't."),
    8: dict(
        title="Ray's Two Tools: Tasks & Actors", subtitle="Stateless vs stateful work",
        narrator="One question decides which of Ray's two primitives you want.",
        bubbles=[("ML Engineer", "Two ways to run work? Which one do I want?"),
                 ("Ray", "Ask yourself one thing: does the step need to REMEMBER anything between calls? "
                         "TASKS forget — fire-and-forget functions. ACTORS remember. Fine-tuning needs "
                         "memory; tokenizing your tickets doesn't.")],
        diagram=boxes("TASKS — stateless · @ray.remote def",
                      [f"tokenize {i}|text task" for i in range(4)], "GPU",
                      "each shard stands alone — reused like a process pool")
                + boxes("ACTORS — stateful · @ray.remote class",
                        [f"train wk {i}|shard+optim" for i in range(3)], "Ray",
                        "state is why a dead one must reload a checkpoint"),
        facts='Ray\'s docs define an Actor as "essentially a stateful worker," and a Ray Train worker is a '
              "Ray Actor running your training function (Ray Tune trials too). Tasks are stateless and "
              "reused like a process pool. Anyscale built Ray for exactly this stateless + stateful mix "
              "that Spark couldn't cover."),
    9: dict(
        title="Ray Serve Takes It Live", subtitle="Training ends, inference begins",
        narrator="The checkpoint is in S3. Now actual humans want to talk to it.",
        bubbles=[("ML Engineer", "Training's done. Now people need to actually chat with it."),
                 ("Ray", "Same me, different job. I load the fine-tuned model into a few long-lived "
                         "replicas, put an HTTP proxy in front, and add replicas as the chat traffic "
                         "climbs. You don't redeploy anything.")],
        diagram=boxes("Serve Deployment — each replica is a stateful Ray ACTOR · autoscales on load",
                      ["HTTP proxy|/chat", "replica 0|8B model loaded", "replica 1|8B model loaded",
                       "replica 2|8B model loaded", "Amazon S3|fine-tuned model · load once"], "Ray",
                      '"reset my password?"'),
        facts="Ray Serve models an application as one or more Deployments; each Deployment runs replicas, "
              "and each replica is an actor. Requests arrive through an HTTP proxy and are routed to "
              "replicas; the autoscaler adjusts the replica count with load. A Ray Train worker is an "
              "Actor holding gradients and optimizer state; a Ray Serve replica is an Actor holding the "
              "loaded model — same primitive, one trains, one answers."),
    10: dict(
        title="The Engine Inside the Replica", subtitle="The token hot path",
        narrator="It works. It's also far too slow — and the fix is one layer further down.",
        bubbles=[("ML Engineer", "It answers! But every reply takes forever."),
                 ("Ray", "Because you're calling the model's plain forward() once per chat turn — that "
                         "wastes the GPU. For an 8B+ LLM I hand token generation to a dedicated INFERENCE "
                         "ENGINE inside each replica, via ray.serve.llm. I still own the front door."),
                 ("vLLM", "Paged KV-cache. Continuous batching. I keep the GPU packed."),
                 ("SGLang", "RadixAttention. I reuse the shared prompt prefix's KV.")],
        diagram=boxes("Serve Deployment — engine inside replica inside deployment",
                      ["Ray Serve|HTTP proxy + autoscaler (NOT token generation)",
                       "replica (Actor)|vLLM: PagedAttention · continuous batching",
                       "replica (Actor)|SGLang: RadixAttention · shared-prefix reuse"], "Ray"),
        facts="vLLM owns the token hot path with PagedAttention (a paged KV-cache), continuous batching and "
              "prefix caching; SGLang uses RadixAttention to reuse a shared prompt prefix's KV across "
              "requests. They handle generation, not orchestration — they sit below Ray Serve, wrapped "
              "inside each replica Actor, and matter only for LLM serving. Each replica delegates "
              "generation to the engine via ray.serve.llm / build_llm_deployment. The in-engine KV-cache "
              "they manage is the same concern SageMaker HyperPod's Managed Tiered KV Cache (L1 CPU / L2 "
              "Tiered Storage) addresses at the platform level."),
    11: dict(
        title="Or Let HyperPod Run Ray", subtitle="SageMaker HyperPod — the managed path",
        narrator="Everything so far assumed you wire Ray up yourself. You don't have to.",
        bubbles=[("Ray", "Running me on raw Kubernetes means hand-written YAML, a Docker rebuild per "
                         "dependency, kubectl port-forward to see my own dashboard, and wiring Prometheus "
                         "and Grafana by hand."),
                 ("ML Engineer", "Is there a version where I do none of that?"),
                 ("Ray", "Yes. SageMaker HyperPod.")],
        diagram=boxes("DIY: KubeRay on EKS — you own the plumbing",
                      ["Hand-write RayCluster YAML|", "Rebuild Docker image|per dep change",
                       "kubectl port-forward|for the dashboard", "Wire Prometheus + Grafana|by hand"], "Laptop")
                + boxes("Managed: Ray on HyperPod — KubeRay + standard Ray APIs",
                        ["Create cluster from Studio|no YAML", "runtime_env injects deps|no image rebuild",
                         "IAM-auth Dashboard URL|no port-forward", "Auto Grafana|Core/Data/Train/Serve"],
                        "AWS", "vs"),
        facts="Ray on SageMaker HyperPod integrates open-source KubeRay (RayCluster/RayJob/RayService) and "
              "the standard Ray APIs with HyperPod's purpose-built infrastructure on EKS — existing Ray "
              "scripts run unmodified, submitted remotely with toolkit-for-ray-on-sagemaker-ai. Beyond the "
              "four conveniences above it adds three training-resilience layers: automatic node recovery "
              "(with FailureConfig retries), a per-node hung-job detection agent surfaced to CloudWatch and "
              "the Ray Train Grafana dashboard, and tiered checkpointing. Source: AWS Machine Learning "
              "Blog, August 2026."),
    12: dict(
        title="The Muscle Underneath", subtitle="GPU or Trainium · EFA fabric",
        narrator="Every layer above this one is software. Down here is where the math actually happens.",
        bubbles=[("GPU", "CUDA + NCCL. I crunch the tensors, fast."),
                 ("Trainium", "Neuron + XLA. Same math, purpose-built silicon."),
                 ("Kubernetes", "I don't care which — I just count nvidia.com/gpu and aws.amazon.com/neuron.")],
        diagram=boxes("NVIDIA GPU node — p5.48xlarge = 8× H100", [f"H100|#{i}" for i in range(8)], "GPU",
                      "k8s sees them as nvidia.com/gpu")
                + boxes("EFA — SRD multipath", ["both directions|many paths at once"], "Laptop")
                + boxes("AWS Trainium node — Trn1 / Trn2", [f"Trn|#{i}" for i in range(6)], "Trainium",
                        "k8s sees them as aws.amazon.com/neuron"),
        facts="PyTorch runs on GPU (CUDA / NCCL) or Trainium (Neuron / XLA). Kubernetes schedules them via "
              "device plugins — nvidia.com/gpu and aws.amazon.com/neuron. Cross-node collectives ride EFA "
              "— OS-bypass RDMA over the SRD protocol, which sprays one flow across many paths and "
              "reorders at the far end."),
    13: dict(
        title="The Whole Stack, Together", subtitle="Four layers + observability",
        narrator="One system, bottom to top — every layer sitting on the band it owns, with the dashboards "
                 "watching all four.",
        bubbles=[],
        diagram=boxes("ML Software Stack", ["PyTorch|DDP · NCCL · CUDA / Neuron",
                                            "communication libs|hardware drivers"], "PyTorch")
                + boxes("Distributed Framework", ["Ray Train · Ray Serve|fault tolerance · checkpoint resume"], "Ray")
                + boxes("Resource Orchestration", ["Amazon EKS · or SageMaker HyperPod|managed control plane · "
                                                   "node recovery"], "Kubernetes")
                + boxes("Infrastructure", ["GPU / Trainium|device memory", "EFA fabric|interconnect",
                                           "S3 · FSx for Lustre|file storage"], "GPU")
                + boxes("Observability (spans every layer)", ["Ray Dashboard|", "Prometheus|", "Grafana|"], "AWS"),
        facts="Bottom-up, one system: the metal runs the math → Kubernetes (or SageMaker HyperPod) hands "
              "out the machines → PyTorch defines the model → Ray runs the job and survives failures → the "
              "dashboards watch all of it. Layout after awslabs \"Building Blocks for Foundation Model "
              "Training and Inference on AWS.\""),
}


def show(n: int) -> None:
    """Render panel ``n`` of the comic."""
    p = PANELS[n]
    panel(n, p["title"], p["subtitle"], narrator=p["narrator"], bubbles=p["bubbles"],
          diagram=p.get("diagram", ""), facts=p["facts"], badge=p.get("badge"))


def show_cover() -> None:
    cover(TITLE, BLURB)
