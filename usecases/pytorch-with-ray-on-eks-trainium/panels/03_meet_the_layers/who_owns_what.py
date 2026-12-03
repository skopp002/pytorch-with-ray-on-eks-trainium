"""Panel 3 -- meet the layers: one job each.

Asks each layer the only question it can answer:
  Kubernetes -> which machines exist?        (allocates)
  PyTorch    -> what is the model?           (computes)
  Ray        -> what workers can I run on?   (coordinates)

    python who_owns_what.py
      - with a reachable cluster: Kubernetes answers with `kubectl get nodes`
      - on the laptop stack: it answers from the (emulated) EKS node groups and
        what each instance type advertises to Kubernetes
"""

import json
import os
import subprocess
import sys

import torch

import ray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from comic.tiny_decoder import TinyDecoder  # noqa: E402

ACCEL_KEYS = ("nvidia.com/gpu", "aws.amazon.com/neuron", "vpc.amazonaws.com/efa")

# --- Kubernetes: owns the machines, has no idea what a tensor is ---
try:
    out = subprocess.run(["kubectl", "get", "nodes", "-o", "json", "--request-timeout=15s"],
                         capture_output=True, text=True, check=True).stdout
    for n in json.loads(out)["items"]:
        alloc = n["status"]["allocatable"]
        acc = {k: v for k, v in alloc.items() if k in ACCEL_KEYS}
        print(f"[Kubernetes] node {n['metadata']['name']}: cpu={alloc['cpu']} "
              f"memory={alloc['memory']} accelerators={acc or 'none'}")
except (FileNotFoundError, subprocess.CalledProcessError) as e:
    if os.environ.get("COMIC_LAPTOP") == "1":
        import boto3

        from comic import aws_facts
        eks, cluster = boto3.client("eks"), os.environ["COMIC_CLUSTER"]
        groups = [eks.describe_nodegroup(clusterName=cluster, nodegroupName=g)["nodegroup"]
                  for g in eks.list_nodegroups(clusterName=cluster)["nodegroups"]]
        view = aws_facts.node_view({g["instanceTypes"][0] for g in groups})
        for g in groups:
            itype = g["instanceTypes"][0]
            a = view[itype]
            acc = {k: a[k] for k in ACCEL_KEYS if k in a}
            print(f"[Kubernetes] {g['scalingConfig']['desiredSize']} x {itype:14s} (node group {g['nodegroupName']}): "
                  f"cpu={a['cpu']} memory={a['memory']} accelerators={acc or 'none'}")
        print("[Kubernetes] (laptop: from the emulated EKS node groups; no kubelet is running)")
    else:
        print(f"[Kubernetes] no cluster reachable ({type(e).__name__}) -- skipping")

# --- PyTorch: owns the math, has no idea which machine it landed on ---
model = TinyDecoder()
print(f"[PyTorch]    model: {sum(p.numel() for p in model.parameters()):,} params, "
      f"{len(model.blocks)} transformer blocks, device={next(model.parameters()).device}")

# --- Ray: introduces the two, and keeps the job alive ---
addr = os.environ.get("RAY_ADDRESS", "")
if addr.startswith("http"):  # remote cluster (e.g. kubectl port-forward to a KubeRay head): ask its dashboard
    from ray.util.state import list_nodes
    nodes = [n for n in list_nodes(address=addr, filters=[("state", "=", "ALIVE")], detail=True)]
    res = {}
    for n in nodes:
        for k, v in (n.resources_total or {}).items():
            res[k] = res.get(k, 0) + v
else:
    ray.init(logging_level="ERROR")
    nodes, res = ray.nodes(), ray.cluster_resources()
    ray.shutdown()
print(f"[Ray]        {len(nodes)} node(s), workers available: CPU={res.get('CPU', 0):.0f} "
      f"GPU={res.get('GPU', 0):.0f} neuron_cores={res.get('neuron_cores', 0):.0f}")
print("SUCCESS -- all three: 'me'")
