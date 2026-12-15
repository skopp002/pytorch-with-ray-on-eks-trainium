"""The AWS driver: the same panels on a real EKS cluster with GPU and Trainium nodes. BILLABLE.

Used by part-1-training.ipynb and part-2-inference.ipynb. Everything here runs against YOUR account
through the AWS profile you name; nothing is created until you call ``create_cluster``,
and ``teardown`` deletes all of it.

    s = Settings(profile="my-profile", region="us-east-2")
    pre = preflight(s)                 # read-only: identity, instance offerings, quotas, live prices
    write_manifests(s, pre)            # .state/aws/: eksctl cluster config + 2 RayClusters
    create_cluster(s)                  # ~25 min, eksctl + KubeRay + RayClusters
    ...
    teardown(s)                        # deletes the cluster, node groups, IRSA role and (optionally) the bucket

Isolation: a private kubeconfig (.state/aws/kubeconfig) -- your ~/.kube/config is never read or
written -- and ambient AWS_*/RAY_*/KUBECONFIG variables from your shell are stripped.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / ".state" / "aws"
BIN = Path(sys.executable).parent

# Images. The AWS Deep Learning Container for Ray (GPU) ships Ray 2.58.0 / Python 3.13 / CUDA 13
# (image labels, public.ecr.aws, checked 2026-12-02). The Neuron image has torch-neuronx but no Ray,
# so its pods pip-install the same Ray before `ray start` (KubeRay's overwrite-container-cmd).
# Ray needs one Python version per cluster, hence two RayClusters: ray-gpu and ray-trn.
GPU_IMAGE = "public.ecr.aws/deep-learning-containers/ray:train-ml-cuda-v1.1.14"
TRN_IMAGE = "public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04"
RAY_VERSION = "2.58.0"
KUBERAY_VERSION = "1.4.0"
NEURON_HELM_VERSION = "1.11.2"

# name -> node groups: (instance type, count). "small" is the cheapest set that still shows every
# panel (multi-GPU node, a Trainium2 chip). "comic" is the comic's cluster: needs Capacity Blocks/ODCRs.
SIZES = {
    "small": {"system": ("m7i.2xlarge", 1), "gpu": ("g5.12xlarge", 1), "trn": ("trn2.3xlarge", 1)},
    "comic": {"system": ("m7i.2xlarge", 1), "gpu": ("p5.48xlarge", 2), "trn": ("trn2.48xlarge", 2)},
}
LNC = 2  # Trainium2 logical NeuronCore config: 8 physical cores per chip -> 4 logical cores


@dataclass
class Settings:
    profile: str
    region: str = "us-east-2"
    cluster: str = "comic-ray"
    size: str = "small"
    enable_gpu: bool = True
    enable_trainium: bool = True
    k8s_version: str = "1.36"
    spot: bool = False                   # accelerator node groups on Spot (trn2 has no on-demand price in most regions)
    node_az: str | None = None           # pin the accelerator AZ (e.g. the cheapest Spot AZ); default: first shared AZ
    bucket: str | None = None            # default: comic-ray-<account>-<region>
    groups: dict = field(default_factory=dict)

    def __post_init__(self):
        self.groups = dict(SIZES[self.size])
        if not self.enable_gpu:
            self.groups.pop("gpu")
        if not self.enable_trainium:
            self.groups.pop("trn")


# --------------------------------------------------------------------------- env + commands
def env(s: Settings) -> dict:
    """Environment for talking to the REAL account and the REAL cluster only."""
    STATE.mkdir(parents=True, exist_ok=True)
    e = {k: v for k, v in os.environ.items()
         if not k.startswith(("AWS_", "COMIC_", "RAY_", "KUBECONFIG"))}  # drop ambient creds and endpoints
    e.update({
        "AWS_PROFILE": s.profile, "AWS_REGION": s.region, "AWS_DEFAULT_REGION": s.region,
        "KUBECONFIG": str(STATE / "kubeconfig"),
        "RAY_ADDRESS": "http://127.0.0.1:8265",
        "COMIC_CLUSTER": s.cluster, "CLUSTER": s.cluster, "REGION": s.region,
        "PATH": os.pathsep.join([str(BIN), e.get("PATH", "")]),
        "PYTHONPATH": str(ROOT), "PIP_IN_RUNTIME_ENV": "1",
    })
    if s.bucket:
        e["COMIC_BUCKET"] = s.bucket
    return e


def run(s: Settings, cmd: list[str], *, check: bool = True, quiet: bool = False, timeout: int = 3600,
        input: str | None = None) -> str:
    """Run a CLI command against the real account, streaming its output."""
    if not quiet:
        print("$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=ROOT, env=env(s), text=True, stdin=subprocess.PIPE if input else None,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    if input:
        p.stdin.write(input)
        p.stdin.close()
    out = []
    for line in p.stdout:
        out.append(line.rstrip("\n"))
        if not quiet:
            print(line, end="", flush=True)
    p.wait(timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"{cmd[0]} failed (exit {p.returncode}):\n" + "\n".join(out[-30:]))
    return "\n".join(out)


def _boto(s: Settings, service: str, region: str | None = None):
    import boto3
    return boto3.Session(profile_name=s.profile, region_name=region or s.region).client(service)


# --------------------------------------------------------------------------- preflight (read-only)
def preflight(s: Settings) -> dict:
    """Read-only checks before anything is created. Returns facts used to render the manifests."""
    missing = [t for t in ("aws", "eksctl", "kubectl", "helm") if not shutil.which(t)]
    if missing:
        raise RuntimeError(f"install these first: {missing} (e.g. brew install {' '.join(missing)})")
    check_eksctl(s)

    ident = _boto(s, "sts").get_caller_identity()
    account = ident["Account"]
    s.bucket = s.bucket or f"comic-ray-{account}-{s.region}"
    print(f"identity : {ident['Arn']}\naccount  : {account}   region: {s.region}   cluster: {s.cluster}")

    ec2 = _boto(s, "ec2")
    types = [t for t, _ in s.groups.values()]
    info = {t["InstanceType"]: t for t in ec2.describe_instance_types(InstanceTypes=types)["InstanceTypes"]}
    offered = {}
    for t in types:
        r = ec2.describe_instance_type_offerings(LocationType="availability-zone",
                                                 Filters=[{"Name": "instance-type", "Values": [t]}])
        offered[t] = sorted(o["Location"] for o in r["InstanceTypeOfferings"])
    accel = [t for k, (t, _) in s.groups.items() if k != "system"]
    common = sorted(set.intersection(*(set(offered[t]) for t in accel))) if accel else offered[types[0]]
    for t in types:
        print(f"offered  : {t:14s} in {offered[t] or 'NO AZ in this region'}")
    if not common:
        raise RuntimeError(f"no single AZ in {s.region} offers all of {accel}: pick another region, "
                           f"or disable one with enable_gpu/enable_trainium=False")
    if s.node_az and s.node_az not in common:
        raise RuntimeError(f"node_az {s.node_az} does not offer all of {accel}; these do: {common}")
    node_az = s.node_az or common[0]
    all_azs = sorted({az for azs in offered.values() for az in azs})
    cluster_azs = [node_az] + [az for az in all_azs if az != node_az][:2]

    # Kubernetes version: keep the requested one if EKS offers it, else the newest standard one.
    try:
        vers = [v["clusterVersion"] for v in _boto(s, "eks").describe_cluster_versions()["clusterVersions"]]
        if s.k8s_version not in vers:
            print(f"k8s      : {s.k8s_version} not offered; using {max(vers, key=lambda v: tuple(map(int, v.split('.'))))}")
            s.k8s_version = max(vers, key=lambda v: tuple(map(int, v.split("."))))
    except Exception as e:  # older CLIs/regions: keep the requested version
        print(f"k8s      : could not list EKS versions ({type(e).__name__}); using {s.k8s_version}")

    neuron = neuron_ami(s) if "trn" in s.groups else None
    if "trn" in s.groups:
        print(f"ami      : trn-workers -> {neuron} (EKS-optimized AL2023 Neuron, k8s {s.k8s_version})")
    quotas = check_quotas(s, info)
    prices = hourly_prices(s, types)
    if s.spot:
        prices.update(spot_prices(s, [t for k, (t, _) in s.groups.items() if k != "system"], node_az))
        for t, score in spot_scores(s, accel, node_az).items():
            verdict = "likely" if score >= 7 else "possible" if score >= 4 else "UNLIKELY: try another AZ/region"
            print(f"spot     : {t:14s} placement score {score}/10 in {node_az} ({verdict})")
    total = 0.10  # EKS control plane, $/h
    print(f"\nestimated cost while the cluster is up (on-demand: AWS Pricing API"
          f"{'; accelerators: latest Spot price in ' + node_az + ', not guaranteed' if s.spot else ''}):")
    for k, (t, n) in s.groups.items():
        p = prices.get(t)
        total += (p or 0) * n
        kind = "spot" if s.spot and k != "system" else "on-demand"
        print(f"   {k:7s} {n} x {t:14s} {'$%.3f/h each' % p if p else 'price n/a'} ({kind})")
    print(f"   EKS control plane $0.10/h  (+ NAT gateway, EBS, S3, data transfer)\n   ≈ ${total:.2f} per hour")
    return {"account": account, "info": info, "node_az": node_az, "cluster_azs": cluster_azs,
            "quotas": quotas, "hourly_usd": total, "neuron_ami": neuron}


_QUOTA_NAME = {"g": "Running On-Demand G and VT instances", "p": "Running On-Demand P instances",
               "trn": "Running On-Demand Trn instances",
               "m": "Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances"}


_SPOT_QUOTA_NAME = {"g": "All G and VT Spot Instance Requests", "p": "All P Spot Instance Requests",
                    "trn": "All Trn Spot Instance Requests"}
MIN_EKSCTL = (0, 230)   # first release with k8s 1.36 assets (coredns-1.36.json)


def neuron_ami(s: Settings) -> str:
    """The EKS-optimized AL2023 *Neuron* AMI (kernel driver + runtime) for this k8s version. eksctl picks it only
    for the instance types on its own Neuron list (trn1*, trn2.48xlarge, trn2u); for trn2.3xlarge it silently
    uses the STANDARD AMI and the device plugin crashes with 'neuron driver is not running on the host'."""
    name = f"/aws/service/eks/optimized-ami/{s.k8s_version}/amazon-linux-2023/x86_64/neuron/recommended/image_id"
    return _boto(s, "ssm").get_parameter(Name=name)["Parameter"]["Value"]


def check_eksctl(s: Settings) -> None:
    out = subprocess.run(["eksctl", "version"], capture_output=True, text=True).stdout.strip()
    m = re.match(r"(\d+)\.(\d+)", out)
    if m and (int(m[1]), int(m[2])) < MIN_EKSCTL:
        raise RuntimeError(f"eksctl {out.split('+')[0]} is too old for Kubernetes {s.k8s_version}: need >= "
                           f"{'.'.join(map(str, MIN_EKSCTL))}.0 (brew upgrade eksctl)")


def check_quotas(s: Settings, info: dict) -> dict:
    sq = _boto(s, "service-quotas")
    names = {}
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="ec2"):
        for q in page["Quotas"]:
            names[q["QuotaName"]] = q["Value"]
    need = {}
    for k, (t, n) in s.groups.items():
        fam = "trn" if t.startswith("trn") else t[0]
        name = _SPOT_QUOTA_NAME[fam] if s.spot and k != "system" else _QUOTA_NAME[fam]
        need[name] = need.get(name, 0) + n * info[t]["VCpuInfo"]["DefaultVCpus"]
    out = {}
    for name, vcpus in need.items():
        have = names.get(name)
        ok = have is not None and have >= vcpus
        out[name] = (have, vcpus, ok)
        print(f"quota    : {'OK ' if ok else 'LOW'} {name}: have {have if have is not None else '?'} vCPU, need {vcpus}")
    return out


def hourly_prices(s: Settings, types: list[str]) -> dict:
    pricing = _boto(s, "pricing", region="us-east-1")
    out = {}
    for t in types:
        r = pricing.get_products(ServiceCode="AmazonEC2", MaxResults=10, Filters=[
            {"Type": "TERM_MATCH", "Field": f, "Value": v} for f, v in [
                ("instanceType", t), ("regionCode", s.region), ("operatingSystem", "Linux"),
                ("tenancy", "Shared"), ("preInstalledSw", "NA"), ("capacitystatus", "Used")]])
        for item in r["PriceList"]:
            terms = json.loads(item)["terms"].get("OnDemand", {})
            for term in terms.values():
                for dim in term["priceDimensions"].values():
                    usd = float(dim["pricePerUnit"].get("USD", 0))
                    if usd:
                        out[t] = usd
    return out


def spot_prices(s: Settings, types: list[str], az: str) -> dict:
    """Latest Linux Spot price per type in ``az`` (a price is not a promise of capacity)."""
    ec2, out = _boto(s, "ec2"), {}
    for t in types:
        h = ec2.describe_spot_price_history(InstanceTypes=[t], AvailabilityZone=az, MaxResults=1,
                                            ProductDescriptions=["Linux/UNIX"])["SpotPriceHistory"]
        if h:
            out[t] = float(h[0]["SpotPrice"])
    return out


def spot_scores(s: Settings, types: list[str], az: str) -> dict:
    """EC2's 1-10 estimate that a Spot request for one of each type would succeed in ``az`` (a price only says
    someone bought it once; a score of 1 meant 'UnfulfillableCapacity' for 20 min in sa-east-1). {} if unknown."""
    ec2, out = _boto(s, "ec2"), {}
    try:
        zone_id = ec2.describe_availability_zones(ZoneNames=[az])["AvailabilityZones"][0]["ZoneId"]
        for t in types:
            scores = _boto(s, "ec2", region="us-east-1").get_spot_placement_scores(   # not callable from every region
                InstanceTypes=[t], TargetCapacity=1, SingleAvailabilityZone=True, RegionNames=[s.region])
            for r in scores["SpotPlacementScores"]:
                if r.get("AvailabilityZoneId") == zone_id:
                    out[t] = r["Score"]
    except Exception as e:  # noqa: BLE001 - advisory only
        print(f"spot     : placement scores unavailable ({type(e).__name__})")
    return out


# --------------------------------------------------------------------------- manifests
def _worker_resources(itype: dict, extra: dict) -> dict:
    vcpu = itype["VCpuInfo"]["DefaultVCpus"]
    mem_gib = itype["MemoryInfo"]["SizeInMiB"] // 1024
    r = {"cpu": str(max(1, vcpu - 4)), "memory": f"{int(mem_gib * 0.85)}Gi", **extra}
    return {"requests": r, "limits": r}


def _efa(itype: dict) -> int:
    n = itype["NetworkInfo"]
    return n.get("EfaInfo", {}).get("MaximumEfaInterfaces", 0) if n.get("EfaSupported") else 0


def cluster_config(s: Settings, pre: dict) -> dict:
    """eksctl ClusterConfig: the panel 5 idea (node groups only), sized by Settings."""
    ngs = []
    for key, (t, n) in s.groups.items():
        ng = {"name": {"system": "system", "gpu": "gpu-workers", "trn": "trn-workers"}[key],
              "instanceType": t, "desiredCapacity": n, "minSize": n, "maxSize": n,
              "amiFamily": "AmazonLinux2023", "volumeSize": 100 if key == "system" else 300,
              "labels": {"role": {"system": "system", "gpu": "gpu-worker", "trn": "trn-worker"}[key]},
              "iam": {"withAddonPolicies": {"cloudWatch": True}}}
        if key != "system":
            ng["availabilityZones"] = [pre["node_az"]]      # accelerator nodes together, one AZ
            # Private subnets (NAT): EFA nodes have several NICs and get no public IP, so in a public
            # subnet they could reach neither the EKS endpoint nor ECR/PyPI.
            ng["privateNetworking"] = True
            if key == "trn" and pre.get("neuron_ami"):
                ng["ami"] = pre["neuron_ami"]                # see neuron_ami(): don't let eksctl guess
            if s.spot:
                ng["spot"] = True                            # eksctl: Spot takes instanceTypes, not instanceType
                ng["instanceTypes"] = [ng.pop("instanceType")]
            if n > 1 and _efa(pre["info"][t]) > 1:
                ng["efaEnabled"] = True                      # EFA + placement group for multi-node
        ngs.append(ng)
    return {
        "apiVersion": "eksctl.io/v1alpha5", "kind": "ClusterConfig",
        "metadata": {"name": s.cluster, "region": s.region, "version": s.k8s_version,
                     "tags": {"project": "who-really-runs-your-training-job"}},
        "availabilityZones": pre["cluster_azs"],
        "iam": {"withOIDC": True, "serviceAccounts": [{
            "metadata": {"name": "ray-s3", "namespace": "default"},
            "attachPolicy": {"Version": "2012-10-17", "Statement": [
                {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
                 "Resource": f"arn:aws:s3:::{s.bucket}"},
                {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject",
                                               "s3:AbortMultipartUpload"],
                 "Resource": f"arn:aws:s3:::{s.bucket}/*"}]}}]},
        "managedNodeGroups": ngs,
    }


def _pip_then_start(packages: str) -> dict:
    # KubeRay >= 1.1: with ray.io/overwrite-container-cmd the container runs OUR command, and the
    # generated `ray start ... --block` is handed over in $KUBERAY_GEN_RAY_START_CMD.
    return {"command": ["/bin/bash", "-lc", "--"],
            # eval, not a bare $VAR: bash would split --resources='{"neuron_cores": 4}' at the space.
            "args": [f"ulimit -n 65536; pip install -q --no-cache-dir {packages} && eval exec \"$KUBERAY_GEN_RAY_START_CMD\""]}


BUSYBOX_IMAGE = "public.ecr.aws/docker/library/busybox:1.37"


def _wait_for_head(raycluster: str) -> dict:
    """Workers wait for the head's GCS port. KubeRay's own wait-gcs-ready init container runs `ray health-check`
    in the WORKER image, and the Neuron image has no Ray (pip installs it at start): `ray: command not found`
    forever. So the operator's injection is off (KUBERAY_ENV) and this needs nothing but nc."""
    svc = f"{raycluster}-head-svc.default.svc.cluster.local"
    return {"name": "wait-for-head", "image": BUSYBOX_IMAGE,
            "command": ["sh", "-c", f"until nc -z -w 2 {svc} 6379; do echo waiting for {svc}:6379; sleep 5; done"],
            "resources": {"requests": {"cpu": "50m", "memory": "32Mi"}, "limits": {"cpu": "200m", "memory": "64Mi"}}}


KUBERAY_ENV = ["--set", "env[0].name=ENABLE_INIT_CONTAINER_INJECTION", "--set-string", "env[0].value=false"]


def _head(image: str, packages: str, env_vars: list, rsp: dict) -> dict:
    return {
        "rayStartParams": {"dashboard-host": "0.0.0.0", "num-cpus": "0", "metrics-export-port": "8080", **rsp},
        "template": {"spec": {
            "nodeSelector": {"role": "system"}, "serviceAccountName": "ray-s3",
            "containers": [{"name": "ray-head", "image": image, **_pip_then_start(packages), "env": env_vars,
                            "ports": [{"containerPort": 6379, "name": "gcs-server"},
                                      {"containerPort": 8265, "name": "dashboard"},
                                      {"containerPort": 8080, "name": "metrics"},
                                      {"containerPort": 8000, "name": "serve"}],
                            "resources": {"requests": {"cpu": "2", "memory": "8Gi"},
                                          "limits": {"cpu": "3", "memory": "12Gi"}}}]}}}


def raycluster_gpu(s: Settings, pre: dict) -> dict:
    t, n = s.groups["gpu"]
    it = pre["info"][t]
    gpus = sum(g["Count"] for g in it["GpuInfo"]["Gpus"])
    extra = {"nvidia.com/gpu": str(gpus)}
    if n > 1 and _efa(it) > 1:
        extra["vpc.amazonaws.com/efa"] = str(_efa(it))
    pkgs = f"'ray[default,train,serve]=={RAY_VERSION}' boto3"
    return {
        "apiVersion": "ray.io/v1", "kind": "RayCluster",
        "metadata": {"name": "ray-gpu", "annotations": {"ray.io/overwrite-container-cmd": "true"}},
        "spec": {"rayVersion": RAY_VERSION,
                 "headGroupSpec": _head(GPU_IMAGE, pkgs, [], {}),
                 "workerGroupSpecs": [{
                     "groupName": "gpu-workers", "replicas": n, "minReplicas": n, "maxReplicas": n,
                     "rayStartParams": {"num-gpus": str(gpus), "metrics-export-port": "8080"},
                     "template": {"spec": {
                         "nodeSelector": {"role": "gpu-worker"}, "serviceAccountName": "ray-s3",
                         "initContainers": [_wait_for_head("ray-gpu")],
                         "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
                         "containers": [{"name": "ray-worker", "image": GPU_IMAGE, **_pip_then_start(pkgs),
                                         "env": [{"name": "FI_PROVIDER", "value": "efa"}] if "vpc.amazonaws.com/efa" in extra else [],
                                         "resources": _worker_resources(it, extra),
                                         "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}]}],
                         "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}}]}}}]}}


def neuron_layout(itype: dict) -> tuple[int, int]:
    """(Neuron devices, logical NeuronCores at LNC=2) for a trn instance type, from EC2's own data."""
    devs = itype["NeuronInfo"]["NeuronDevices"][0]
    physical = devs["Count"] * devs["CoreInfo"]["Count"]
    return devs["Count"], physical // LNC if devs["Name"] == "Trainium2" else physical


def raycluster_trn(s: Settings, pre: dict) -> dict:
    t, n = s.groups["trn"]
    it = pre["info"][t]
    devices, cores = neuron_layout(it)
    extra = {"aws.amazon.com/neuron": str(devices)}
    if n > 1 and _efa(it) > 1:
        extra["vpc.amazonaws.com/efa"] = str(_efa(it))
    pkgs = f"'ray[default,train,serve]=={RAY_VERSION}' boto3"     # serve: panel 9 serves on the NeuronCores too
    worker_env = [{"name": "NEURON_LOGICAL_NC_CONFIG", "value": str(LNC)},
                  {"name": "TORCH_DEVICE_BACKEND_AUTOLOAD", "value": "1"},
                  {"name": "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES", "value": "1"},
                  {"name": "TORCH_NEURONX_NEFF_CACHE_DIR", "value": "/neff-cache"}]
    return {
        "apiVersion": "ray.io/v1", "kind": "RayCluster",
        "metadata": {"name": "ray-trn", "annotations": {"ray.io/overwrite-container-cmd": "true"}},
        "spec": {"rayVersion": RAY_VERSION,
                 "headGroupSpec": _head(TRN_IMAGE, pkgs, [{"name": "TORCH_DEVICE_BACKEND_AUTOLOAD", "value": "0"}],
                                        {"resources": '\'{"neuron_cores": 0}\''}),
                 "workerGroupSpecs": [{
                     "groupName": "trn-workers", "replicas": n, "minReplicas": n, "maxReplicas": n,
                     "rayStartParams": {"resources": f"'{{\"neuron_cores\": {cores}}}'", "metrics-export-port": "8080"},
                     "template": {"spec": {
                         "nodeSelector": {"role": "trn-worker"}, "serviceAccountName": "ray-s3",
                         "initContainers": [_wait_for_head("ray-trn")],
                         "tolerations": [{"key": "aws.amazon.com/neuron", "operator": "Exists", "effect": "NoSchedule"}],
                         "containers": [{"name": "ray-worker", "image": TRN_IMAGE, **_pip_then_start(pkgs),
                                         "env": worker_env, "resources": _worker_resources(it, extra),
                                         "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"},
                                                          {"name": "neff", "mountPath": "/neff-cache"}]}],
                         "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
                                     {"name": "neff", "emptyDir": {}}]}}}]}}


def write_manifests(s: Settings, pre: dict) -> dict:
    STATE.mkdir(parents=True, exist_ok=True)
    files = {"cluster.yaml": cluster_config(s, pre)}
    if "gpu" in s.groups:
        files["raycluster-gpu.yaml"] = raycluster_gpu(s, pre)
    if "trn" in s.groups:
        files["raycluster-trn.yaml"] = raycluster_trn(s, pre)
    for name, doc in files.items():
        (STATE / name).write_text(yaml.safe_dump(doc, sort_keys=False))
    for stale in {"raycluster-gpu.yaml", "raycluster-trn.yaml"} - set(files):   # disabled now: drop the old file
        (STATE / stale).unlink(missing_ok=True)
    f = STATE / "settings.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    same = all(old.get(k) == v for k, v in (("cluster", s.cluster), ("region", s.region), ("account", pre["account"])))
    f.write_text(json.dumps({**s.__dict__, "account": pre["account"],      # a re-run preflight keeps the clock running
                             "created_at": old.get("created_at") if same else None}, indent=2))
    return {k: STATE / k for k in files}


# --------------------------------------------------------------------------- create
def create_cluster(s: Settings) -> None:
    """eksctl cluster (~20 min) -> S3 bucket -> device plugins check -> KubeRay -> RayClusters."""
    kcfg = str(STATE / "kubeconfig")
    s3 = _boto(s, "s3")
    try:
        s3.head_bucket(Bucket=s.bucket)
    except Exception:
        kw = {} if s.region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": s.region}}
        s3.create_bucket(Bucket=s.bucket, **kw)
        s3.put_public_access_block(Bucket=s.bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
        print(f"created s3://{s.bucket}")
    exists = run(s, ["aws", "eks", "describe-cluster", "--name", s.cluster, "--query", "cluster.status",
                     "--output", "text"], check=False, quiet=True).strip()
    if exists == "ACTIVE":
        print(f"cluster {s.cluster} already ACTIVE: reusing it")
        run(s, ["aws", "eks", "update-kubeconfig", "--name", s.cluster, "--kubeconfig", kcfg])
        since = run(s, ["aws", "eks", "describe-cluster", "--name", s.cluster, "--query", "cluster.createdAt",
                        "--output", "text"], check=False, quiet=True).strip()
        _mark_created(since)
    else:
        _mark_created()
        # eksctl's own Neuron device plugin only matches trn1*/trn2.48xlarge/trn2u (not trn2.3xlarge) and
        # uses the chart's object names, so the chart couldn't replace it: skip it, install the chart below.
        run(s, ["eksctl", "create", "cluster", "-f", str(STATE / "cluster.yaml"), "--kubeconfig", kcfg,
                "--install-neuron-plugin=false"], timeout=7200)
    wait_device_plugins(s)
    run(s, ["helm", "repo", "add", "kuberay", "https://ray-project.github.io/kuberay-helm/", "--force-update"])
    run(s, ["helm", "upgrade", "--install", "kuberay-operator", "kuberay/kuberay-operator",
            "--version", KUBERAY_VERSION, "--wait", "--kubeconfig", kcfg, *KUBERAY_ENV])
    wanted = [(r, f) for k, r, f in (("gpu", "ray-gpu", "raycluster-gpu.yaml"), ("trn", "ray-trn", "raycluster-trn.yaml"))
              if k in s.groups]                    # only what's enabled NOW, never a file left by an earlier run
    apply_rayclusters(s, wanted)
    run(s, ["kubectl", "get", "rayclusters,pods", "-o", "wide"])


def _mark_created(since: str = "") -> None:
    """Record when billing started: now, or an existing cluster's EKS createdAt (ISO 8601) if it's being reused."""
    import datetime as dt
    f = STATE / "settings.json"
    d = json.loads(f.read_text())
    if since:
        try:
            d["created_at"] = dt.datetime.fromisoformat(since.replace("Z", "+00:00")).timestamp()
        except ValueError:
            d.setdefault("created_at", None)
    elif not d.get("created_at"):
        d["created_at"] = time.time()
    f.write_text(json.dumps(d, indent=2))


def install_neuron_chart(s: Settings) -> None:
    """The Neuron device plugin (its node affinity covers trn2.3xlarge, eksctl's doesn't)."""
    run(s, ["helm", "upgrade", "--install", "neuron-helm-chart", "oci://public.ecr.aws/neuron/neuron-helm-chart",
            "--version", NEURON_HELM_VERSION, "-n", "kube-system", "--set", "npd.enabled=false",
            "--set", "scheduler.enabled=false", "--kubeconfig", str(STATE / "kubeconfig")])


def wait_device_plugins(s: Settings, timeout_s: int = 900) -> None:
    """eksctl installs the NVIDIA and Neuron device plugins for accelerated node groups; verify the
    nodes advertise the devices, and fall back to the Helm charts if they don't."""
    want = {role: res for key, role, res in (("gpu", "gpu-worker", "nvidia.com/gpu"),
                                             ("trn", "trn-worker", "aws.amazon.com/neuron"))
            if key in s.groups}
    t0, installed = time.time(), set()
    if "trn" in s.groups:
        install_neuron_chart(s)
        installed.add("aws.amazon.com/neuron")
    while True:
        nodes = json.loads(run(s, ["kubectl", "get", "nodes", "-o", "json"], quiet=True))["items"]
        missing = [(role, res) for role, res in want.items()
                   if not any(n["metadata"]["labels"].get("role") == role and
                              int(n["status"].get("allocatable", {}).get(res, "0")) > 0 for n in nodes)]
        if not missing:
            print("device plugins: " + ", ".join(f"{res} advertised on {role} nodes" for role, res in want.items()))
            return
        if time.time() - t0 > 300:
            for role, res in missing:
                if res in installed:
                    continue
                installed.add(res)
                print(f"{res} not advertised after 5 min: installing its device plugin with Helm")
                if res == "nvidia.com/gpu":
                    run(s, ["helm", "repo", "add", "nvdp", "https://nvidia.github.io/k8s-device-plugin", "--force-update"])
                    run(s, ["helm", "upgrade", "--install", "nvdp", "nvdp/nvidia-device-plugin", "-n", "kube-system",
                            "--kubeconfig", str(STATE / "kubeconfig")])
                else:
                    install_neuron_chart(s)
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"devices never showed up: {missing}")
        time.sleep(20)


# --------------------------------------------------------------------------- use it
_PF = STATE / "port-forwards.json"


_FORWARDS: dict[int, tuple[str, dict[int, int]]] = {}   # local port -> (raycluster, ports): to restart a dead forward


def _answers(port: int) -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version", timeout=2)
        return True
    except Exception:
        return False


def port_forward(s: Settings, raycluster: str, ports: dict[int, int]) -> None:
    """kubectl port-forward svc/<raycluster>-head-svc local:remote ... in the background."""
    for local in ports:
        _FORWARDS[local] = (raycluster, ports)
    args = [f"{local}:{remote}" for local, remote in ports.items()]
    p = subprocess.Popen(["kubectl", "port-forward", f"svc/{raycluster}-head-svc", *args], env=env(s),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    pids = json.loads(_PF.read_text()) if _PF.exists() else []
    _PF.write_text(json.dumps(pids + [p.pid]))
    import urllib.request
    first = next(iter(ports))
    for _ in range(30):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{first}/api/version" if ports[first] == 8265
                                   else f"http://127.0.0.1:{first}/", timeout=2)
            print(f"forwarding {raycluster}: " + ", ".join(f"127.0.0.1:{k} -> {v}" for k, v in ports.items()))
            return
        except Exception:
            time.sleep(1)
    print(f"warning: port-forward to {raycluster} not answering yet")


def stop_port_forwards() -> None:
    for pid in (json.loads(_PF.read_text()) if _PF.exists() else []):
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    _PF.unlink(missing_ok=True)


def job(s: Settings, entrypoint: list[str], *, address: str = "http://127.0.0.1:8265",
        entrypoint_num_gpus: int = 0, env_vars: dict | None = None, pip: list[str] | None = None,
        keep=None, check: bool = True) -> str:
    """`ray job submit` this use case's folder to a real RayCluster and stream the job's logs."""
    from .run import sh
    runtime_env = {"excludes": ["venv", ".venv", ".state", ".local-tools", "*.ipynb", ".pytest_cache"],
                   "env_vars": {"COMIC_BUCKET": s.bucket, "PYTHONUNBUFFERED": "1", **(env_vars or {})}}
    if pip:
        runtime_env["pip"] = pip
    cmd = ["ray", "job", "submit", "--address", address, "--working-dir", ".",
           "--runtime-env-json", json.dumps(runtime_env)]
    if entrypoint_num_gpus:
        cmd += ["--entrypoint-num-gpus", str(entrypoint_num_gpus)]
    # RAY_ADDRESS beats --address in the Ray CLI, and env() points it at the GPU cluster (8265): without this a
    # Trainium job went to 8265 (refused, or worse, the wrong cluster).
    e = {**env(s), "RAY_ADDRESS": address, "RAY_API_SERVER_ADDRESS": address}
    # kubectl port-forward dies quietly (head pod restarted, connection idle or dropped): restart it, don't fail.
    port = int(address.rsplit(":", 1)[1].strip("/"))
    if not _answers(port):
        if port not in _FORWARDS:
            raise RuntimeError(f"nothing answers on {address}: re-run the port-forward cell (after Create)")
        print(f"port-forward on 127.0.0.1:{port} is down: restarting it")
        port_forward(s, *_FORWARDS[port])
    out = sh(cmd + ["--", *entrypoint], env=e, keep=keep, check=False, timeout=7200)
    if check and ("succeeded" not in out or "SUCCESS" not in out):
        tail = "\n".join(out.splitlines()[-30:])
        raise RuntimeError(f"job did not succeed. Last lines of its full output:\n{tail}")
    return out


def apply_rayclusters(s: Settings, wanted: list[tuple[str, str]]) -> None:
    """kubectl apply each (raycluster, manifest file) and wait until it's up. A reused cluster whose spec changed (e.g.
    new pip packages) gets its pods recreated: KubeRay doesn't roll running pods when the template changes."""
    changed = [rc for rc, f in wanted if " configured" in run(s, ["kubectl", "apply", "-f", str(STATE / f)])]
    for rc in changed:
        print(f"{rc}: spec changed, recreating its pods")
        run(s, ["kubectl", "delete", "pods", "-l", f"ray.io/cluster={rc}", "--wait=true"])
    for rc, _ in wanted:
        run(s, ["kubectl", "wait", "--for=condition=RayClusterProvisioned", f"raycluster/{rc}", "--timeout=40m"])
    for rc in changed:
        _wait_pods_ready(s, rc)


def _wait_pods_ready(s: Settings, rc: str, timeout: int = 2400) -> None:
    """Every pod of RayCluster ``rc`` Running and Ready (after they were recreated; pip install takes minutes)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        pods = json.loads(run(s, ["kubectl", "get", "pods", "-l", f"ray.io/cluster={rc}", "-o", "json"],
                              quiet=True))["items"]
        ready = [all(c.get("ready") for c in p["status"].get("containerStatuses") or [{}]) for p in pods]
        if pods and all(ready) and all(p["metadata"].get("deletionTimestamp") is None for p in pods):
            print(f"{rc}: {len(pods)} pods ready")
            return
        time.sleep(15)
    raise RuntimeError(f"{rc}: pods not ready after {timeout // 60} min (kubectl get pods -l ray.io/cluster={rc})")


def latest_checkpoint(s: Settings, prefix: str = "ray-results/") -> str:
    """The newest Ray Train checkpoint under s3://<bucket>/<prefix>: panel 7's (ray-results/) or panel 12's
    (trn-results/), for panel 9 in another kernel."""
    objs = [o for page in _boto(s, "s3").get_paginator("list_objects_v2").paginate(Bucket=s.bucket, Prefix=prefix)
            for o in page.get("Contents", []) if o["Key"].endswith("/state.pt") and "/checkpoint_" in o["Key"]]
    if not objs:
        panel = 12 if prefix.startswith("trn") else 7
        raise RuntimeError(f"no checkpoint under s3://{s.bucket}/{prefix}: run panel {panel} (Part 1) first")
    newest = max(objs, key=lambda o: o["LastModified"])
    return f"s3://{s.bucket}/{newest['Key'].rsplit('/', 1)[0]}"


def elapsed_cost() -> str:
    f = STATE / "settings.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    if not d.get("created_at"):
        return "cluster not created by this notebook"
    h = (time.time() - d["created_at"]) / 3600
    return f"up {h:.2f} h"


# --------------------------------------------------------------------------- teardown
def teardown(s: Settings, *, delete_bucket: bool = True) -> None:
    """Delete everything create_cluster made. Safe to re-run."""
    stop_port_forwards()
    for f in ("raycluster-gpu.yaml", "raycluster-trn.yaml"):
        if (STATE / f).exists():
            run(s, ["kubectl", "delete", "-f", str(STATE / f), "--ignore-not-found", "--wait=true"], check=False)
    run(s, ["eksctl", "delete", "cluster", "--name", s.cluster, "--region", s.region, "--wait",
            "--disable-nodegroup-eviction"], check=False, timeout=7200)
    if delete_bucket and not s.bucket:   # teardown right after the Settings cell: no preflight ran
        s.bucket = f"comic-ray-{_boto(s, 'sts').get_caller_identity()['Account']}-{s.region}"
    if delete_bucket and s.bucket:
        import boto3
        b = boto3.Session(profile_name=s.profile, region_name=s.region).resource("s3").Bucket(s.bucket)
        try:
            b.objects.all().delete()
            b.delete()
            print(f"deleted s3://{s.bucket}")
        except Exception as e:
            print(f"bucket: {type(e).__name__}: {e}")
    f = STATE / "settings.json"
    if f.exists():                          # the cluster is gone: stop the "up N h" clock for the next Create
        f.write_text(json.dumps({**json.loads(f.read_text()), "created_at": None}, indent=2))
    leftovers(s)


def leftovers(s: Settings) -> None:
    """What still exists (and may still bill) for this cluster name."""
    ec2, cfn, eks = _boto(s, "ec2"), _boto(s, "cloudformation"), _boto(s, "eks")
    inst = [i["InstanceId"] for r in ec2.describe_instances(Filters=[
        {"Name": "tag:eks:cluster-name", "Values": [s.cluster]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}])["Reservations"]
        for i in r["Instances"]]
    stacks = [x["StackName"] for page in cfn.get_paginator("list_stacks").paginate(StackStatusFilter=[
        "CREATE_COMPLETE", "CREATE_IN_PROGRESS", "UPDATE_COMPLETE", "DELETE_IN_PROGRESS", "DELETE_FAILED"])
        for x in page["StackSummaries"] if x["StackName"].startswith(f"eksctl-{s.cluster}-")]
    clusters = [c for c in eks.list_clusters()["clusters"] if c == s.cluster]
    bucket = s.bucket or f"comic-ray-{_boto(s, 'sts').get_caller_identity()['Account']}-{s.region}"
    try:
        _boto(s, "s3").head_bucket(Bucket=bucket)
        b = [bucket]
    except Exception:
        b = []
    print(f"leftovers: EKS={clusters or 'none'}  EC2={inst or 'none'}  CloudFormation={stacks or 'none'}  "
          f"S3={b or 'none'}")
