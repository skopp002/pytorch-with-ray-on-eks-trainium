"""The whole stack on one laptop: an AWS emulator plus a 3-node Ray cluster.

    python -m comic.laptop up        # start emulator + seed it + start Ray
    python -m comic.laptop status
    eval "$(python -m comic.laptop env)"   # point this shell at the laptop stack
    python -m comic.laptop down

What runs where:

| Real AWS                              | On the laptop                                        |
|---------------------------------------|------------------------------------------------------|
| S3 (checkpoints)                      | moto server on 127.0.0.1:4566, bucket comic-ray-ckpt |
| EKS control plane + node groups       | moto: cluster ``comic-ray`` + system/gpu/trn groups  |
| EC2 p5.48xlarge / trn2.48xlarge facts | moto's built-in instance-type catalog                |
| SageMaker HyperPod cluster            | moto: ``hp-ray`` (EKS-orchestrated)                  |
| Ray head on a system node             | ``ray start --head`` (0 GPUs, resource ``system``)   |
| GPU worker node (8x H100)             | a Ray node advertising ``GPU: 2`` (emulated)         |
| Trainium worker node (trn2)           | a Ray node advertising ``neuron_cores: 8`` (emulated)|

The emulated accelerators are bookkeeping only: Ray schedules against them and
sets ``CUDA_VISIBLE_DEVICES`` / ``NEURON_RT_VISIBLE_CORES`` exactly as on real
nodes, but the math runs on the CPU.

Isolation: every process started through this module gets fake AWS
credentials, ``AWS_ENDPOINT_URL`` pointing at the emulator, and a private
``KUBECONFIG``. Nothing here can reach your real AWS account or a real
Kubernetes cluster from your normal kubeconfig.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("COMIC_STATE_DIR", ROOT / ".state"))
BIN = Path(sys.executable).parent

EMULATOR_PORT = int(os.environ.get("COMIC_EMULATOR_PORT", "4566"))  # LocalStack's port, so either works
EMULATOR_URL = f"http://127.0.0.1:{EMULATOR_PORT}"
REGION = "us-east-2"
ACCOUNT = "123456789012"  # moto's account id
BUCKET = "comic-ray-ckpt"
LIFECYCLE_BUCKET = "sagemaker-comic-lifecycle"  # HyperPod requires a sagemaker* bucket for lifecycle scripts
CLUSTER = "comic-ray"
HYPERPOD = "hp-ray"
DASHBOARD_PORT, METRICS_PORT, GCS_PORT = 8265, 8080, 6379

# (name, ray start args). The head is the "system" node: no training on it.
RAY_NODES = [
    ("head", ["--head", "--port", str(GCS_PORT), "--dashboard-port", str(DASHBOARD_PORT),
              "--metrics-export-port", str(METRICS_PORT), "--num-cpus", "2", "--num-gpus", "0",
              "--resources", json.dumps({"system": 1})]),
    ("gpu-worker-0", ["--num-cpus", "4", "--num-gpus", "2"]),
    ("trn-worker-0", ["--num-cpus", "4", "--num-gpus", "0",
                      "--resources", json.dumps({"neuron_cores": 8})]),
]


# --------------------------------------------------------------------------- env
def env(base: dict | None = None) -> dict:
    """Environment for anything that should talk to the laptop stack only."""
    STATE.mkdir(parents=True, exist_ok=True)
    creds, conf = STATE / "aws-credentials", STATE / "aws-config"
    creds.write_text("[default]\naws_access_key_id = test\naws_secret_access_key = test\n")
    conf.write_text(f"[default]\nregion = {REGION}\noutput = json\n")
    kwok_cfg = STATE / "kwok" / "kubeconfig"
    kubeconfig = kwok_cfg if kwok_cfg.exists() else STATE / "kubeconfig.empty"
    if not kwok_cfg.exists():
        # A cluster entry that points nowhere: kubectl fails fast. (An EMPTY kubeconfig is not
        # enough -- kubectl then falls back to localhost:8080, which is Ray's metrics port.)
        kubeconfig.write_text(
            "apiVersion: v1\nkind: Config\ncurrent-context: no-cluster\n"
            "clusters: [{name: no-cluster, cluster: {server: 'https://127.0.0.1:1'}}]\n"
            "contexts: [{name: no-cluster, context: {cluster: no-cluster, user: nobody}}]\n"
            "users: [{name: nobody, user: {token: no-cluster}}]\n")
    e = dict(os.environ if base is None else base)
    for k in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN", "AWS_ROLE_ARN",
              "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_CONTAINER_CREDENTIALS_FULL_URI"):
        e.pop(k, None)
    e.update({
        "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
        "AWS_SHARED_CREDENTIALS_FILE": str(creds), "AWS_CONFIG_FILE": str(conf),
        "AWS_REGION": REGION, "AWS_DEFAULT_REGION": REGION,
        "AWS_ENDPOINT_URL": EMULATOR_URL,  # boto3, AWS CLI v2, and comic.storage
        "AWS_EC2_METADATA_DISABLED": "true",
        "KUBECONFIG": str(kubeconfig),
        "COMIC_STATE_DIR": str(STATE), "COMIC_LAPTOP": "1",
        "COMIC_BUCKET": BUCKET, "COMIC_CLUSTER": CLUSTER,
        "RAY_ADDRESS": f"127.0.0.1:{GCS_PORT}",
        "RAY_AUTH_MODE": "token",                       # Ray >= 2.5x local default
        "RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER": "1",       # >1 Ray node on one Mac
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_DEDUP_LOGS": "0",                          # show every worker's line (comic.run dedupes exact repeats)
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), e.get("PYTHONPATH", "")])),
        "PATH": os.pathsep.join([str(BIN), e.get("PATH", "")]),
    })
    if sys.platform == "darwin":
        e.setdefault("GLOO_SOCKET_IFNAME", "lo0")  # keep torch.distributed on loopback
    return e


def activate() -> dict:
    """Point *this* Python process (e.g. the notebook kernel) at the laptop stack.

    After this, boto3 in the kernel talks to the emulator with fake credentials,
    exactly like the panel scripts do. Returns the applied environment.
    """
    e = env()
    for k in list(os.environ):
        if k not in e:
            del os.environ[k]
    os.environ.update(e)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return e


def k8s_reachable() -> bool:
    """True only when the laptop's own kubeconfig (KWOK, opt-in) answers. Never your real cluster."""
    if not shutil.which("kubectl", path=env()["PATH"]):
        return False
    r = _run(["kubectl", "get", "--raw=/readyz", "--request-timeout=5s"], timeout=30)
    return r.returncode == 0


def _run(cmd, **kw):
    return subprocess.run(cmd, env=env(), capture_output=True, text=True, **kw)


# ---------------------------------------------------------------------- emulator
def emulator_up() -> bool:
    try:
        urllib.request.urlopen(f"{EMULATOR_URL}/moto-api/", timeout=2)
        return True
    except OSError:
        return False


def start_emulator() -> None:
    if emulator_up():
        return
    log = open(STATE / "emulator.log", "ab")
    p = subprocess.Popen([str(BIN / "moto_server"), "-H", "127.0.0.1", "-p", str(EMULATOR_PORT)],
                         stdout=log, stderr=subprocess.STDOUT, env=env(), start_new_session=True)
    (STATE / "emulator.pid").write_text(str(p.pid))
    for _ in range(60):
        if emulator_up():
            return
        time.sleep(0.5)
    raise RuntimeError(f"AWS emulator did not start; see {STATE / 'emulator.log'}")


def seed_emulator() -> dict:
    """Create the AWS side of the story inside the emulator (idempotent)."""
    import boto3

    os.environ.update({k: v for k, v in env().items() if k.startswith("AWS_")})
    s3, iam, eks = boto3.client("s3"), boto3.client("iam"), boto3.client("eks")
    ec2, sm = boto3.client("ec2"), boto3.client("sagemaker")

    have_buckets = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
    for b in (BUCKET, LIFECYCLE_BUCKET):
        if b not in have_buckets:
            s3.create_bucket(Bucket=b, CreateBucketConfiguration={"LocationConstraint": REGION})

    def role(name, service):
        try:
            return iam.get_role(RoleName=name)["Role"]["Arn"]
        except iam.exceptions.NoSuchEntityException:
            doc = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "sts:AssumeRole",
                                                           "Principal": {"Service": service}}]}
            return iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(doc))["Role"]["Arn"]

    cluster_role = role("comic-eks-cluster", "eks.amazonaws.com")
    node_role = role("comic-eks-nodes", "ec2.amazonaws.com")
    hp_role = role("comic-hyperpod", "sagemaker.amazonaws.com")

    vpc = ec2.create_vpc(CidrBlock="10.0.0.0/16")["Vpc"]["VpcId"] if not ec2.describe_vpcs(
        Filters=[{"Name": "tag:comic", "Values": ["1"]}])["Vpcs"] else None
    if vpc:
        ec2.create_tags(Resources=[vpc], Tags=[{"Key": "comic", "Value": "1"}])
    vpc = vpc or ec2.describe_vpcs(Filters=[{"Name": "tag:comic", "Values": ["1"]}])["Vpcs"][0]["VpcId"]
    subnets = [s["SubnetId"] for s in ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]]
    for i, az in enumerate(["a", "b", "c"][len(subnets):], start=len(subnets)):
        subnets.append(ec2.create_subnet(VpcId=vpc, CidrBlock=f"10.0.{i}.0/24",
                                         AvailabilityZone=f"{REGION}{az}")["Subnet"]["SubnetId"])

    if CLUSTER not in eks.list_clusters()["clusters"]:
        eks.create_cluster(name=CLUSTER, version="1.36", roleArn=cluster_role,
                           resourcesVpcConfig={"subnetIds": subnets})
    # node group -> (instance type, count, the role label the Ray manifests select on)
    groups = {"system": ("m7i.xlarge", 1, "system"), "gpu-workers": ("p5.48xlarge", 2, "gpu-worker"),
              "trn-workers": ("trn2.48xlarge", 2, "trn-worker")}
    have = eks.list_nodegroups(clusterName=CLUSTER)["nodegroups"]
    ami = ec2.describe_images(Owners=["amazon"])["Images"][0]["ImageId"]
    for name, (itype, n, label) in groups.items():
        if name in have:
            continue
        eks.create_nodegroup(clusterName=CLUSTER, nodegroupName=name, nodeRole=node_role,
                             subnets=subnets[:1], instanceTypes=[itype],
                             scalingConfig={"minSize": n, "maxSize": n, "desiredSize": n},
                             labels={"role": label})
        # The worker EC2 instances that land in YOUR account (the control plane never does).
        ec2.run_instances(ImageId=ami, InstanceType=itype, MinCount=n, MaxCount=n, SubnetId=subnets[0],
                          TagSpecifications=[{"ResourceType": "instance", "Tags": [
                              {"Key": "eks:cluster-name", "Value": CLUSTER},
                              {"Key": "eks:nodegroup-name", "Value": name}]}])

    try:
        sm.describe_cluster(ClusterName=HYPERPOD)
        hyperpod_exists = True
    except sm.exceptions.ClientError:
        hyperpod_exists = False
    if not hyperpod_exists:
        sm.create_cluster(
            ClusterName=HYPERPOD,
            Orchestrator={"Eks": {"ClusterArn": eks.describe_cluster(name=CLUSTER)["cluster"]["arn"]}},
            # The emulator's instance-type list stops at trn1; real HyperPod also offers ml.trn2.48xlarge.
            InstanceGroups=[{"InstanceGroupName": "trn-workers", "InstanceType": "ml.trn1.32xlarge",
                             "InstanceCount": 2, "ExecutionRole": hp_role, "ThreadsPerCore": 1,
                             "LifeCycleConfig": {"SourceS3Uri": f"s3://{LIFECYCLE_BUCKET}/lifecycle/",
                                                 "OnCreate": "on_create.sh"}}],
            NodeRecovery="Automatic",
        )
    return {"bucket": BUCKET, "eks_cluster": CLUSTER, "hyperpod_cluster": HYPERPOD, "subnets": subnets}


# --------------------------------------------------------------------------- ray
def ray_up() -> bool:
    return _run([str(BIN / "ray"), "status"], timeout=60).returncode == 0


def start_ray() -> None:
    if ray_up():
        return
    for name, args in RAY_NODES:
        if name != "head":
            args = ["--address", f"127.0.0.1:{GCS_PORT}"] + args
        r = _run([str(BIN / "ray"), "start", *args, "--node-name", name, "--disable-usage-stats"], timeout=300)
        if r.returncode:
            raise RuntimeError(f"ray start for {name} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def stop_ray() -> None:
    _run([str(BIN / "ray"), "stop", "--force"], timeout=120)


# ----------------------------------------------------------------------- lifecycle
def up() -> dict:
    STATE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    start_emulator()
    seeded = seed_emulator()
    start_ray()
    return {**seeded, "emulator": EMULATOR_URL, "ray_dashboard": f"http://127.0.0.1:{DASHBOARD_PORT}",
            "ray_metrics": f"http://127.0.0.1:{METRICS_PORT}/metrics", "seconds": round(time.time() - t0, 1)}


def down() -> None:
    stop_ray()
    pid = STATE / "emulator.pid"
    if pid.exists():
        # The emulator keeps everything in memory: stopping it resets the "AWS account".
        for sig in (15, 15, 9):
            try:
                os.kill(int(pid.read_text()), sig)
            except (ProcessLookupError, ValueError):
                break
            time.sleep(2)
        pid.unlink()


def status() -> dict:
    return {"emulator": emulator_up(), "ray": ray_up(), "kubeconfig": env()["KUBECONFIG"],
            "kubernetes": "kwok" if (STATE / "kwok" / "kubeconfig").exists() else "none (opt-in: laptop/k8s_up.sh)"}


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["status"])[0]
    if cmd == "up":
        print(json.dumps(up(), indent=2))
    elif cmd == "down":
        down()
        print("laptop stack stopped")
    elif cmd == "status":
        print(json.dumps(status(), indent=2))
    elif cmd == "env":
        keep = [k for k in env() if k.startswith(("AWS_", "COMIC_", "RAY_", "KUBECONFIG", "GLOO_"))]
        e = env()
        print("\n".join(f"export {k}={json.dumps(e[k])}" for k in sorted(keep)))
        print(f"unset AWS_PROFILE AWS_SESSION_TOKEN; export PATH={json.dumps(str(BIN))}:$PATH "
              f"PYTHONPATH={json.dumps(str(ROOT))}${{PYTHONPATH:+:$PYTHONPATH}}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
