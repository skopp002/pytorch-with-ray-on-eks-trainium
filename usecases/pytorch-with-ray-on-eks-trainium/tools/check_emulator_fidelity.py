"""How representative is the laptop's AWS emulator? Measure it, don't assume it.

    python tools/check_emulator_fidelity.py            # emulator vs the AWS docs + known gaps (laptop stack up)
    python tools/check_emulator_fidelity.py --real --profile <p> --region <r>
        # YOU run this: the same READ-ONLY describe calls against your real account, diffed with the emulator

Three kinds of check:
  FACT  instance data the panels teach (vCPU, memory, accelerators, EFA): emulator == AWS docs
  SHAPE fields the panels read from each API response are present
  GAP   known ways the emulator differs from AWS. Each is asserted, so if a moto upgrade
        closes a gap, this check fails and EMULATOR.md gets updated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Source: https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html ("Performance specifications" and
# "Network specifications" tables), retrieved 2026-12-02. Only the accelerated types the panels teach.
DOCS = {
    "p5.48xlarge":   dict(vcpu=192, mem_gib=2048, acc=("H100", 8), efa=32, cards=32, enis=64),
    "trn2.48xlarge": dict(vcpu=192, mem_gib=2048, acc=("Trainium2", 16), efa=16, cards=16, enis=32),
    "trn1.32xlarge": dict(vcpu=128, mem_gib=512, acc=("Trainium", 16), efa=8, cards=8, enis=40),
}


def instance_facts(ec2) -> dict:
    out = {}
    for t in ec2.describe_instance_types(InstanceTypes=list(DOCS))["InstanceTypes"]:
        dev = (t.get("GpuInfo", {}).get("Gpus") or t.get("NeuronInfo", {}).get("NeuronDevices") or [None])[0]
        n = t["NetworkInfo"]
        out[t["InstanceType"]] = dict(
            vcpu=t["VCpuInfo"]["DefaultVCpus"], mem_gib=t["MemoryInfo"]["SizeInMiB"] // 1024,
            acc=(dev["Name"], dev["Count"]) if dev else None,
            efa=n.get("EfaInfo", {}).get("MaximumEfaInterfaces") if n.get("EfaSupported") else None,
            cards=n.get("MaximumNetworkCards"), enis=n.get("MaximumNetworkInterfaces"))
    return out


def check_facts(ec2) -> list[tuple[str, bool, str]]:
    got = instance_facts(ec2)
    res = []
    for itype, want in DOCS.items():
        diffs = {k: (got.get(itype, {}).get(k), v) for k, v in want.items() if got.get(itype, {}).get(k) != v}
        res.append(("FACT", not diffs, f"{itype}: " + ("matches AWS docs" if not diffs else
                                                       f"emulator != docs {diffs}")))
    return res


def check_shapes_and_gaps() -> list[tuple[str, bool, str]]:
    import boto3
    from botocore.exceptions import ClientError

    from comic import laptop
    eks, ec2, sm = boto3.client("eks"), boto3.client("ec2"), boto3.client("sagemaker")
    res = []

    c = eks.describe_cluster(name=laptop.CLUSTER)["cluster"]
    res.append(("SHAPE", {"endpoint", "status", "version", "certificateAuthority"} <= set(c),
                "EKS DescribeCluster returns endpoint/status/version/CA (panel 5 reads these)"))
    ng = eks.describe_nodegroup(clusterName=laptop.CLUSTER, nodegroupName="gpu-workers")["nodegroup"]
    res.append(("SHAPE", {"instanceTypes", "scalingConfig", "labels"} <= set(ng),
                "EKS DescribeNodegroup returns instanceTypes/scalingConfig/labels (panels 3, 5)"))

    # GAP: EKS is a record-keeper. Clusters are ACTIVE instantly, node groups launch no EC2.
    probe = "fidelity-probe"
    eks.create_cluster(name=probe, version="1.36", roleArn=f"arn:aws:iam::{laptop.ACCOUNT}:role/x",
                       resourcesVpcConfig={"subnetIds": []})
    try:
        instant = eks.describe_cluster(name=probe)["cluster"]["status"] == "ACTIVE"
        eks.create_nodegroup(clusterName=probe, nodegroupName="ng", nodeRole=f"arn:aws:iam::{laptop.ACCOUNT}:role/x",
                             subnets=["subnet-1"], instanceTypes=["p5.48xlarge"],
                             scalingConfig={"minSize": 1, "maxSize": 1, "desiredSize": 1})
        launched = sum(len(r["Instances"]) for r in ec2.describe_instances(
            Filters=[{"Name": "tag:eks:cluster-name", "Values": [probe]}])["Reservations"])
        eks.delete_nodegroup(clusterName=probe, nodegroupName="ng")
    finally:
        eks.delete_cluster(name=probe)
    res.append(("GAP", instant, "EKS CreateCluster is ACTIVE immediately (real: ~10 min)"))
    res.append(("GAP", launched == 0, "EKS node groups launch no EC2 instances (comic.laptop seeds them by hand)"))
    try:
        eks.describe_cluster_versions()
        unimpl = False
    except ClientError:
        unimpl = True
    res.append(("GAP", unimpl, "EKS DescribeClusterVersions is not implemented (eksctl can't target the emulator)"))

    # GAP: no authentication or authorization at all.
    try:
        boto3.client("s3", aws_access_key_id="bogus", aws_secret_access_key="bogus").list_buckets()
        no_auth = True
    except ClientError:
        no_auth = False
    res.append(("GAP", no_auth, "IAM is not enforced: any credentials work, no policy is evaluated"))

    # HyperPod: present and InService, but thinner than the real API.
    d = sm.describe_cluster(ClusterName=laptop.HYPERPOD)
    res.append(("SHAPE", d["ClusterStatus"] == "InService" and bool(d["InstanceGroups"]),
                "SageMaker DescribeCluster returns status + instance groups (panel 11)"))
    res.append(("GAP", "Orchestrator" not in d and "NodeRecovery" not in d,
                "HyperPod DescribeCluster omits Orchestrator and NodeRecovery"))
    return res


def real_vs_emulator(profile: str, region: str) -> int:
    """Read-only: describe-instance-types on the real account vs the emulator."""
    import boto3
    from comic import laptop
    real = instance_facts(boto3.Session(profile_name=profile, region_name=region).client("ec2"))
    laptop.activate()
    emu = instance_facts(boto3.client("ec2"))
    bad = 0
    for itype in DOCS:
        same = real.get(itype) == emu.get(itype)
        bad += not same
        print(f"{'SAME' if same else 'DIFF'}  {itype:14s} real={real.get(itype)}  emulator={emu.get(itype)}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="compare with YOUR real AWS account (read-only describe calls)")
    ap.add_argument("--profile")
    ap.add_argument("--region", default="us-east-2")
    args = ap.parse_args()
    if args.real:
        if not args.profile:
            ap.error("--real needs --profile (it is never inferred)")
        return real_vs_emulator(args.profile, args.region)

    import boto3
    from comic import laptop
    if not laptop.emulator_up():
        print("emulator not running: python -m comic.laptop up")
        return 1
    laptop.activate()
    results = check_facts(boto3.client("ec2")) + check_shapes_and_gaps()
    for kind, ok, msg in results:
        print(f"  {'OK ' if ok else 'XX '} {kind:5s} {msg}")
    failed = [r for r in results if not r[1]]
    print(f"{len(results) - len(failed)}/{len(results)} checks hold. "
          + ("SUCCESS" if not failed else "EMULATOR.md is out of date for the XX lines"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
