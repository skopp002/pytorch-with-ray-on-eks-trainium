"""Re-record the real EC2/EKS answers the offline tests use (tests/data/aws_facts.json). Read-only calls only.

    .venv/bin/python tools/record_aws_facts.py --profile <profile>

Records instance-type facts (vCPU, memory, GPU, Neuron, network/EFA) and AZ offerings for the instance types in
comic.realaws.SIZES, in the regions the tests use, plus the EKS versions each region offers. No account data.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from comic.realaws import SIZES  # noqa: E402

REGIONS = ("ap-southeast-4", "sa-east-1", "us-east-2")      # the default region + the two the tests compare
KEEP = ("InstanceType", "VCpuInfo", "MemoryInfo", "GpuInfo", "NeuronInfo", "NetworkInfo", "ProcessorInfo")


def main() -> None:
    import boto3
    from botocore.exceptions import ClientError

    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()
    types = sorted({t for size in SIZES.values() for t, _ in size.values()})
    out = {"recorded": datetime.date.today().isoformat(),
           "note": "Real EC2/EKS answers for preflight, recorded read-only. Re-record with tools/record_aws_facts.py.",
           "instance_types": {}, "offerings": {}, "eks_versions": {}}
    for region in REGIONS:
        session = boto3.Session(profile_name=args.profile, region_name=region)
        ec2 = session.client("ec2")
        for t in types:
            if t not in out["instance_types"]:
                try:
                    it = ec2.describe_instance_types(InstanceTypes=[t])["InstanceTypes"][0]
                    out["instance_types"][t] = {k: it[k] for k in KEEP if k in it}
                except ClientError:
                    pass                                   # not sold in this region; another region has it
        out["offerings"][region] = {t: sorted(o["Location"] for o in ec2.describe_instance_type_offerings(
            LocationType="availability-zone", Filters=[{"Name": "instance-type", "Values": [t]}])["InstanceTypeOfferings"])
            for t in types}
        out["eks_versions"][region] = sorted(v["clusterVersion"] for v in
                                             session.client("eks").describe_cluster_versions()["clusterVersions"])
    path = ROOT / "tests" / "data" / "aws_facts.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(out['instance_types'])} instance types, {len(REGIONS)} regions")


if __name__ == "__main__":
    main()
