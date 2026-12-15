"""Shared test setup: the use case's root on sys.path, and real AWS answers recorded for preflight."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FACTS = json.loads((ROOT / "tests" / "data" / "aws_facts.json").read_text())   # tools/record_aws_facts.py
ACCOUNT = "111122223333"                                                        # AWS's documentation account id


class RecordedAws:
    """Answers the read-only calls preflight makes, from EC2/EKS data recorded in a real account. Any other call
    fails loudly: these tests never reach AWS."""

    def __init__(self, service, region):
        self.service, self.region = service, region

    def get_caller_identity(self):
        return {"Account": ACCOUNT, "Arn": f"arn:aws:iam::{ACCOUNT}:role/tester"}

    def describe_instance_types(self, InstanceTypes):
        return {"InstanceTypes": [FACTS["instance_types"][t] for t in InstanceTypes]}

    def describe_instance_type_offerings(self, LocationType, Filters):
        (t,) = Filters[0]["Values"]
        return {"InstanceTypeOfferings": [{"InstanceType": t, "Location": az}
                                          for az in FACTS["offerings"][self.region][t]]}

    def describe_cluster_versions(self):
        return {"clusterVersions": [{"clusterVersion": v} for v in FACTS["eks_versions"][self.region]]}

    def __getattr__(self, name):
        raise AssertionError(f"{self.service}.{name} is not recorded: the offline tests must not call it")


@pytest.fixture
def recorded_aws(monkeypatch):
    from comic import aws
    monkeypatch.setattr(aws, "_boto", lambda s, service, region=None: RecordedAws(service, region or s.region))
    return FACTS


@pytest.fixture
def pre(recorded_aws, monkeypatch, tmp_path):
    """make(region=..., **settings) -> (Settings, preflight result), offline: recorded EC2 data, stubbed prices."""
    from comic import aws
    monkeypatch.setattr(aws, "STATE", tmp_path)
    monkeypatch.setattr(aws, "hourly_prices", lambda s, types: {t: 1.0 for t in types})
    monkeypatch.setattr(aws, "check_quotas", lambda s, info: {})
    monkeypatch.setattr(aws, "check_eksctl", lambda s: None)          # tested below, not this machine's eksctl
    monkeypatch.setattr(aws, "spot_prices", lambda s, types, az: {t: 0.5 for t in types})
    monkeypatch.setattr(aws, "spot_scores", lambda s, types, az: {t: 9 for t in types})
    monkeypatch.setattr(aws, "neuron_ami", lambda s: "ami-0neuron0000000000")
    monkeypatch.setattr(aws.shutil, "which", lambda tool: f"/usr/bin/{tool}")   # aws/eksctl/kubectl/helm "installed"
    def make(region="sa-east-1", **kw):   # recorded: trn2.3xlarge + g5.12xlarge share sa-east-1a and -1b
        s = aws.Settings(profile="default", region=region, **kw)
        return s, aws.preflight(s)
    return make
