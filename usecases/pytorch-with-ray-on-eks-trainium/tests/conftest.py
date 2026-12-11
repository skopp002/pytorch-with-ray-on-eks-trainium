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
    from comic import realaws
    monkeypatch.setattr(realaws, "_boto", lambda s, service, region=None: RecordedAws(service, region or s.region))
    return FACTS
