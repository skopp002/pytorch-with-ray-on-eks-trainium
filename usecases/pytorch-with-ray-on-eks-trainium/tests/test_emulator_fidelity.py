"""The emulator claims in EMULATOR.md, checked. Fails if moto's behaviour drifts from the doc."""

import boto3
import pytest

from tools import check_emulator_fidelity as fid


def test_instance_facts_match_aws_docs(stack):
    for kind, ok, msg in fid.check_facts(boto3.client("ec2")):
        assert ok, msg


@pytest.mark.parametrize("i", range(7))
def test_shapes_and_documented_gaps(stack, i, _results=[]):
    if not _results:
        _results.extend(fid.check_shapes_and_gaps())
    kind, ok, msg = _results[i]
    assert ok, f"{kind}: {msg} -- update EMULATOR.md"
