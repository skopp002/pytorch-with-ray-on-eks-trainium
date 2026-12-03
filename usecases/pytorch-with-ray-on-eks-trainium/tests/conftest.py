"""Shared fixtures: the laptop stack (AWS emulator + 3-node Ray), started once per session."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from comic import laptop  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "cluster: needs a Kubernetes API (opt-in laptop/k8s_up.sh)")
    config.addinivalue_line("markers", "notebook: executes the whole notebook (~5 min)")


@pytest.fixture(scope="session")
def stack():
    started = not laptop.ray_up()
    info = laptop.up()
    laptop.activate()                      # this process too: boto3 -> emulator, fake creds
    os.environ["PIP_IN_RUNTIME_ENV"] = "0"
    yield info
    if started and os.environ.get("KEEP", "0") != "1":
        laptop.down()


@pytest.fixture(scope="session")
def k8s(stack):
    if not laptop.k8s_reachable():
        pytest.skip("no Kubernetes API on the laptop (opt-in: laptop/k8s_up.sh)")
