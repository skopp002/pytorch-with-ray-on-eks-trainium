"""The real-AWS edition, checked without an AWS account.

Nothing here talks to real AWS: preflight runs against the laptop emulator (whose EC2
instance data is real AWS data -- see EMULATOR.md), with the two services moto doesn't
emulate (Pricing, Service Quotas) stubbed. The generated manifests are validated against
the KubeRay v1.4.0 CRD schema and eksctl's own JSON schema.
"""

import json
import shutil
import subprocess
from pathlib import Path

import jsonschema
import nbformat
import pytest
import yaml

from comic import realaws

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def pre(stack, monkeypatch, tmp_path):
    monkeypatch.setattr(realaws, "STATE", tmp_path)
    monkeypatch.setattr(realaws, "hourly_prices", lambda s, types: {t: 1.0 for t in types})
    monkeypatch.setattr(realaws, "check_quotas", lambda s, info: {})
    def make(region="sa-east-1", **kw):   # EC2 offerings: trn2.3xlarge + g5.12xlarge share sa-east-1a
        s = realaws.Settings(profile="default", region=region, **kw)   # laptop creds file -> emulator
        return s, realaws.preflight(s)
    return make


@pytest.mark.parametrize("size", ["small", "comic"])
def test_preflight_and_manifests(pre, size):
    from tools import validate_manifests as vm
    region = {"small": "sa-east-1", "comic": "us-east-2"}[size]
    s, p = pre(size=size, region=region)
    assert p["account"] == "123456789012" and s.bucket == f"comic-ray-123456789012-{region}"
    assert p["node_az"] in p["cluster_azs"] and len(p["cluster_azs"]) >= 2
    files = realaws.write_manifests(s, p)
    for name in ("raycluster-gpu.yaml", "raycluster-trn.yaml"):
        jsonschema.validate(yaml.safe_load(files[name].read_text()), vm.crd_schema("ray.io/v1", "RayCluster"))
    if shutil.which("eksctl"):
        schema = json.loads(subprocess.run(["eksctl", "utils", "schema"], capture_output=True, text=True).stdout)
        jsonschema.validate(yaml.safe_load(files["cluster.yaml"].read_text()), schema)


def test_trainium_layout_comes_from_ec2_data(pre):
    s, p = pre()
    assert realaws.neuron_layout(p["info"]["trn2.3xlarge"]) == (1, 4)       # 1 chip x 8 cores / LNC=2
    trn = realaws.raycluster_trn(s, p)["spec"]["workerGroupSpecs"][0]
    env = {e["name"]: e["value"] for e in trn["template"]["spec"]["containers"][0]["env"]}
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1" and env["RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES"] == "1"
    assert '\\"neuron_cores\\": 4' in trn["rayStartParams"]["resources"]


def test_only_accelerators_you_enable(pre):
    s, p = pre(enable_trainium=False)
    assert "trn" not in s.groups and "raycluster-trn.yaml" not in realaws.write_manifests(s, p)


def test_real_env_never_carries_the_emulator_or_your_default_kubeconfig(stack):
    e = realaws.env(realaws.Settings(profile="someone"))
    assert "AWS_ENDPOINT_URL" not in e and "AWS_ACCESS_KEY_ID" not in e and "COMIC_LAPTOP" not in e
    assert e["AWS_PROFILE"] == "someone" and e["KUBECONFIG"].endswith(".state/real/kubeconfig")


def test_real_notebook_in_sync_and_gated():
    import importlib.util
    spec = importlib.util.spec_from_file_location("brn", ROOT / "tools" / "build_real_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    want = [c.source for c in mod.build().cells]
    have = [c.source for c in nbformat.read(ROOT / "who-really-runs-your-training-job.ipynb", 4).cells]
    assert have == want, "stale: run python tools/build_real_notebook.py"
    src = "\n".join(want)
    assert 'CREATE_CLUSTER   = False' in src and 'PROFILE          = ""' in src      # ships safe
    create = next(c for c in want if "realaws.create_cluster(S)" in c)
    assert create.index("assert CREATE_CLUSTER") < create.index("create_cluster(S)")
    assert "CONFIRM_ACCOUNT == PRE" in create


def test_preflight_refuses_a_region_without_a_shared_az(pre):
    with pytest.raises(RuntimeError, match="no single AZ"):
        pre(region="us-east-2")              # no trn2.3xlarge there in EC2's offering data
