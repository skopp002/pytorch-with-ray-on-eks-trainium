"""The real-AWS edition, checked without an AWS account.

Nothing here talks to real AWS: preflight runs against the laptop emulator (whose EC2
instance data is real AWS data -- see EMULATOR.md), with the two services moto doesn't
emulate (Pricing, Service Quotas) stubbed. The generated manifests are validated against
the KubeRay v1.4.0 CRD schema and eksctl's own JSON schema.
"""

import json
import os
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
    monkeypatch.setattr(realaws, "check_eksctl", lambda s: None)          # tested below, not the laptop's eksctl
    monkeypatch.setattr(realaws, "spot_prices", lambda s, types, az: {t: 0.5 for t in types})
    monkeypatch.setattr(realaws, "spot_scores", lambda s, types, az: {t: 9 for t in types})
    monkeypatch.setattr(realaws, "neuron_ami", lambda s: "ami-0neuron0000000000")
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
        # validator_for(...)(schema), not jsonschema.validate: eksctl >= 0.233's schema has $refs with '|' that fail
        # the metaschema's uri-reference check, although they resolve fine.
        jsonschema.validators.validator_for(schema)(schema).validate(yaml.safe_load(files["cluster.yaml"].read_text()))


def test_trainium_layout_comes_from_ec2_data(pre):
    s, p = pre()
    assert realaws.neuron_layout(p["info"]["trn2.3xlarge"]) == (1, 4)       # 1 chip x 8 cores / LNC=2
    trn = realaws.raycluster_trn(s, p)["spec"]["workerGroupSpecs"][0]
    env = {e["name"]: e["value"] for e in trn["template"]["spec"]["containers"][0]["env"]}
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1" and env["RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES"] == "1"
    assert trn["rayStartParams"]["resources"] == '\'{"neuron_cores": 4}\''   # single-quoted, as KubeRay emits it


def test_ray_start_keeps_the_resources_json_one_argument(pre):
    """KubeRay hands the pod `ray start ... --resources='{"neuron_cores": 4}'` in $KUBERAY_GEN_RAY_START_CMD.
    A bare `exec $VAR` would split the JSON at its space; the container must eval it."""
    s, p = pre()
    trn = realaws.raycluster_trn(s, p)["spec"]["workerGroupSpecs"][0]
    script = trn["template"]["spec"]["containers"][0]["args"][0]
    gen = f"ray start --resources={trn['rayStartParams']['resources']} --block"
    script = script.replace("pip install", "true").replace("eval exec", "eval printf '[%s]\\\\n'")
    out = subprocess.run(["bash", "-c", script], env={"KUBERAY_GEN_RAY_START_CMD": gen, "PATH": os.environ["PATH"]},
                         capture_output=True, text=True, check=True).stdout
    assert '[--resources={"neuron_cores": 4}]' in out.splitlines(), out


def test_spot_puts_accelerators_on_spot_in_private_subnets(pre):
    s, p = pre(spot=True, node_az="sa-east-1a")
    assert p["node_az"] == "sa-east-1a"
    ngs = {g["name"]: g for g in realaws.cluster_config(s, p)["managedNodeGroups"]}
    for name in ("gpu-workers", "trn-workers"):
        g = ngs[name]
        assert g["spot"] and "instanceType" not in g and g["privateNetworking"], g
        assert g["availabilityZones"] == ["sa-east-1a"]
    assert ngs["trn-workers"]["instanceTypes"] == ["trn2.3xlarge"]
    assert "spot" not in ngs["system"]                                       # the system node stays on-demand
    with pytest.raises(RuntimeError, match="does not offer"):
        pre(node_az="sa-east-1z")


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


def test_eksctl_too_old_for_the_k8s_version_is_refused(monkeypatch):
    class Out:
        stdout = "0.229.0-dev+489531af5.2026-07-01T23:39:06Z\n"
    monkeypatch.setattr(realaws.subprocess, "run", lambda *a, **k: Out)
    with pytest.raises(RuntimeError, match="too old"):
        realaws.check_eksctl(realaws.Settings(profile="x"))
    Out.stdout = "0.233.0\n"
    realaws.check_eksctl(realaws.Settings(profile="x"))


def test_trn_nodes_get_the_neuron_ami_not_eksctls_guess(pre):
    """eksctl gave trn2.3xlarge the STANDARD AL2023 AMI (no Neuron driver): the AMI must be pinned."""
    s, p = pre()
    ngs = {g["name"]: g for g in realaws.cluster_config(s, p)["managedNodeGroups"]}
    assert ngs["trn-workers"]["ami"] == "ami-0neuron0000000000" and ngs["trn-workers"]["amiFamily"] == "AmazonLinux2023"
    assert "ami" not in ngs["system"] and "ami" not in ngs["gpu-workers"]


def test_workers_wait_for_the_head_without_ray_in_their_image(pre):
    """KubeRay's injected wait-gcs-ready runs `ray health-check` in the Neuron image, which has no Ray."""
    s, p = pre()
    for rc in (realaws.raycluster_trn(s, p), realaws.raycluster_gpu(s, p)):
        init = rc["spec"]["workerGroupSpecs"][0]["template"]["spec"]["initContainers"]
        assert [c["name"] for c in init] == ["wait-for-head"] and "ray " not in " ".join(init[0]["command"])
        assert f"{rc['metadata']['name']}-head-svc" in init[0]["command"][-1]
    assert "env[0].name=ENABLE_INIT_CONTAINER_INJECTION" in realaws.KUBERAY_ENV


def test_disabling_a_cluster_removes_its_old_manifest(pre):
    s, p = pre()
    realaws.write_manifests(s, p)
    assert (realaws.STATE / "raycluster-gpu.yaml").exists()
    s2, p2 = pre(enable_gpu=False)
    realaws.write_manifests(s2, p2)
    assert not (realaws.STATE / "raycluster-gpu.yaml").exists() and (realaws.STATE / "raycluster-trn.yaml").exists()


def test_job_targets_the_cluster_it_was_given(monkeypatch, tmp_path):
    """The Ray CLI prefers RAY_ADDRESS over --address; env() sets it to the GPU cluster."""
    monkeypatch.setattr(realaws, "STATE", tmp_path)
    seen = {}
    def fake_sh(cmd, env, **kw):
        seen.update(cmd=cmd, env=env)
        return "Job 'x' succeeded\nSUCCESS"
    import comic.run
    monkeypatch.setattr(comic.run, "sh", fake_sh)
    realaws.job(realaws.Settings(profile="p", bucket="b"), ["python", "x.py"], address="http://127.0.0.1:8266")
    assert seen["env"]["RAY_ADDRESS"] == seen["env"]["RAY_API_SERVER_ADDRESS"] == "http://127.0.0.1:8266"
    assert seen["cmd"][seen["cmd"].index("--address") + 1] == "http://127.0.0.1:8266"


def test_real_notebook_is_trainium_only_and_skips_gpu_panels():
    """Defaults = the Trainium path that ran on AWS; every GPU-only cell prints a skip note instead of failing."""
    import ast
    cells = [c.source for c in nbformat.read(ROOT / "who-really-runs-your-training-job.ipynb", 4).cells
             if c.cell_type == "code"]
    for src in cells:
        ast.parse(src)                                                    # the re-indented cells still parse
    settings = next(c for c in cells if "ENABLE_GPU       =" in c)
    assert "ENABLE_GPU       = False" in settings and 'REGION           = "ap-southeast-4"' in settings
    gpu_markers = ("GPUS_PER_NODE)", "TOTAL_GPUS)", "--use-gpu", '"ray-gpu"},', "entrypoint_num_gpus=2",
                   "02_ml_engineer_logs_in", "08_tasks_and_actors", "09_ray_serve")
    for src in cells:
        if any(m in src for m in gpu_markers) and "port_forward" not in src:
            assert src.startswith("if not ENABLE_GPU:\n    gpu_skipped("), src[:200]
    assert not any("assert ENABLE_GPU" in c for c in cells)
