"""comic/aws.py and the notebook, checked without an AWS account.

Nothing here talks to AWS: preflight's EC2/EKS calls are answered from real answers recorded in an
account (tests/data/aws_facts.json, tools/record_aws_facts.py); prices, quotas, Spot data and the
Neuron AMI lookup are stubbed. The generated manifests are validated against
the KubeRay v1.4.0 CRD schema and eksctl's own JSON schema.
"""

import json
import re
import os
import shutil
import subprocess
from pathlib import Path

import jsonschema
import nbformat
import pytest
import yaml

from comic import aws

ROOT = Path(__file__).resolve().parent.parent
REAL_WHICH = shutil.which          # the `pre` fixture fakes shutil.which for preflight's tool check


@pytest.mark.parametrize("size", ["small", "comic"])
def test_preflight_and_manifests(pre, size):
    from tools import validate_manifests as vm
    region = {"small": "sa-east-1", "comic": "us-east-2"}[size]
    s, p = pre(size=size, region=region)
    assert p["account"] == "111122223333" and s.bucket == f"comic-ray-111122223333-{region}"
    assert p["node_az"] in p["cluster_azs"] and len(p["cluster_azs"]) >= 2
    files = aws.write_manifests(s, p)
    for name in ("raycluster-gpu.yaml", "raycluster-trn.yaml"):
        jsonschema.validate(yaml.safe_load(files[name].read_text()), vm.crd_schema("ray.io/v1", "RayCluster"))
    if REAL_WHICH("eksctl"):
        schema = json.loads(subprocess.run(["eksctl", "utils", "schema"], capture_output=True, text=True).stdout)
        # validator_for(...)(schema), not jsonschema.validate: eksctl >= 0.233's schema has $refs with '|' that fail
        # the metaschema's uri-reference check, although they resolve fine.
        jsonschema.validators.validator_for(schema)(schema).validate(yaml.safe_load(files["cluster.yaml"].read_text()))


def test_trainium_layout_comes_from_ec2_data(pre):
    s, p = pre()
    assert aws.neuron_layout(p["info"]["trn2.3xlarge"]) == (1, 4)       # 1 chip x 8 cores / LNC=2
    trn = aws.raycluster_trn(s, p)["spec"]["workerGroupSpecs"][0]
    env = {e["name"]: e["value"] for e in trn["template"]["spec"]["containers"][0]["env"]}
    assert env["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1" and env["RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES"] == "1"
    assert trn["rayStartParams"]["resources"] == '\'{"neuron_cores": 4}\''   # single-quoted, as KubeRay emits it


def test_ray_start_keeps_the_resources_json_one_argument(pre):
    """KubeRay hands the pod `ray start ... --resources='{"neuron_cores": 4}'` in $KUBERAY_GEN_RAY_START_CMD.
    A bare `exec $VAR` would split the JSON at its space; the container must eval it."""
    s, p = pre()
    trn = aws.raycluster_trn(s, p)["spec"]["workerGroupSpecs"][0]
    script = trn["template"]["spec"]["containers"][0]["args"][0]
    gen = f"ray start --resources={trn['rayStartParams']['resources']} --block"
    script = script.replace("pip install", "true").replace("eval exec", "eval printf '[%s]\\\\n'")
    out = subprocess.run(["bash", "-c", script], env={"KUBERAY_GEN_RAY_START_CMD": gen, "PATH": os.environ["PATH"]},
                         capture_output=True, text=True, check=True).stdout
    assert '[--resources={"neuron_cores": 4}]' in out.splitlines(), out


def test_spot_puts_accelerators_on_spot_in_private_subnets(pre):
    s, p = pre(spot=True, node_az="sa-east-1a")
    assert p["node_az"] == "sa-east-1a"
    ngs = {g["name"]: g for g in aws.cluster_config(s, p)["managedNodeGroups"]}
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
    assert "trn" not in s.groups and "raycluster-trn.yaml" not in aws.write_manifests(s, p)


def test_real_env_drops_ambient_aws_settings_and_your_default_kubeconfig(monkeypatch):
    for k, v in {"AWS_ENDPOINT_URL": "http://127.0.0.1:4566", "AWS_ACCESS_KEY_ID": "x", "KUBECONFIG": "~/.kube/config",
                 "RAY_ADDRESS": "http://elsewhere:8265"}.items():
        monkeypatch.setenv(k, v)
    e = aws.env(aws.Settings(profile="someone"))
    assert "AWS_ENDPOINT_URL" not in e and "AWS_ACCESS_KEY_ID" not in e and e["RAY_ADDRESS"] == "http://127.0.0.1:8265"
    assert e["AWS_PROFILE"] == "someone" and e["KUBECONFIG"].endswith(".state/aws/kubeconfig")


def _builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("brn", ROOT / "tools" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _part_cells(code_only=True):
    """Every cell source of the Part 1 and Part 2 notebooks, as committed (Settings at their safe values)."""
    from tools.redact_notebook import safe_settings
    return [safe_settings(c.source) for part in (1, 2)
            for c in nbformat.read(ROOT / _builder().PARTS[part]["file"], 4).cells
            if c.cell_type == "code" or not code_only]


@pytest.mark.parametrize("part", [1, 2])
def test_part_notebooks_in_sync_and_gated(part):
    from tools.redact_notebook import safe_settings
    mod = _builder()
    want = [c.source for c in mod.build(part).cells]
    have = [safe_settings(c.source) for c in nbformat.read(ROOT / mod.PARTS[part]["file"], 4).cells]
    assert have == want, "stale: run python tools/build_notebook.py"
    src = "\n".join(want)
    # ships runnable: Run All creates (or reuses) the cluster and leaves it up for the next part
    assert 'CREATE_CLUSTER   = True ' in src and 'TEARDOWN_AT_END  = False' in src and "CONFIRM_ACCOUNT" not in src and 'PROFILE          = "default"' in src
    create = next(c for c in want if "aws.create_cluster(S)" in c)
    assert create.index("assert CREATE_CLUSTER") < create.index("create_cluster(S)")


def test_preflight_refuses_a_region_without_a_shared_az(pre):
    with pytest.raises(RuntimeError, match="no single AZ"):
        pre(region="us-east-2")              # recorded: no AZ in us-east-2 offers trn2.3xlarge


def test_eksctl_too_old_for_the_k8s_version_is_refused(monkeypatch):
    class Out:
        stdout = "0.229.0-dev+489531af5.2026-07-01T23:39:06Z\n"
    monkeypatch.setattr(aws.subprocess, "run", lambda *a, **k: Out)
    with pytest.raises(RuntimeError, match="too old"):
        aws.check_eksctl(aws.Settings(profile="x"))
    Out.stdout = "0.233.0\n"
    aws.check_eksctl(aws.Settings(profile="x"))


def test_trn_nodes_get_the_neuron_ami_not_eksctls_guess(pre):
    """eksctl gave trn2.3xlarge the STANDARD AL2023 AMI (no Neuron driver): the AMI must be pinned."""
    s, p = pre()
    ngs = {g["name"]: g for g in aws.cluster_config(s, p)["managedNodeGroups"]}
    assert ngs["trn-workers"]["ami"] == "ami-0neuron0000000000" and ngs["trn-workers"]["amiFamily"] == "AmazonLinux2023"
    assert "ami" not in ngs["system"] and "ami" not in ngs["gpu-workers"]


def test_trainium_cluster_can_serve_too(pre):
    """Panel 9 runs Serve replicas on ray-trn: its pods install ray[serve], like ray-gpu's."""
    s, p = pre()
    rc = aws.raycluster_trn(s, p)["spec"]
    for spec in (rc["headGroupSpec"], rc["workerGroupSpecs"][0]):
        assert "ray[default,train,serve]==" in spec["template"]["spec"]["containers"][0]["args"][0]


def test_create_recreates_pods_of_a_raycluster_whose_spec_changed(monkeypatch, tmp_path):
    """KubeRay leaves running pods on the old template: an `apply` that says `configured` deletes them."""
    calls = []
    def fake_run(s, cmd, **kw):
        calls.append(cmd)
        return "raycluster.ray.io/ray-trn configured" if cmd[:2] == ["kubectl", "apply"] else ""
    monkeypatch.setattr(aws, "run", fake_run)
    monkeypatch.setattr(aws, "_wait_pods_ready", lambda s, rc: calls.append(["ready", rc]))
    monkeypatch.setattr(aws, "STATE", tmp_path)
    aws.apply_rayclusters(aws.Settings(profile="p"), [("ray-trn", "raycluster-trn.yaml")])
    assert ["kubectl", "delete", "pods", "-l", "ray.io/cluster=ray-trn", "--wait=true"] in calls
    assert calls[-1] == ["ready", "ray-trn"]
    calls.clear()                                   # unchanged spec: the running pods are left alone
    monkeypatch.setattr(aws, "run", lambda s, cmd, **kw: calls.append(cmd) or "raycluster.ray.io/ray-trn unchanged")
    aws.apply_rayclusters(aws.Settings(profile="p"), [("ray-trn", "raycluster-trn.yaml")])
    assert not any("delete" in c for c in calls) and ["ready", "ray-trn"] not in calls


def test_workers_wait_for_the_head_without_ray_in_their_image(pre):
    """KubeRay's injected wait-gcs-ready runs `ray health-check` in the Neuron image, which has no Ray."""
    s, p = pre()
    for rc in (aws.raycluster_trn(s, p), aws.raycluster_gpu(s, p)):
        init = rc["spec"]["workerGroupSpecs"][0]["template"]["spec"]["initContainers"]
        assert [c["name"] for c in init] == ["wait-for-head"] and "ray " not in " ".join(init[0]["command"])
        assert f"{rc['metadata']['name']}-head-svc" in init[0]["command"][-1]
    assert "env[0].name=ENABLE_INIT_CONTAINER_INJECTION" in aws.KUBERAY_ENV


def test_disabling_a_cluster_removes_its_old_manifest(pre):
    s, p = pre()
    aws.write_manifests(s, p)
    assert (aws.STATE / "raycluster-gpu.yaml").exists()
    s2, p2 = pre(enable_gpu=False)
    aws.write_manifests(s2, p2)
    assert not (aws.STATE / "raycluster-gpu.yaml").exists() and (aws.STATE / "raycluster-trn.yaml").exists()


def test_job_targets_the_cluster_it_was_given(monkeypatch, tmp_path):
    """The Ray CLI prefers RAY_ADDRESS over --address; env() sets it to the GPU cluster."""
    monkeypatch.setattr(aws, "STATE", tmp_path)
    seen = {}
    def fake_sh(cmd, env, **kw):
        seen.update(cmd=cmd, env=env)
        return "Job 'x' succeeded\nSUCCESS"
    import comic.run
    monkeypatch.setattr(comic.run, "sh", fake_sh)
    monkeypatch.setattr(aws, "_answers", lambda port: True)
    aws.job(aws.Settings(profile="p", bucket="b"), ["python", "x.py"], address="http://127.0.0.1:8266")
    assert seen["env"]["RAY_ADDRESS"] == seen["env"]["RAY_API_SERVER_ADDRESS"] == "http://127.0.0.1:8266"
    assert seen["cmd"][seen["cmd"].index("--address") + 1] == "http://127.0.0.1:8266"


def test_job_restarts_a_dead_port_forward_and_shows_why_it_failed(monkeypatch, tmp_path):
    """kubectl port-forward dies quietly; job() restarts it. A failure prints the unfiltered tail, not just keep= lines."""
    import pytest
    import comic.run
    monkeypatch.setattr(aws, "STATE", tmp_path)
    monkeypatch.setattr(aws, "_answers", lambda port: False)
    restarted = []
    monkeypatch.setattr(aws, "port_forward", lambda s, rc, ports: restarted.append((rc, ports)))
    monkeypatch.setitem(aws._FORWARDS, 8266, ("ray-trn", {8266: 8265, 8081: 8080}))
    monkeypatch.setattr(comic.run, "sh", lambda cmd, env, **kw: "Traceback ...\nImportError: no module named x")
    with pytest.raises(RuntimeError, match="ImportError: no module named x"):
        aws.job(aws.Settings(profile="p", bucket="b"), ["python", "x.py"], address="http://127.0.0.1:8266")
    assert restarted == [("ray-trn", {8266: 8265, 8081: 8080})]
    with pytest.raises(RuntimeError, match="re-run the port-forward cell"):        # never forwarded in this kernel
        aws.job(aws.Settings(profile="p", bucket="b"), ["python", "x.py"], address="http://127.0.0.1:9999")


def test_part_notebooks_are_trainium_only_and_skip_gpu_panels():
    """Defaults = the Trainium path that ran on AWS; every GPU-only cell prints a skip note instead of failing."""
    import ast
    cells = _part_cells()
    for src in cells:
        ast.parse(src)                                                    # the re-indented cells still parse
    settings = next(c for c in cells if "ENABLE_GPU       =" in c)
    assert "ENABLE_GPU       = False" in settings and 'REGION           = "ap-southeast-4"' in settings
    gpu_markers = ("GPUS_PER_NODE)", "TOTAL_GPUS)", "--use-gpu", '"ray-gpu"},', "entrypoint_num_gpus=2",
                   '{"MODEL_URI": CKPT}')
    for panel in ("02_ml_engineer_logs_in", "03_meet_the_layers", "08_tasks_and_actors"):   # no GPU needed: ray-trn
        src = next(c for c in cells if panel in c)
        assert "TRN_ADDR" in src and not src.startswith("if not ENABLE_GPU:"), src[:200]
    # Part 2 serves on Trainium by default: panel 12's checkpoint, on ray-trn, replicas on NeuronCores
    serve = next(c for c in cells if '"--device", "neuron"' in c)
    assert serve.startswith("if ENABLE_TRAINIUM:") and "address=TRN_ADDR" in serve and '"trn-results/"' in serve
    train = next(c for c in cells if "ray_on_trainium.py" in c)
    assert train.index("aws.job(") < train.index('TRN_CKPT = aws.latest_checkpoint(S, "trn-results/")')
    for src in cells:
        if any(m in src for m in gpu_markers) and "port_forward" not in src:
            assert src.startswith("if not ENABLE_GPU:\n    gpu_skipped("), src[:200]
    assert not any("assert ENABLE_GPU" in c for c in cells)


def test_every_sh_call_in_the_notebook_passes_env():
    """comic.run.sh needs env= (the real account's env): a cell without it fails mid-run with a TypeError."""
    import ast
    import importlib.util
    mod = _builder()
    missing = []
    for cell in (c for part in mod.PARTS for c in mod.build(part).cells):
        if cell.cell_type != "code":
            continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sh" \
                    and not any(k.arg == "env" for k in node.keywords):
                missing.append(ast.get_source_segment(cell.source, node)[:100])
    assert not missing, missing


def test_series_splits_the_panels_by_topic():
    """Part 1 = training (1-8, 11, 12), Part 2 = inference (9, 10, 13): every panel exactly once, in that order."""
    mod = _builder()
    assert mod.PARTS[1]["panels"] == [1, 2, 3, 4, 5, 6, 7, 8, 11, 12] and mod.PARTS[2]["panels"] == [9, 10, 13]
    for part, P in mod.PARTS.items():
        heads = [int(m) for c in nbformat.read(ROOT / P["file"], 4).cells
                 for m in re.findall(r"^---\n## (\d+) · ", c.source)]
        assert heads == P["panels"], (part, heads)
