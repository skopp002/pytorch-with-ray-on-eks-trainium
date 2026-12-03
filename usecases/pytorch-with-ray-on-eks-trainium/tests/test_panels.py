"""Every panel, on the laptop stack, asserting the claim the comic makes (not just 'it ran').

    .venv/bin/python -m pytest -q tests               # ~4 min; panels 1 and 4 skip without k8s
    KEEP=1 .venv/bin/python -m pytest -q tests        # leave the laptop stack running afterwards
"""

import boto3
import pytest

from comic import laptop
from comic.run import sh

TORCHRUN = ["torchrun", "--master-addr", "127.0.0.1"]


@pytest.mark.cluster
def test_01_devops_handoff(k8s):
    assert "handoff complete" in sh("panels/01_racks_go_in/check_handoff.sh", quiet=True)


def test_02_one_submit_reaches_every_node(stack):
    out = sh("panels/02_ml_engineer_logs_in/submit.sh", quiet=True)
    for node in ("head", "gpu-worker-0", "trn-worker-0"):
        assert f"ran on node {node}" in out


def test_03_each_layer_answers_its_own_question(stack):
    out = sh("panels/03_meet_the_layers/who_owns_what.py", quiet=True)
    assert "'nvidia.com/gpu': 8" in out and "'aws.amazon.com/neuron': 16" in out   # Kubernetes
    assert "transformer blocks" in out                                            # PyTorch
    assert "neuron_cores=8" in out and "GPU=2" in out                             # Ray


@pytest.mark.cluster
def test_04_control_plane(k8s):
    sh("panels/04_kubernetes_sets_the_table/inspect_control_plane.sh", quiet=True)


def test_05_eks_control_plane_is_an_endpoint(stack):
    out = sh("panels/05_eks_runs_the_brain/eks_brain.sh", quiet=True)
    assert ".eks.amazonaws.com" in out and "no API server / etcd section" in out
    reservations = boto3.client("ec2").describe_instances(
        Filters=[{"Name": "tag:eks:cluster-name", "Values": [laptop.CLUSTER]}])["Reservations"]
    types = {i["InstanceType"] for r in reservations for i in r["Instances"]}
    assert types == {"m7i.xlarge", "p5.48xlarge", "trn2.48xlarge"}                # workers only


def test_06_fsdp_shards_across_ranks(stack):
    out = sh(TORCHRUN + ["--nproc-per-node", "4", "--master-port", "29520",
                         "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py"], quiet=True)
    assert "(~1/4)" in out


def test_06b_one_lost_rank_kills_the_job(stack):
    out = sh(TORCHRUN + ["--nproc-per-node", "4", "--master-port", "29521",
                         "panels/06_pytorch_wants_to_do_science/fsdp_torchrun.py",
                         "--kill-rank", "3", "--timeout-s", "15"], quiet=True, check=False)
    assert out.count("collective failed") == 3


def test_07_ray_train_survives_a_crash_and_checkpoints_to_s3(stack):
    out = sh(["panels/07_ray_steps_in/ray_train_fsdp.py", "--kill-worker", "1", "--kill-at-step", "60"],
             quiet=True, check=False)
    assert "worker 1 died" in out and "RESUMED from checkpoint" in out
    uri = out.split("URI for Ray Serve: ")[1].split()[0]
    bucket, key = uri[5:].split("/", 1)
    boto3.client("s3").head_object(Bucket=bucket, Key=key + "/state.pt")         # really in S3


def test_08_tasks_forget_actors_remember(stack):
    out = sh("panels/08_tasks_and_actors/tasks_and_actors.py", quiet=True)
    assert "steps=3" in out and "'steps': 1" in out


def test_09_serve_loads_checkpoint_and_autoscales(stack):
    out = sh("panels/09_ray_serve_takes_it_live/serve_chat.py", quiet=True)    # uses panel 7's checkpoint
    assert "one chat -> replica" in out and "answered by 1 replica" not in out


def test_10_llm_config_matches_rayservice(stack):
    out = sh(["panels/10_engine_inside_the_replica/serve_llm_engine.py", "--engine", "vllm", "--check"],
             quiet=True)
    assert "rayservice.yaml deploys the same LLMConfig" in out


def test_11_same_submit_on_hyperpod_path(stack):
    out = sh("panels/11_or_let_hyperpod_run_ray/submit.sh", quiet=True)
    assert "cluster hp-ray: InService" in out and "hang-detection registration" in out


def test_12_device_agnostic_ddp(stack):
    out = sh(TORCHRUN + ["--nproc-per-node", "2", "--master-port", "29522",
                         "panels/12_the_muscle_underneath/device_agnostic_train.py"], quiet=True)
    assert "all_reduce over gloo" in out


def test_12b_ray_pins_neuron_cores_per_worker(stack):
    out = sh("panels/12_the_muscle_underneath/ray_on_trainium.py", quiet=True)
    assert "NEURON_RT_VISIBLE_CORES=0,1" in out and "NEURON_RT_VISIBLE_CORES=2,3" in out


def test_13_whole_stack(stack):
    out = sh("panels/13_the_whole_stack/run_whole_stack.sh", quiet=True)
    assert "RESUMED from checkpoint" in out and "ray_serve_deployment_request_counter_total" in out


def test_manifests_match_crd_schemas(stack):
    out = sh("tools/validate_manifests.py", quiet=True)
    assert "FAIL" not in out
