"""Panel 11 -- the job you submit: unchanged Ray Train code + HyperPod hang detection.

The script is plain Ray Train (it runs on a local Ray, DIY KubeRay, or HyperPod).
The only HyperPod-specific line is SageMakerLogMonitoring, which registers a
"log line stopped appearing" rule with HyperPod's per-node Job Monitoring
Agent; with action="cancel" the hung worker is killed and FailureConfig
restarts the group from the last checkpoint. Off HyperPod it returns a
non-fatal warning and training carries on.

Its dependency (toolkit-for-ray-on-sagemaker-ai) arrives via runtime_env pip
-- no image rebuild. Submit it with ./submit.sh.
"""

import os
import tempfile

import torch

import ray
import ray.train
import ray.train.torch
from ray.train import Checkpoint, FailureConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer


def train_func(config):
    from toolkit_for_ray_on_sagemaker_ai.log_monitoring import LogMonitorConfig, SageMakerLogMonitoring
    from comic.tiny_decoder import TinyDecoder, batch  # shipped via working_dir

    mon = SageMakerLogMonitoring(config=LogMonitorConfig(
        enabled=True,
        rules=[{
            "name": "training_progress", "type": "log_pattern", "enabled": True,
            "log_pattern": "Step \\d+",          # our progress line below
            "timeout_minutes": 10,               # absent this long -> hung
            "start_timeout_minutes": 30,         # allow model load at start
            "stop_pattern": "Training complete",
        }],
        action="cancel",                         # kill hung worker -> FailureConfig restarts
    )).start()
    rank = ray.train.get_context().get_world_rank()
    if rank == 0:
        res = mon.result if isinstance(mon.result, dict) else {"status": str(mon.result)}
        msg = str(res.get("message", ""))
        if "Could not reach monitoring service" in msg:  # off HyperPod: no per-node agent on :8889
            msg = "no HyperPod monitoring agent on this node (expected off HyperPod); training continues"
        print(f"[hyperpod] hang-detection registration: {res.get('status')} -- {msg[:120]}", flush=True)

    model = ray.train.torch.prepare_model(TinyDecoder())  # DDP across workers
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    start = 0
    if ckpt := ray.train.get_checkpoint():
        with ckpt.as_directory() as d:
            start = torch.load(os.path.join(d, "step.pt"))["step"] + 1
    for step in range(start, config["steps"]):
        ids = batch().to(ray.train.torch.get_device())
        loss = model(ids, labels=ids)
        loss.backward()
        opt.step()
        opt.zero_grad()
        if rank == 0:
            print(f"Step {step} loss {loss.item():.3f}", flush=True)
            with tempfile.TemporaryDirectory() as d:
                torch.save({"step": step}, os.path.join(d, "step.pt"))
                ray.train.report({"loss": loss.item()}, checkpoint=Checkpoint.from_directory(d))
        else:
            ray.train.report({"loss": loss.item()})
    if rank == 0:
        print("Training complete", flush=True)


if __name__ == "__main__":
    ray.init(address="auto")  # attach to the cluster `ray job submit` targeted
    result = TorchTrainer(
        train_func,
        train_loop_config={"steps": int(os.environ.get("STEPS", "5"))},
        scaling_config=ScalingConfig(num_workers=int(os.environ.get("NUM_WORKERS", "2")),
                                     use_gpu=os.environ.get("USE_GPU") == "1"),
        run_config=RunConfig(storage_path=os.environ.get("STORAGE_PATH", os.path.join(os.environ.get("COMIC_STATE_DIR", "/tmp/comic-snippets"), "hp-results")),
                             failure_config=FailureConfig(max_failures=3)),
    ).fit()
    print(f"SUCCESS metrics={result.metrics}")
