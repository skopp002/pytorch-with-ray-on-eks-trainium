"""Panel 7 -- Ray steps in: same FSDP model, but Ray runs (and survives) the job.

You only write ``train_func``. Ray Train's TorchTrainer starts one worker per
accelerator (here: per CPU slot), wires up the torch process group, and
``FailureConfig(max_failures=...)`` restarts the worker group from the latest
reported checkpoint when a worker dies -- the thing plain DDP/FSDP can't do
(compare panel 6).

    # laptop (starts a local Ray, or attaches to one from `ray start --head`):
    python ray_train_fsdp.py --kill-worker 1 --kill-at-step 60

    # laptop stack (python -m comic.laptop up): checkpoints go to S3 in the AWS emulator
    python ray_train_fsdp.py --storage-path s3://comic-ray-ckpt/ray-results

    # on the EKS RayCluster (raycluster.yaml), checkpoints to real S3 via the pod's IAM role:
    ray job submit --address http://localhost:8265 --working-dir ../.. -- \
        python panels/07_ray_steps_in/ray_train_fsdp.py --use-gpu --num-workers 8 \
        --storage-path s3://<bucket>/ray-results

--kill-worker crashes one worker once (a marker file keeps it from crashing
again after the restart), so you see: crash -> group re-formed -> resume from
the last checkpoint step, not from step 0.
"""

import argparse
import os
import sys
import tempfile
import time

import torch

import ray
import ray.train
import ray.train.torch
from ray.train import Checkpoint, CheckpointConfig, FailureConfig, RunConfig, ScalingConfig
from ray.train.torch import TorchTrainer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from comic import storage  # noqa: E402
from comic.tiny_decoder import TinyDecoder, batch  # noqa: E402

STATE_DIR = os.environ.get("COMIC_STATE_DIR", "/tmp/comic-snippets")
DEFAULT_STORAGE = (f"s3://{os.environ['COMIC_BUCKET']}/ray-results" if os.environ.get("COMIC_BUCKET")
                   else os.path.join(STATE_DIR, "ray-results"))


def train_func(config):
    # These imports run on the worker processes.
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions, get_state_dict, set_state_dict)
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    ctx = ray.train.get_context()
    rank, world = ctx.get_world_rank(), ctx.get_world_size()
    device = ray.train.torch.get_device()  # cuda:N on GPU workers, cpu here
    # Ray already called init_process_group for us -- no MASTER_ADDR, no torchrun.
    mesh = init_device_mesh(device.type, (world,))

    torch.manual_seed(0)
    model = TinyDecoder().to(device)  # swap in the 8B model on GPUs
    for blk in model.blocks:
        fully_shard(blk, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    full = StateDictOptions(full_state_dict=True, cpu_offload=True)

    # ---- resume: Ray hands back the latest checkpoint after a restart ----
    start = 0
    ckpt = ray.train.get_checkpoint()
    if ckpt:
        with ckpt.as_directory() as d:
            state = torch.load(os.path.join(d, "state.pt"), weights_only=False)
        set_state_dict(model, opt, model_state_dict=state["model"],
                       optim_state_dict=state["optim"], options=full)
        start = state["step"] + 1
        if rank == 0:
            print(f"[ray-train] RESUMED from checkpoint at step {state['step']}", flush=True)

    g = torch.Generator().manual_seed(1000 + rank)
    for step in range(start, config["steps"]):
        marker = os.path.join(config["state_dir"], "worker_already_crashed")
        if rank == config["kill_worker"] and step == config["kill_at_step"] and not os.path.exists(marker):
            open(marker, "w").close()
            # Ray Train's controller polls workers every 2s and registers a
            # checkpoint once it has collected it; wait one poll so the demo
            # always resumes from the latest one. (A real crash can lose the
            # reports made since the last poll -> resume from the one before.)
            time.sleep(5)
            print(f"[ray-train] worker {rank} died at step {step} (simulated)", flush=True)
            os._exit(1)

        ids = batch(generator=g).to(device)
        loss = model(ids, labels=ids)
        loss.backward()
        opt.step()
        opt.zero_grad()

        metrics = {"step": step, "loss": loss.item()}
        if (step + 1) % config["ckpt_every"] and step != config["steps"] - 1:
            continue  # checkpoint (and report) every ckpt_every steps
        # Gather the full (unsharded) state -- a collective, so every rank calls it.
        msd, osd = get_state_dict(model, opt, options=full)
        if rank == 0:
            with tempfile.TemporaryDirectory() as d:
                torch.save({"model": msd, "optim": osd, "step": step}, os.path.join(d, "state.pt"))
                # Ray uploads the dir to storage_path (local disk or s3://).
                ray.train.report(metrics, checkpoint=Checkpoint.from_directory(d))
            print(f"[ray-train] step {step} loss {loss.item():.3f}", flush=True)
        else:
            ray.train.report(metrics)
        dist.barrier()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--kill-worker", type=int, default=-1)
    p.add_argument("--kill-at-step", type=int, default=60)
    p.add_argument("--max-failures", type=int, default=2)
    p.add_argument("--storage-path", default=DEFAULT_STORAGE)
    # Ray Train resumes an existing run with the same name in storage_path,
    # so default to a fresh name per launch. Reuse a name to resume a run.
    p.add_argument("--name", default=time.strftime("support-assistant-ft-%Y%m%d-%H%M%S"))
    args = p.parse_args()

    os.makedirs(STATE_DIR, exist_ok=True)
    marker = os.path.join(STATE_DIR, "worker_already_crashed")
    if os.path.exists(marker):
        os.remove(marker)
    if sys.platform == "darwin":  # laptop run: keep gloo on loopback
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    # py_modules ships the comic package (the model) to every Ray Train worker.
    ray.init(runtime_env={
        "py_modules": [os.path.join(ROOT, "comic")],
        "env_vars": {k: os.environ[k] for k in ["GLOO_SOCKET_IFNAME"] if k in os.environ},
    })
    # s3://... -> a pyarrow S3 filesystem (the emulator on the laptop, real S3 on EKS).
    filesystem, storage_path = storage.split(args.storage_path)

    trainer = TorchTrainer(
        train_func,
        train_loop_config={
            "steps": args.steps, "ckpt_every": args.ckpt_every, "kill_worker": args.kill_worker,
            "kill_at_step": args.kill_at_step, "state_dir": STATE_DIR,
        },
        # One worker per GPU on the cluster; per CPU slot on a laptop.
        scaling_config=ScalingConfig(num_workers=args.num_workers, use_gpu=args.use_gpu),
        run_config=RunConfig(
            name=args.name,
            storage_path=storage_path,       # bucket/prefix (S3) or a local directory
            storage_filesystem=filesystem,   # None -> local disk
            failure_config=FailureConfig(max_failures=args.max_failures),
            checkpoint_config=CheckpointConfig(num_to_keep=2),
        ),
    )
    result = trainer.fit()
    print(f"[ray-train] DONE. final metrics={result.metrics}", flush=True)
    print(f"[ray-train] latest checkpoint: {result.checkpoint.path}", flush=True)

    # Panel 9 loads this checkpoint into Ray Serve replicas.
    uri = result.checkpoint.path
    if filesystem is not None and not uri.startswith("s3://"):
        uri = "s3://" + uri
    print(f"[ray-train] checkpoint URI for Ray Serve: {uri}", flush=True)
    with open(os.path.join(STATE_DIR, "latest_checkpoint"), "w") as f:
        f.write(uri)


if __name__ == "__main__":
    main()
