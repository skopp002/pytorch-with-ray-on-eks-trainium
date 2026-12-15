"""Panel 12 -- Ray on Trainium: Ray counts NeuronCores the way Kubernetes counts devices.

Ask Ray Train for ``neuron_cores`` per worker and Ray places each worker on a
node that advertises them, exactly like ``GPU``:

    ScalingConfig(num_workers=4, resources_per_worker={"neuron_cores": 1})

    # real Trainium (Neuron SDK >= 2.33 "TorchNeuron": torch-neuronx, native device + backend)
    python ray_on_trainium.py --num-workers 4 --cores-per-worker 1      # trn2.3xlarge, LNC=2 -> 4 cores

On real Trainium this uses the native path that Neuron SDK 2.33+ provides (no torch-xla):
  * device ``neuron:<n>`` from ``torch_neuronx.current_device()``, process group backend ``neuron``
    (``TorchConfig(backend="neuron")``), FSDP2 over ``init_device_mesh("neuron", ...)``;
  * the worker pods set ``TORCH_DEVICE_BACKEND_AUTOLOAD=1`` (registers the backend before Ray
    calls init_process_group) and ``RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES=1`` (torch-neuronx
    pins cores by LOCAL_RANK itself, as under torchrun) -- see raycluster_trainium.yaml;
  * no ``dist.barrier()`` (not supported by the custom backend); sync with ``torch_neuronx.synchronize()``.
Ran on trn2.3xlarge (Spot, ap-southeast-4c) on 2026-12-08 through the notebook: 4 Ray Train
workers x 1 logical NeuronCore. Without Neuron cores it falls back to the same loop on CPU/gloo.

At the end every rank gathers the FSDP2 shards into one full state dict on the host and rank 0 reports it as a Ray
Train checkpoint (``state.pt``, the format panel 9 loads), so part 2 can serve the model on the same NeuronCores.
The gather is new and not yet run on hardware.

``--profile-dir DIR`` (part-3-neuron-explorer.ipynb) adds ``--profile-steps`` steps after the warm-up and
records rank 0's with torch.profiler + NeuronConfig (comic/neuron_profile.py) for Neuron Explorer; SUCCESS then
also needs the device trace, NEFFs and system trace on disk. Not run on hardware yet; the CPU path has an offline test (tests/test_explorer_offline.py).
"""

import argparse
import importlib.util
import os
import sys

import torch

import ray
import ray.train
import ray.train.torch
from ray.train import RunConfig, ScalingConfig
from ray.train.torch import TorchConfig, TorchTrainer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
HAVE_NEURON = importlib.util.find_spec("torch_neuronx") is not None


def train_func(config):
    from comic.tiny_decoder import TinyDecoder, batch

    ctx = ray.train.get_context()
    rank = ctx.get_world_rank()
    if config["neuron"]:   # real Trainium: Ray already called init_process_group("neuron")
        import torch_neuronx
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        device = torch.device(f"neuron:{torch_neuronx.current_device()}")
        model = TinyDecoder()
        mesh = init_device_mesh("neuron", (ctx.get_world_size(),))
        for blk in model.blocks:
            fully_shard(blk, mesh=mesh)
        fully_shard(model, mesh=mesh)               # moves the shards onto the NeuronCores
    else:                  # no Neuron: same loop on CPU, DDP over gloo
        device = torch.device("cpu")
        model = ray.train.torch.prepare_model(TinyDecoder())
    cores = os.environ.get("NEURON_RT_VISIBLE_CORES", "?")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sync = torch_neuronx.synchronize if config["neuron"] else None

    def step():
        ids = batch().to(device)
        loss = model(ids, labels=ids)
        loss.backward()
        opt.step()
        opt.zero_grad()
        return loss

    for _ in range(config["steps"]):     # also the warm-up for --profile-dir: the graphs are compiled by now
        loss = step()
    if sync:
        sync()
    print(f"[trainium] worker {rank}: NEURON_RT_VISIBLE_CORES={cores} device={device} "
          f"node={ctx.get_node_rank()} loss={loss.item():.3f}", flush=True)
    report = {"loss": loss.item(), "cores": cores}
    if config.get("profile_dir"):
        # Every rank runs the extra steps (FSDP's collectives need all of them); rank 0 records them.
        n = config["profile_steps"]
        if rank == 0:
            from comic.neuron_profile import complete, profile_steps
            out = os.path.join(config["profile_dir"], f"rank{rank}")
            counts = profile_steps(step, n, out, neuron=config["neuron"], sync=sync)
            report["profile_complete"] = complete(counts, neuron=config["neuron"])
            print(f"[profile] pod={os.environ.get('HOSTNAME', '?')} dir={out} steps={n} files={counts} "
                  f"complete={report['profile_complete']}", flush=True)
        else:
            for _ in range(n):
                step()
            if sync:
                sync()
    # The trained weights, for panel 9 (Ray Serve on Trainium). A collective: every rank takes part in the gather.
    if config["neuron"]:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    else:
        state = {k: v.cpu() for k, v in model.module.state_dict().items()}
    if rank == 0:
        # Ray Train v2 hands the driver only metrics that came with a checkpoint (Result.metrics), so the profile
        # result rides along in the same checkpoint.
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            torch.save({"model": state, "step": config["steps"] - 1}, os.path.join(d, "state.pt"))
            if "profile_complete" in report:
                with open(os.path.join(d, "profile.json"), "w") as f:
                    json.dump(report, f)
            ray.train.report(report, checkpoint=ray.train.Checkpoint.from_directory(d))
    else:
        ray.train.report(report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--cores-per-worker", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--storage-path", default=None, help="s3://bucket/prefix on a real cluster")
    p.add_argument("--profile-dir", default=None,
                   help="capture a Neuron Explorer profile of rank 0 into this directory (in the worker pod)")
    p.add_argument("--profile-steps", type=int, default=3, help="steps to profile, after --steps of warm-up")
    args = p.parse_args()

    ray.init(runtime_env={"py_modules": [os.path.join(ROOT, "comic")]})
    total = ray.cluster_resources().get("neuron_cores", 0)
    print(f"[ray] cluster has neuron_cores={total:.0f}; asking for "
          f"{args.num_workers} workers x {args.cores_per_worker} cores "
          f"({'TorchNeuron on Trainium' if HAVE_NEURON else 'CPU/gloo stand-in'})", flush=True)

    storage = args.storage_path or os.path.join(os.environ.get("COMIC_STATE_DIR", "/tmp/comic-snippets"),
                                                "trn-results")
    result = TorchTrainer(
        train_func,
        train_loop_config={"steps": args.steps, "neuron": HAVE_NEURON,
                           "profile_dir": args.profile_dir, "profile_steps": args.profile_steps},
        # --cores-per-worker 0 is the CPU stand-in: Ray rejects an all-zero bundle, so each worker asks for 1 CPU.
        scaling_config=ScalingConfig(num_workers=args.num_workers,
                                     resources_per_worker=({"neuron_cores": args.cores_per_worker}
                                                           if args.cores_per_worker else {"CPU": 1})),
        torch_config=TorchConfig(backend="neuron") if HAVE_NEURON else None,
        run_config=RunConfig(storage_path=storage),
    ).fit()
    print(f"[ray] done: {args.num_workers} workers x {args.cores_per_worker} neuron_cores each "
          f"(error={result.error})")
    if result.checkpoint:
        print(f"[ray] model checkpoint (panel 9 serves it): {result.checkpoint.path}")
    if args.profile_dir and not (result.metrics or {}).get("profile_complete"):
        print("[profile] the capture is missing files Neuron Explorer needs (see the [profile] line above)")
        sys.exit(1)
    print("SUCCESS")


if __name__ == "__main__":
    main()
