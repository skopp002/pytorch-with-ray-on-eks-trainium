"""Panel 12 -- Ray on Trainium: Ray counts NeuronCores the way Kubernetes counts devices.

Ask Ray Train for ``neuron_cores`` per worker and Ray places each worker on a
node that advertises them, exactly like ``GPU``:

    ScalingConfig(num_workers=4, resources_per_worker={"neuron_cores": 1})

    # laptop stack: lands on the emulated trn-worker-0 (neuron_cores: 8); math on CPU/gloo,
    # and Ray's own NEURON_RT_VISIBLE_CORES assignment is printed per worker
    python ray_on_trainium.py

    # real Trainium (Neuron SDK >= 2.33 "TorchNeuron": torch-neuronx, native device + backend)
    python ray_on_trainium.py --num-workers 4 --cores-per-worker 1      # trn2.3xlarge, LNC=2 -> 4 cores

On real Trainium this uses the native path that Neuron SDK 2.33+ provides (no torch-xla):
  * device ``neuron:<n>`` from ``torch_neuronx.current_device()``, process group backend ``neuron``
    (``TorchConfig(backend="neuron")``), FSDP2 over ``init_device_mesh("neuron", ...)``;
  * the worker pods set ``TORCH_DEVICE_BACKEND_AUTOLOAD=1`` (registers the backend before Ray
    calls init_process_group) and ``RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES=1`` (torch-neuronx
    pins cores by LOCAL_RANK itself, as under torchrun) -- see raycluster_trainium.yaml;
  * no ``dist.barrier()`` (not supported by the custom backend); sync with ``torch_neuronx.synchronize()``.
Recipe from this repo's earlier trn2 work. Run here on the laptop stack only: the Trainium
path has NOT been executed on trn hardware from this folder yet.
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
    else:                  # laptop: same loop on CPU, DDP over gloo
        device = torch.device("cpu")
        model = ray.train.torch.prepare_model(TinyDecoder())
    cores = os.environ.get("NEURON_RT_VISIBLE_CORES", "?")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(config["steps"]):
        ids = batch().to(device)
        loss = model(ids, labels=ids)
        loss.backward()
        opt.step()
        opt.zero_grad()
    if config["neuron"]:
        torch_neuronx.synchronize()
    print(f"[trainium] worker {rank}: NEURON_RT_VISIBLE_CORES={cores} device={device} "
          f"node={ctx.get_node_rank()} loss={loss.item():.3f}", flush=True)
    ray.train.report({"loss": loss.item(), "cores": cores})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--cores-per-worker", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--storage-path", default=None, help="s3://bucket/prefix on a real cluster")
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
        train_loop_config={"steps": args.steps, "neuron": HAVE_NEURON},
        scaling_config=ScalingConfig(num_workers=args.num_workers,
                                     resources_per_worker={"neuron_cores": args.cores_per_worker}),
        torch_config=TorchConfig(backend="neuron") if HAVE_NEURON else None,
        run_config=RunConfig(storage_path=storage),
    ).fit()
    print(f"[ray] done: {args.num_workers} workers x {args.cores_per_worker} neuron_cores each "
          f"(error={result.error})")
    print("SUCCESS")


if __name__ == "__main__":
    main()
