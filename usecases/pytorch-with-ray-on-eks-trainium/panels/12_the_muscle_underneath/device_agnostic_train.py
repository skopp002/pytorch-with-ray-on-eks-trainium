"""Panel 12 -- the muscle underneath: same math, GPU or Trainium.

One training step, no accelerator-specific code. torch picks the device and
the matching collective backend:

    NVIDIA GPU  -> device "cuda"   -> backend "nccl"   (over EFA via aws-ofi-nccl)
    Trainium    -> device "neuron" -> backend "neuron" (TorchNeuron / torch-neuronx)
    laptop      -> device "cpu"    -> backend "gloo"

    torchrun --nproc-per-node 2 --master-addr 127.0.0.1 --master-port 29501 device_agnostic_train.py

Cross-node, the collectives ride EFA on both: set FI_PROVIDER=efa in the pod
(see gpu_pod.yaml / trainium_pod.yaml) and request vpc.amazonaws.com/efa.
"""

import os
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

try:  # Trainium: registers the "neuron" device and collective backend
    import torch_neuronx  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from comic.tiny_decoder import TinyDecoder, batch  # noqa: E402


def pick_device() -> torch.device:
    if torch.accelerator.is_available():
        dev = torch.accelerator.current_accelerator()
        if dev.type != "mps":  # Apple GPU: no collective backend -> use CPU
            return dev
    return torch.device("cpu")


def main():
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    device = pick_device()
    backend = dist.get_default_backend_for_device(device)
    dist.init_process_group(backend)
    rank = dist.get_rank()
    if device.type != "cpu":
        # one accelerator per process (GPU index / NeuronCore)
        torch.accelerator.set_device_index(int(os.environ.get("LOCAL_RANK", 0)))
        device = torch.device(device.type, torch.accelerator.current_device_index())

    model = DDP(TinyDecoder().to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(3):
        ids = batch().to(device)
        loss = model(ids, labels=ids)
        loss.backward()          # all-reduce of gradients over nccl / neuron / gloo
        opt.step()
        opt.zero_grad()
        if rank == 0:
            print(f"[{device.type}/{backend}] step {step} loss {loss.item():.3f}", flush=True)

    t = torch.ones(1, device=device) * (rank + 1)
    dist.all_reduce(t)
    if rank == 0:
        world = dist.get_world_size()
        assert t.item() == world * (world + 1) / 2
        print(f"SUCCESS: all_reduce over {backend} on {world} x {device.type}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
