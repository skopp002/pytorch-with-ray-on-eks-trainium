"""Panel 6 -- PyTorch does the science... and drowns in plumbing.

Plain torch.distributed + FSDP2 (``fully_shard``): every rank holds a shard of
the parameters, gradients and optimizer state; gradients are synced by
collectives in every backward pass. You launch and babysit every rank yourself.

    # 4 ranks on one laptop (CPU / gloo):
    torchrun --nproc-per-node 4 --master-addr 127.0.0.1 --master-port 29500 fsdp_torchrun.py

    # Reproduce the comic's "one rank gone -> the whole collective HANGS":
    torchrun --nproc-per-node 4 --master-addr 127.0.0.1 --master-port 29500 fsdp_torchrun.py --kill-rank 3 --kill-at-step 3

With --kill-rank, rank 3 stops responding mid-epoch (--fail-mode hang: a lost
or partitioned node). The survivors block inside the next collective; nothing
in plain torch.distributed re-forms the group or resumes. They only stop
because we set a short process-group timeout (the default is 10+ minutes) --
and then the whole job is dead. --fail-mode exit is the crash variant: torchrun
tears every rank down and the progress is lost. Panel 7 is the fix.

On real hardware the same file runs unchanged with backend "nccl" (GPU) or
"neuron" (Trainium); see panel 12.
"""

import argparse
import datetime
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from comic.tiny_decoder import TinyDecoder, batch  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--kill-rank", type=int, default=-1)
    p.add_argument("--kill-at-step", type=int, default=3)
    p.add_argument("--fail-mode", choices=["hang", "exit"], default="hang")
    p.add_argument("--timeout-s", type=int, default=20)
    args = p.parse_args()

    # torchrun sets RANK / WORLD_SIZE / MASTER_ADDR -- by hand, per node.
    if sys.platform == "darwin":  # laptop run: keep gloo on loopback
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend, timeout=datetime.timedelta(seconds=args.timeout_s))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = "cuda" if backend == "nccl" else "cpu"
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    mesh = init_device_mesh(device, (world,))

    torch.manual_seed(0)
    model = TinyDecoder()
    # Shard every transformer block, then the root: params, grads and
    # optimizer state are each 1/world per rank.
    for blk in model.blocks:
        fully_shard(blk, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    n_total = sum(p.numel() for p in model.parameters())
    n_local = sum(p.to_local().numel() for p in model.parameters())
    if rank == 0:
        print(f"[rank 0] world={world} backend={backend} params total={n_total:,} "
              f"local shard={n_local:,} (~1/{world})", flush=True)

    g = torch.Generator().manual_seed(rank)
    for step in range(args.steps):
        if rank == args.kill_rank and step == args.kill_at_step:
            print(f"[rank {rank}] node lost at step {step} (simulated, {args.fail_mode})", flush=True)
            if args.fail_mode == "exit":
                os._exit(1)
            time.sleep(10**6)  # never reaches the next collective
        ids = batch(generator=g).to(device)
        t0 = time.time()
        try:
            loss = model(ids, labels=ids)
            loss.backward()  # FSDP: all-gather params, reduce-scatter grads
            opt.step()
            opt.zero_grad()
        except Exception as e:  # what the survivors see
            print(f"[rank {rank}] step {step}: collective failed after "
                  f"{time.time() - t0:.0f}s -> {type(e).__name__}. Whole job is dead; "
                  "no automatic recovery in plain torch.distributed.", flush=True)
            os._exit(2)
        if rank == 0:
            print(f"[rank 0] step {step} loss {loss.item():.3f}", flush=True)

    dist.barrier()
    if rank == 0:
        print("[rank 0] SUCCESS: all ranks finished", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
