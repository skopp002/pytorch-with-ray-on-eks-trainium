"""Capture a Neuron Explorer profile of a few steps, from inside a Ray Train worker (or any process).

On Trainium this is the method in Neuron Explorer's "Capture PyTorch profiles" guide: ``torch.profiler``
with a ``torch_neuronx.profiling.NeuronConfig`` (device trace ``*.ntff`` + the NEFFs to render it, the Neuron
Runtime system trace ``ntrace.pb``/``trace_info.pb``, host CPU and memory) and ``NeuronProfiler.export_trace``
putting the framework trace (``trace.json``) next to them. Without Neuron the same steps run under
``torch.profiler`` on CPU and write ``trace.json`` only, so the code path is one and runs offline.

    counts = profile_steps(step, 3, "/tmp/neuron-profiles/train/rank0", neuron=True, sync=torch_neuronx.synchronize)
    complete(counts, neuron=True)      # device trace, system trace and NEFFs all there?

Warm up first (the guide says 3+ iterations): the profiled steps should hit the NEFF cache, not the compiler.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

# What Neuron Explorer reads from a PyTorch capture (Neuron Explorer docs: "Expected output").
KINDS = ("*.ntff", "*.neff", "ntrace.pb", "trace_info.pb", "trace.json")
NEEDED = {True: ("*.ntff", "*.neff", "ntrace.pb"), False: ("trace.json",)}


def profile_steps(step: Callable[[], object], n: int, out_dir: str, *, neuron: bool,
                  sync: Optional[Callable[[], None]] = None, label: str = "profiled_steps") -> dict:
    """Run ``step()`` ``n`` times under the profiler, write the capture to ``out_dir``, return file counts."""
    from torch.profiler import ProfilerActivity, profile, record_function

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if neuron:
        from torch_neuronx.profiling import NeuronConfig, NeuronProfiler, ProfileMode

        extra = {}
        if os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR"):     # the RayCluster sets it: NEFFs get copied in on stop
            extra["neff_cache_dir"] = os.environ["TORCH_NEURONX_NEFF_CACHE_DIR"]
        # DEVICE reserves ~5 GB of HBM on Trn2 for hardware notifications; the tiny decoder has room to spare.
        cfg = NeuronConfig(modes=[ProfileMode.DEVICE, ProfileMode.RUNTIME, ProfileMode.CPU_UTIL,
                                  ProfileMode.HOST_MEMORY],
                           profile_output_dir=str(out), **extra)
        kw = {"activities": [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1], "experimental_config": cfg,
              "on_trace_ready": NeuronProfiler(cfg).export_trace}
    else:
        kw = {"activities": [ProfilerActivity.CPU],
              "on_trace_ready": lambda p: p.export_chrome_trace(str(out / "trace.json"))}
    with profile(record_shapes=True, with_stack=True, **kw):
        with record_function(label):
            for i in range(n):
                with record_function(f"step_{i}"):
                    step()
            if sync:            # Neuron is asynchronous: without this the export can beat the device
                sync()
    return found(out)


def found(out_dir: str | Path) -> dict:
    """How many of each kind of file Neuron Explorer needs are under ``out_dir`` (non-empty files only)."""
    out = Path(out_dir)
    return {k: sum(1 for f in out.rglob(k) if f.is_file() and f.stat().st_size) for k in KINDS}


def complete(counts: dict, *, neuron: bool) -> bool:
    """A device trace with its NEFFs and a system trace (Trainium), or a framework trace (CPU)."""
    return all(counts.get(k) for k in NEEDED[neuron])
