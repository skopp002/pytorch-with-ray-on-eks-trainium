"""One NeuronCore for one inference process (panel 9's Serve replicas on Trainium).

Lives in an importable module, not in serve_chat.py: Serve pickles a deployment defined in ``__main__`` by value, with
the modules its code reaches, and ``torch.backends`` is a ``ModuleType`` subclass that cloudpickle can't pickle
("cannot pickle 'GenericModule' object"). Code here is shipped by reference (``py_modules``) instead.
"""

import os


def pin_replica_core(core_ids: list[str]):
    """Pin this process to the NeuronCores Ray reserved for it and return its torch device.

    Call it before the first device op, when the Neuron runtime starts: the training pods set
    RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES=1 (torch-neuronx picks cores by LOCAL_RANK under Ray Train), so Ray
    doesn't set NEURON_RT_VISIBLE_CORES for a Serve replica, which has no LOCAL_RANK.
    """
    os.environ["NEURON_RT_VISIBLE_CORES"] = ",".join(core_ids)
    import torch
    import torch_neuronx
    # In eval mode without grad, nn.MultiheadAttention takes PyTorch's fast path (torch._native_multi_head_attention),
    # and Neuron's version of it takes no mask but the built-in causal one ("Arbitrary mask tensors not yet
    # supported"). Off = the same attention ops training ran on Neuron.
    torch.backends.mha.set_fastpath_enabled(False)
    return torch.device(f"neuron:{torch_neuronx.current_device()}")
