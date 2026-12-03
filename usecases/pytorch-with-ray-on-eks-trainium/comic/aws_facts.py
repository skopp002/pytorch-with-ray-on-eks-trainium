"""What Kubernetes would see on each instance, from EC2's own instance-type data.

A device plugin on each node advertises the accelerators as *extended
resources*: ``nvidia.com/gpu`` (NVIDIA device plugin), ``aws.amazon.com/neuron``
and ``aws.amazon.com/neuroncore`` (Neuron device plugin), and
``vpc.amazonaws.com/efa`` (EFA device plugin). The counts come straight from
``ec2:DescribeInstanceTypes``, which the laptop emulator also answers.
"""

from __future__ import annotations

from typing import Dict, Iterable


def describe(instance_types: Iterable[str]) -> Dict[str, dict]:
    import boto3

    resp = boto3.client("ec2").describe_instance_types(InstanceTypes=list(instance_types))
    return {t["InstanceType"]: t for t in resp["InstanceTypes"]}


def allocatable(info: dict) -> dict:
    """The extended resources a node of this type would report."""
    out = {"cpu": info["VCpuInfo"]["DefaultVCpus"],
           "memory": f'{info["MemoryInfo"]["SizeInMiB"] // 1024}Gi'}
    for gpu in info.get("GpuInfo", {}).get("Gpus", []):
        if gpu.get("Manufacturer") == "NVIDIA":
            out["nvidia.com/gpu"] = gpu["Count"]
            out["gpu_model"] = gpu["Name"]
    for dev in info.get("NeuronInfo", {}).get("NeuronDevices", []):
        out["aws.amazon.com/neuron"] = dev["Count"]
        out["aws.amazon.com/neuroncore"] = dev["Count"] * dev["CoreInfo"]["Count"]
        out["neuron_model"] = dev["Name"]
    efa = info.get("NetworkInfo", {}).get("EfaInfo", {}).get("MaximumEfaInterfaces")
    if efa:
        out["vpc.amazonaws.com/efa"] = efa
    return out


def node_view(instance_types: Iterable[str]) -> Dict[str, dict]:
    return {t: allocatable(i) for t, i in describe(instance_types).items()}
