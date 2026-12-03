# Glossary (pinned to this use case's versions)
- **Control plane / data plane**: kube-apiserver :6443, etcd :2379/2380, scheduler :10259, controller-manager :10257 / kubelet :10250 on workers. On EKS, AWS runs the control plane (≥3 AZs) and you own the node groups.
- **Device plugin resources**: `nvidia.com/gpu`, `aws.amazon.com/neuron` (devices), `aws.amazon.com/neuroncore` (cores), `vpc.amazonaws.com/efa`.
- **Ray head**: GCS :6379, dashboard and job server :8265, Prometheus metrics :8080 (`--metrics-export-port`).
- **Ray Train**: `TorchTrainer` + `ScalingConfig` + `RunConfig(storage_path=s3://..., failure_config=FailureConfig(max_failures))`. Workers are actors. `ray.train.report(..., checkpoint=...)`.
- **Ray resources on Trainium**: `neuron_cores`. Ray sets `NEURON_RT_VISIBLE_CORES` per worker, the way it sets `CUDA_VISIBLE_DEVICES` for GPUs. Use `TorchXLAConfig` with torch-neuronx.
- **Ray Serve**: Deployment → replicas (actors) behind an HTTP proxy, with `autoscaling_config`. LLMs go through `ray.serve.llm` `LLMConfig` and `build_openai_app`. vLLM or SGLang run *inside* a replica.
- **HyperPod + Ray**: KubeRay CRDs on HyperPod EKS, `toolkit-for-ray-on-sagemaker-ai`, `sagemaker_ray://` addresses, deps through `runtime_env`, node auto-recovery, hang detection.
- **EFA**: OS-bypass RDMA over SRD (multipath, reordered at the receiver). NCCL reaches it via aws-ofi-nccl.
