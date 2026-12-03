# Do not
- SSH into nodes, or tell the reader to. Every action goes through `ray job submit`, kubectl or the AWS APIs.
- Hard-code real AWS account IDs, ARNs, bucket names or regions. Laptop values live in `comic/laptop.py`.
- Read, write or `kubectl config use-context` the user's `~/.kube/config`, or run `kubectl apply` without `--dry-run=server`.
- Use `ray.init()` with a fixed IP, or start an extra local Ray in a script when the laptop stack is up.
- Use `torch.distributed` by hand inside a Ray Train worker (Ray already formed the process group).
- Claim a GPU, Trainium or vLLM path "works" unless it ran on that hardware. Say "validated" instead.
- Pip-install inside scripts. Dependencies go in `requirements.txt` (laptop) or `runtime_env` (cluster).
- Edit the generated notebook by hand.
