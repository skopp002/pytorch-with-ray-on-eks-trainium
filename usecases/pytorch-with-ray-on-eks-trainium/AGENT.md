# Agent instructions: pytorch-with-ray-on-eks-trainium

You are extending a runnable companion to a 13-panel comic about who does what in distributed
training on AWS: DevOps/AWS → Kubernetes (EKS or SageMaker HyperPod) → PyTorch → Ray → accelerators.
Your issue names one panel. Its spec in `specs/` is the source of truth. The PDF is not available to you.

## Ground rules
1. **One storyline.** Every snippet uses `comic/tiny_decoder.py` (the comic's ~8B support
   assistant, scaled down). Training checkpoints go to `s3://$COMIC_BUCKET/...`, and serving loads
   from there. Don't add a second model.
2. **Laptop first.** Every change must run on the laptop stack (`python -m comic.laptop up`: moto
   AWS emulator plus a 3-node Ray cluster with emulated `GPU` and `neuron_cores`). Run scripts through
   `comic.run.sh(...)` or under `eval "$(python -m comic.laptop env)"`. Never use real AWS
   credentials, never use `~/.kube/config`, and never call a real AWS endpoint.
3. **Real on AWS, unchanged.** The same file must work on real EKS, HyperPod or Trainium with
   only an address, storage URI or flag changed. Laptop-only branches key off `COMIC_LAPTOP=1`
   and must say what the real path does.
4. **Prove the panel's claim.** Each panel test asserts the comic's point (for example "a
   lost rank hangs the collective", or "Ray resumes from the S3 checkpoint"), not just "exit 0". Scripts
   print `SUCCESS` only after that point is shown.
5. **Be honest about what ran.** If a path can't run here (vLLM/SGLang engines, the Trainium
   XLA path, `kubectl apply`), validate it statically (CRD schema in `tools/validate_manifests.py`,
   config-as-data checks) and say "not run on hardware" in the docstring and the notebook.
6. **The notebooks are generated.** Edit `tools/build_notebook.py` (laptop edition), `tools/build_real_notebook.py` /
   `comic/realaws.py` (real-AWS edition) and `comic/story.py`, never the `.ipynb`. Then run
   `python tools/build_notebook.py --execute` and `python tools/build_real_notebook.py`. **Never execute the real-AWS
   notebook or call `comic.realaws.create_cluster`**: it creates billable resources, and only a human runs it.
7. **Versions** are pinned in `usecase.yaml: context.pinned_versions` and `requirements.txt`. Don't
   upgrade them as part of a panel change.

## Done means
`pytest -q tests/test_offline.py tests/test_panels.py` passes on the laptop stack, the panel's
"On real AWS" block in the notebook is accurate, and the PR body lists what ran and what was only
validated.
