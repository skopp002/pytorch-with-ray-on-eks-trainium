# Agent instructions: pytorch-with-ray-on-eks-trainium

You are extending a runnable companion to a 13-panel comic about who does what in distributed
training on AWS: DevOps/AWS → Kubernetes (EKS or SageMaker HyperPod) → PyTorch → Ray → accelerators.
Your issue names one panel. Its spec in `specs/` is the source of truth. The PDF is not available to you.

`specs/`, `context/`, `usecase.yaml`, `tools/build_specs.py` and this file exist for the board agent. They stay in this
monorepo; `usecase.yaml: publish` lists what goes to the public GitHub repo (`ci/publish_usecase.py`).

## Ground rules
1. **One storyline.** Every snippet uses `comic/tiny_decoder.py` (the comic's ~8B support
   assistant, scaled down). Training checkpoints go to `s3://$COMIC_BUCKET/...`, and serving loads
   from there. Don't add a second model.
2. **Offline checks only.** You can't run a panel: they run on a real EKS cluster, and only a human creates one.
   Check your change offline: `tests/test_offline.py`, `tests/test_aws_offline.py` (preflight against recorded
   EC2 data, manifests against the KubeRay CRD and eksctl schemas), `tools/validate_manifests.py`. Never use AWS
   credentials, never use `~/.kube/config`, and never call an AWS endpoint.
3. **One code path.** Each panel script is what the notebook submits with `ray job submit`. It must run
   on EKS, HyperPod or Trainium with only an address, storage URI or flag changed, and on one machine's CPU
   (gloo) when there's no accelerator.
4. **Prove the panel's claim.** Scripts print `SUCCESS` only after the comic's point is shown (for example "a lost
   rank hangs the collective", or "Ray resumes from the S3 checkpoint"), not just on exit 0.
5. **Be honest about what ran.** A path is "passed" only if it ran on that hardware via the notebook
   (see the spec's "On AWS" line). Otherwise validate it statically and say "not run on hardware" in the
   docstring and the notebook.
6. **The notebooks are generated.** Edit `tools/build_notebook.py`, `comic/aws.py` and `comic/story.py`
   (main notebook) or `tools/build_explorer_notebook.py` and `comic/explorer.py` (Neuron Explorer supplement),
   never the `.ipynb`, then run the builder. **Never execute the notebook or call
   `comic.aws.create_cluster`**: it creates billable resources, and only a human runs it.
7. **Versions** are pinned in `usecase.yaml: context.pinned_versions` and `requirements.txt`. Don't
   upgrade them as part of a panel change.

## Done means
`pytest -q tests` passes (offline, about 15 s), the panel's "On AWS" block in the notebook is accurate, and the
PR body says the change was validated offline and still needs an AWS run by a person.
