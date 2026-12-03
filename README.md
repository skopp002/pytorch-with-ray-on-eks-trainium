# learn-pytorch-ray-eks-with-ergo

Two things live here:

| | What | Start here |
|---|---|---|
| **Use cases** | Runnable, comic-styled lessons. First one: *Who Really Runs Your Training Job?* (PyTorch + Ray on EKS, HyperPod and Trainium), with a laptop edition on an AWS emulator and a real-AWS edition | [`usecases/pytorch-with-ray-on-eks-trainium/`](usecases/pytorch-with-ray-on-eks-trainium/README.md) |
| **Board agent** | Drag an issue to **In Progress**, and a coding agent on Bedrock AgentCore (Claude Code on **Amazon Ergo 1.0**) works on it inside its use case and opens an MR (GitLab) or PR (GitHub) | [`agentcore/`](agentcore/README.md), triggers in [`.gitlab-ci.yml`](.gitlab-ci.yml) and [`.github/workflows/`](.github/workflows/) |

Adding a use case means adding a folder `usecases/<name>/` with a `usecase.yaml` (write scope, verify commands)
and an `AGENT.md` (rules for the agent). The agent backend doesn't change.

```bash
python -m pytest -q agentcore/agent/tests ci/tests      # board-agent offline tests (needs pytest, PyYAML)
```
