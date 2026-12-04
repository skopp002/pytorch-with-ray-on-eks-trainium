# sample-ergo-solution-builder

What can you build with **Amazon Ergo 1.0**? This repo answers by building things, in two parts:

1. **A board-driven coding agent that runs on Ergo.** Drag an issue to **In Progress**, and a coding agent
   on Amazon Bedrock AgentCore picks it up, works inside one use case, runs that use case's tests, and opens
   a merge request (GitLab) or pull request (GitHub). Every LLM call it makes goes to Ergo.
2. **Use cases**: self-contained, runnable solutions that the agent extends issue by issue.

> **Disclaimer.** The first use case, [`pytorch-with-ray-on-eks-trainium`](usecases/pytorch-with-ray-on-eks-trainium/),
> was built with **Claude Opus 5.5** (in Claude Code), **not** by the Ergo agent. That includes its notebooks,
> scripts, tests and docs. It is the starting point that the Ergo agent extends. Work done by the Ergo agent
> arrives as merge requests from `agent/issue-<n>` branches and is listed under
> [Built by the Ergo agent](#built-by-the-ergo-agent).

## Use cases

| Use case | What it is | Built by | Runs on |
|---|---|---|---|
| [`pytorch-with-ray-on-eks-trainium`](usecases/pytorch-with-ray-on-eks-trainium/README.md) | *Who Really Runs Your Training Job?*: a 13-panel comic about PyTorch + Ray on EKS, SageMaker HyperPod and Trainium, as two notebooks with a script and a test per panel | Claude Opus 5.5 (see disclaimer) | your laptop (AWS emulator + local 3-node Ray), or your AWS account (real EKS, GPU and Trainium2 nodes) |

To add a use case, create `usecases/<name>/` with:
- `usecase.yaml`: which files an issue may change, the verify commands, the issue parameter (for example `panel`);
- `AGENT.md`: the rules the agent follows in this use case;
- a `requirements.txt` for its test environment.

The agent backend doesn't change. The next image build picks the new use case up.

## Amazon Ergo 1.0 in this repo

| | How |
|---|---|
| Model | `global.amazon.ergo-1.0` (cross-Region inference profile) on Amazon Bedrock, region us-west-2 |
| Path | Claude Code (Claude Agent SDK) → LiteLLM proxy on 127.0.0.1 → Bedrock's OpenAI-compatible **Responses API**, as in the [Ergo sample](https://github.com/aws-samples/amazon-ai-samples/tree/main/Ergo) |
| Auth | short-term Bedrock API keys, signed locally from the runtime role and renewed every 30 minutes. No long-term key exists |
| Proof that it's Ergo only | the runtime role may invoke **only** the Ergo inference profiles ([`agentcore/iam/runtime-policy.json`](agentcore/iam/runtime-policy.json)). Every Claude Code model slot points at Ergo, with no fallback model, and `agentcore/agent/tests/test_ergo_env.py` checks both |

## The board agent

```
issue → "In Progress" ──▶ CI job (GitLab CI / GitHub Actions) ──S3──▶ AgentCore runtime: Claude Code on Ergo
                                                                         · writes only inside the use case
MR / PR ◀── push agent/issue-<n> ◀── patch + test results ◀──S3──────── · re-runs the use case's tests
issue → "Agent Review"
```

- **Triggers:** [`.gitlab-ci.yml`](.gitlab-ci.yml) (scheduled pipeline, gitlab.aws.dev Credential Vendor) and
  [`.github/workflows/board-agent.yml`](.github/workflows/board-agent.yml) (Actions + OIDC). Both run the same
  [`ci/board_poll.py`](ci/board_poll.py).
- **Guardrails:**
  - IAM allows Ergo only;
  - the GitLab/GitHub token never reaches AWS;
  - writes are limited to the issue's use-case scope;
  - human-only actions (creating clusters, `aws`, `kubectl`) are refused;
  - the harness re-runs the tests itself and opens a draft if they fail.
- **Setup, guardrails and test status:** [`agentcore/README.md`](agentcore/README.md).

## Built by the Ergo agent

| Issue | Use case | Merge request | Verify | Notes |
|---|---|---|---|---|
| *none yet* | | | | first run pending: deploy with `agentcore/deploy.sh`, then move an issue to **In Progress** |

## Layout

```
usecases/<name>/          one solution per folder (usecase.yaml + AGENT.md + its code, notebooks, tests)
agentcore/                the coding agent: runtime code, Dockerfile, IAM policies, deploy.sh
ci/                       board_poll.py (the CI bridge), connectivity diagnostics, tests
.gitlab-ci.yml            GitLab triggers        .github/workflows/   GitHub triggers
```

## Quick start

```bash
# Try the first use case on your laptop (no AWS account needed)
cd usecases/pytorch-with-ray-on-eks-trainium && cat README.md

# Board-agent offline tests (needs pytest, PyYAML, boto3)
python -m pytest -q agentcore/agent/tests ci/tests

# Preview the agent's AWS deployment (read-only), then deploy
./agentcore/deploy.sh --account <id> --plan
```
