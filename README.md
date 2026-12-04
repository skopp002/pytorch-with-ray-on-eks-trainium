# sample-ergo-solution-builder

What can you build with **Amazon Ergo 1.0**? This repo answers by building things, in two parts:

1. **A board-driven coding agent that runs on Ergo.** Drag an issue to **In Progress**, and a coding agent
   on Amazon Bedrock AgentCore picks it up, finds (or creates) its use case, writes the code and tests, and
   opens a merge request (GitLab) or pull request (GitHub). **Every line of code comes from Ergo.**
   **Claude Opus 5.5** reviews it read-only, and merges it when it approves and every check passes.
2. **Use cases**: self-contained, runnable solutions that the agent extends issue by issue.

> **Disclaimer.** The first use case, [`pytorch-with-ray-on-eks-trainium`](usecases/pytorch-with-ray-on-eks-trainium/),
> was built with **Claude Opus 5.5** (in Claude Code), **not** by the Ergo agent. That includes its notebooks,
> scripts, tests and docs. It is the starting point that the Ergo agent extends. Work done by the Ergo agent
> arrives as merge requests from `agent/<issue>-<short use case>` branches (e.g. `agent/42-cloudfront`) and is listed under
> [Built by the Ergo agent](#built-by-the-ergo-agent).

## Use cases

| Use case | What it is | Built by | Runs on |
|---|---|---|---|
| [`pytorch-with-ray-on-eks-trainium`](usecases/pytorch-with-ray-on-eks-trainium/README.md) | *Who Really Runs Your Training Job?*: a 13-panel comic about PyTorch + Ray on EKS, SageMaker HyperPod and Trainium, as two notebooks with a script and a test per panel | Claude Opus 5.5 (see disclaimer) | your laptop (AWS emulator + local 3-node Ray), or your AWS account (real EKS, GPU and Trainium2 nodes) |

**New use cases need no setup.** Write an issue, optionally labelled `Usecase: <name>`. Without the label,
Ergo decides whether the issue belongs to an existing use case or starts a new one. A new one gets its
folder scaffolded by Ergo (`usecase.yaml` for scope and tests, `AGENT.md` for rules, `requirements.txt`,
`README.md`). Each issue gets one branch, `agent/<issue>-<use case, cut at a word boundary within 12 chars>`, and one MR:
all of the run's sub-task agents, later `/fix` requests and review fixes commit there. See [Writing an issue](agentcore/README.md#writing-an-issue).

## Amazon Ergo 1.0 in this repo

| | How |
|---|---|
| Model | `global.amazon.ergo-1.0` (cross-Region inference profile) on Amazon Bedrock, region us-west-2 |
| Path | Claude Code (Claude Agent SDK) → LiteLLM proxy on 127.0.0.1 → Bedrock's OpenAI-compatible **Responses API**, as in the [Ergo sample](https://github.com/aws-samples/amazon-ai-samples/tree/main/Ergo) |
| Auth | short-term Bedrock API keys, signed locally from the runtime role and renewed every 30 minutes. No long-term key exists |
| Proof that it's Ergo only | the runtime role may invoke **only** the Ergo inference profiles ([`agentcore/iam/runtime-policy.json`](agentcore/iam/runtime-policy.json)). Every Claude Code model slot points at Ergo, with no fallback model, and `agentcore/agent/tests/test_ergo_env.py` checks both |

## The board agent

```
issue → "In Progress" ──▶ CI job (GitLab CI / GitHub Actions) ──S3──▶ runtime "board_agent": Claude Code on Ergo
                           · use case: label, or Ergo decides            · scaffolds a new use case
                                                                          · plan → sub-tasks → commits, tests
MR / PR ◀── push agent/<n>-<short uc> (one per issue) ◀── commits ◀──S3───┘
   └──▶ runtime "board_reviewer": Claude Opus 5.5, read-only ──▶ approve → merge (AUTO_MERGE, default on)
                                                               └▶ request changes → Ergo fixes → review again
```

- **Triggers:** [`.gitlab-ci.yml`](.gitlab-ci.yml) (scheduled pipeline, gitlab.aws.dev Credential Vendor) and
  [`.github/workflows/board-agent.yml`](.github/workflows/board-agent.yml) (Actions + OIDC). Both run the same
  [`ci/board_poll.py`](ci/board_poll.py).
- **Guardrails:**
  - IAM allows the coder Ergo only and the reviewer Opus 5.5 only;
  - the GitLab/GitHub token never reaches AWS;
  - writes are limited to the issue's use-case scope;
  - human-only actions (creating clusters, `aws`, `kubectl`) are refused;
  - the harness re-runs the tests itself and opens a draft if they fail;
  - merges happen only for the exact commit Opus approved, with its own test run green (`AUTO_MERGE=0` turns merging off);
  - merge conflicts are never resolved by the agent: the MR is flagged `Merge Conflict` for a human.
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
