# sample-ergo-solution-builder

What can you build with **Amazon Ergo 1.0**? This repo answers by building things, in two parts:

1. **A board-driven coding agent that runs on Ergo.** Drag an issue to **In Progress**, and a coding agent
   on Amazon Bedrock AgentCore picks it up, finds (or creates) its use case, writes the code and tests, and
   opens a merge request (GitLab) or pull request (GitHub). **Every line of code comes from Ergo.**
   **Claude Opus 5.5** reviews it read-only, and merges it when it approves and every check passes.
2. **Use cases**: self-contained, runnable solutions that the agent extends issue by issue.

![How the solution is used: from an issue to a merged MR](docs/diagrams/solution-usage.png)

*How it's used: one issue from the board to a merged MR, in order. How it's deployed and configured is
[below](#the-board-agent); the steps are in [SETUP.md](SETUP.md).*

**Rules this repo is built to:** [REQUIREMENTS.md](REQUIREMENTS.md) (each rule with the code and test that
enforce it). **How Ergo is doing:** [the scoreboard](#built-by-the-ergo-agent-the-scoreboard).

> **Disclaimer.** The first use case, [`pytorch-with-ray-on-eks-trainium`](usecases/pytorch-with-ray-on-eks-trainium/),
> was built with **Claude Opus 5.5** (in Claude Code), **not** by the Ergo agent. That includes its notebooks,
> scripts, tests and docs. This use case pre-dates the release of Amazon Ergo 1.0. Work done by the Ergo agent
> arrives as merge requests from `agent/<issue>-<short use case>` branches (e.g. `agent/42-cloudfront`) and is listed on
> [the scoreboard](#built-by-the-ergo-agent-the-scoreboard).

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

> **`FALLBACK` setting: `ERGO_FALLBACK_MODEL` (test only, off by default).** While Ergo access is pending, you
> can exercise the whole flow with another Bedrock model. It takes two switches:
>
> 1. **Allow it once (deploy):** `./agentcore/deploy.sh --account <id> --fallback-model deepseek.v3.2`. This adds
>    an inline policy (`board-agent-runtime-fallback`) that allows only that one model, and tells the coder
>    runtime it may use it.
> 2. **Turn it on (CI/CD variable):** set `ERGO_FALLBACK_MODEL` = `deepseek.v3.2` as a GitLab CI/CD variable (or
>    a schedule or "Run pipeline" variable), or as a GitHub repository variable. Empty, the default, means Ergo
>    only. A value the deploy didn't allow is ignored.
>
> Even when it's on, the coder still tries Ergo first: a one-line request checks whether Bedrock accepts Ergo,
> and only a definite refusal (HTTP 400/403/404, e.g. "The provided model identifier is invalid") switches LiteLLM
> to the fallback. Throttling or network errors never do. The reviewer is unaffected. The MR then carries a
> **Test fallback** warning, and the scoreboard's model list names the model that really wrote the code. DeepSeek
> V3.2 has a 164K context window and 8K output, so those caps apply while it serves. To turn it off, clear the
> CI/CD variable; to remove the permission too, redeploy without `--fallback-model`.

## The board agent

![Solution architecture: what deploy.sh creates, what you set and where, and one scheduled run](docs/diagrams/solution-architecture.png)

*How it's deployed and configured: what `agentcore/deploy.sh` creates (amber), what you set and where (rose:
the project access token, the CI/CD variables, the schedule), and the calls one scheduled run makes (numbered).
**Set it up:** [SETUP.md](SETUP.md). Both diagrams are rendered from [`docs/diagrams/`](docs/diagrams/) with
`docs/diagrams/render_diagrams.sh`.*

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
- **Setup:** [SETUP.md](SETUP.md). **Guardrails and test status:** [`agentcore/README.md`](agentcore/README.md).

## How the work is done

An issue goes through seven steps. **Ergo gets tools only to plan, read, write and run tests** (steps 2–5).
Starting the work, opening the MR and merging it are done by the harness, which the model can't call, so
the model can never start work on its own or merge its own code.

| Step | What happens | Done by | Code |
|---|---|---|---|
| **1. Start work** | The CI bridge claims the issue (`Agent Running`) and picks its use case: the `Usecase:` label or body line, else Ergo decides (read-only) and the label is added. It names the branch `agent/<issue>-<use case>`, uploads a snapshot of `main` plus the issue to S3, and invokes the coder runtime. The runtime unpacks the snapshot into a fresh git repo. A **new** use case is scaffolded first: Ergo writes only `usecase.yaml`, `AGENT.md`, `requirements.txt` and `README.md`, and the harness checks them, commits them and builds the test venv. | harness | [`ci/board_poll.py`](ci/board_poll.py) `run_issue`, [`classify.py`](agentcore/agent/classify.py), [`worker.py`](agentcore/agent/worker.py) `prepare_repo`, `scaffold`, `ensure_venv` |
| **2. Plan** | A read-only Ergo session splits the issue into at most 6 sub-tasks, each with its own files. Sub-tasks that share no files run side by side (3 at a time), each in its own git worktree. | Ergo (read-only) | [`orchestrator.py`](agentcore/agent/orchestrator.py) `parse_plan`, `waves` |
| **3. Read files** | Claude Code's built-in Read / Glob / Grep, inside the checkout. | Ergo | Claude Agent SDK |
| **4. Write files** | Built-in Edit / Write / MultiEdit. **Every call is checked first:** a path outside the issue's scope (`usecase.yaml: scope`) is refused, and so are CI files, `agentcore/`, `.github/` and `docs/misc/`. Each sub-task ends as **one commit**, and all of them land on the issue's one branch in plan order. | Ergo, guarded | [`guard.py`](agentcore/agent/guard.py) `check_tool`, [`usecase.py`](agentcore/agent/usecase.py) `may_write`, [`orchestrator.py`](agentcore/agent/orchestrator.py) |
| **5. Run tests** | Bash, limited to an allowlist (`python`, `pytest`, read-only commands). No `pip`, `aws`, `kubectl`, `git commit`/`push`, network, or output redirection. The commands run in a sandbox (bubblewrap) **without the runtime's AWS credentials**. | Ergo, guarded | [`guard.py`](agentcore/agent/guard.py) `check_bash`, [`claude_runner.py`](agentcore/agent/claude_runner.py) |
| **6. Open the MR/PR** | The runtime returns the commits (`git format-patch`). The bridge applies them with `git am`, so each sub-task stays its own commit, pushes the branch and opens **one MR/PR per issue**. `/fix` comments, review fixes and retries add commits to that same branch and MR. | harness | [`ci/board_poll.py`](ci/board_poll.py) `apply_result`, `open_change` |
| **7. Review and merge** | Claude Opus 5.5 reviews, read-only, in a separate runtime (see below). If it approves and every check passes, the bridge merges **that exact commit**. If it requests changes, Ergo fixes them and Opus reviews again. | harness | [`ci/board_poll.py`](ci/board_poll.py) `review_loop`, `merge` |

## How the work is verified

The checks are layered. Each layer trusts only what it ran itself, never what the model said it did.

1. **While writing (every tool call).** The guard refuses out-of-scope writes and disallowed commands
   *before* they run. The MR lists every refused call.
2. **After each sub-task.** The harness diffs the sub-task's worktree and **reverts** any file outside its
   scope, even if it slipped past the guard. The MR lists every reverted file.
3. **After the session: the harness's own test run.** The harness runs the use case's `verify` commands from
   `usecase.yaml` itself, in a venv built from that use case's `requirements.txt`, with no credentials.
   Ergo's own claims don't count. The MR description shows the results table (pass/fail, time) and the
   output of anything that failed. Afterwards the working tree is reset, so only the commits are returned.
   - all pass → status `changes` → a normal MR;
   - any fail → status `changes_unverified` → a **draft** MR, which is never auto-merged;
   - nothing changed, or an error → no MR; the issue gets `Agent Failed` and the reason.
4. **Independent review: Claude Opus 5.5.** A separate runtime whose IAM role can call only Opus 5.5 gets
   the issue, the full diff and the coder's test results. It has **no write tools**. It checks, in order:
   - correctness against every acceptance criterion;
   - tests that are real (they'd fail without the change);
   - scope and safety (no secrets, account IDs or real cloud calls in tests; least-privilege IAM);
   - quality.

   It **re-runs the verify commands itself** and ends with a structured verdict: `approve` or
   `request_changes`, findings marked blocker / major / minor / nit, and a **quality score**: five 1–5
   scores (correctness, tests, scope and safety, code quality, docs), which the harness turns into 0–100.
   **Opus never changes the code:** it has no write tools, and nothing from its runtime is applied to the MR. Two code-enforced rules: an
   "approve" that still lists a blocker or major finding is turned into `request_changes`, and so is one
   where Opus's own test run failed. Requested changes go back to Ergo as a fix request, up to
   `REVIEW_ROUNDS` (default 2) times; after that a human takes over.
5. **Merge gate.** The bridge merges only if **all** of these hold:
   - Opus approved;
   - the coder's test run passed;
   - Opus's own test run passed;
   - the MR merges cleanly into its target (an in-memory `git merge-tree` check);
   - `AUTO_MERGE` isn't `0`.

   The merge is pinned to the reviewed commit, so any later push blocks it. On GitLab it waits for the
   pipeline if there is one. **Merge conflicts are never resolved by the agent:** the MR is labelled
   `Merge Conflict` and left to a human.
6. **Offline tests of the agent itself.** `python -m pytest agentcore/agent/tests ci/tests` (110 tests). They
   cover scope, the guard, the Ergo-only and Opus-only settings, planning and multi-commit runs, review
   verdict rules, new-use-case scaffolding, and the bridge end to end against a real git remote:
   branches, one MR per issue, `/fix`, review → fix → re-review → merge, and merge conflicts.

Every MR/PR description shows:
- the agent's summary;
- the sub-task commits;
- the test results table;
- reverted files and refused tool calls;
- the Opus review: decision, quality score, findings table, and Opus's own test run.

So everything that decided the merge can be read on the MR itself.

## Built by the Ergo agent: the scoreboard

**[→ SCOREBOARD.md](https://gitlab.aws.dev/skoppar/sample-ergo-solution-builder/-/blob/scoreboard/SCOREBOARD.md)**
(on GitHub: `https://github.com/<owner>/<repo>/blob/scoreboard/SCOREBOARD.md`)

Every issue the agent worked on, with how Ergo did: first-try tests, Opus's first verdict, **Opus's quality
score** (0–100, first → final), review rounds to approval, findings by severity, human `/fix` requests,
sub-tasks, commits, turns and time. It lives on its own `scoreboard` branch (data in `runs/<issue>.json`, plus
`scoreboard.csv`). It is updated **automatically** when an agent run ends and on every merge to the default
branch (the `scoreboard` CI job), so this link never changes and nobody edits the page by hand.

## Layout

```
usecases/<name>/          one solution per folder (usecase.yaml + AGENT.md + its code, notebooks, tests)
agentcore/                the coding agent: runtime code, Dockerfile, IAM policies, deploy.sh
ci/                       board_poll.py (the CI bridge), connectivity diagnostics, tests
docs/diagrams/            the two diagrams above (three.js sources, renderer, icons)
SETUP.md                  step-by-step setup: Bedrock access, deploy.sh, token, CI/CD variables, board, schedule
.gitlab-ci.yml            GitLab triggers        .github/workflows/   GitHub triggers
```

## Quick start

```bash
# Try the first use case on your laptop (no AWS account needed)
cd usecases/pytorch-with-ray-on-eks-trainium && cat README.md

# Board-agent offline tests (needs pytest, PyYAML, boto3)
python -m pytest -q agentcore/agent/tests ci/tests

# Preview the agent's AWS deployment (read-only), then deploy: the full setup is SETUP.md
./agentcore/deploy.sh --account <id> --plan
```
