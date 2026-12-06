# Requirements

The rules this repo is built to. Each one says where it is enforced, so a change that breaks a rule
should also break a test. When a rule changes, update this file in the same commit.

## 1. Who writes and who reviews

| # | Requirement | Enforced by |
|---|---|---|
| R1.1 | **All code is written by Amazon Ergo 1.0** (`global.amazon.ergo-1.0`). The sample exists to test Ergo; don't switch to another coding model. | coder runtime IAM allows only the Ergo inference profiles (`agentcore/iam/runtime-policy.json`); every Claude Code model slot points at Ergo with no fallback (`ergo_proxy.claude_settings`, `tests/test_ergo_env.py`) |
| R1.1a | **Test-only exception, off by default:** the CI/CD variable `ERGO_FALLBACK_MODEL` (e.g. `deepseek.v3.2`) lets the coder use another Bedrock model **only when Bedrock refuses Ergo** (HTTP 400/403/404), to test the end-to-end flow while Ergo access is pending. The runtime honours only the one model `deploy.sh --fallback-model` allowed (and granted in IAM). The model that really wrote the code is recorded on the result, the MR (a warning) and the scoreboard. | `board_poll.dispatch`, `ergo_proxy.fallback_for`, `ergo_proxy.ergo_rejected`, `agent.note_model`, `board_poll.mr_body`, `deploy.sh --fallback-model`, `tests/test_ergo_env.py`, `ci/tests/test_board_poll.py` |
| R1.2 | **Claude models never change code in a PR.** Claude Opus 5.5 only reviews and scores the PR's quality. | the reviewer session gets no write tools (`claude_runner.ClaudeRunner.tools`, `tests/test_reviewer.py`); its result holds only a verdict, and the bridge never applies anything from the reviewer runtime; requested changes go back to Ergo |
| R1.3 | Reviewer: **Claude Opus 5.5** in its own runtime, whose IAM role can invoke only Opus 5.5. | `agentcore/iam/reviewer-policy.json`, `tests/test_reviewer.py::test_iam_keeps_the_models_apart` |
| R1.4 | Opus gives each PR a quality score: five 1–5 scores (correctness, tests, scope and safety, code quality, docs), and an overall 0–100 that the harness computes. It's shown on the PR and on the scoreboard. | `reviewer.parse_scores`, `board_poll.review_comment`, `ci/scoreboard.py` |

## 2. Issues and use cases

| # | Requirement | Enforced by |
|---|---|---|
| R2.1 | Users write a plain issue: a title, a description and, optionally, a `Usecase: <name>` line in the body or a label. No YAML, CI or folder setup. | `board_poll.usecase_of` |
| R2.2 | If an issue names no use case, **Ergo decides** whether it belongs to an existing use case or a new one, and the label is added. | `agentcore/agent/classify.py`, `board_poll.classify_issue` |
| R2.3 | A new use case's folder (`usecase.yaml`, `AGENT.md`, `requirements.txt`, `README.md`) is scaffolded automatically by Ergo and validated by the harness. | `worker.scaffold`, `usecase.resolve` |
| R2.4 | The same use case always reuses the same folder. A second issue for a new use case whose MR isn't merged yet waits (`Agent Waiting`); it doesn't scaffold the folder twice. | `board_poll.blocked_by`, `defer` |
| R2.5 | A use case's write scope never reaches outside its own folder. | `usecase.resolve` (scope check) |

## 3. Branches, commits and MRs/PRs

| # | Requirement | Enforced by |
|---|---|---|
| R3.1 | One branch per issue, named `agent/<issue number>-<use case cut at a word boundary within 12 chars>` (e.g. `agent/42-cloudfront`), so each issue's changes are easy to spot even after the branch is deleted. | `board_poll.branch_name`, `BRANCH_HINT` |
| R3.2 | One MR/PR per issue. Multiple sub-task agents on one issue, `/fix` requests from the author, review fixes and retries all commit to that same branch and MR/PR. | `board_poll.run_issue`, `run_fix`, `apply_result` |
| R3.3 | One commit per sub-task, listed in the MR description. | `orchestrator.py`, `board_poll.mr_body` |
| R3.4 | Only the authors of the linked issues (plus `AGENT_FIX_USERS`) may request `/fix`. | `board_poll.pending_fixes` |
| R3.5 | The bot never pushes to the base branch. It pushes only `agent/*` branches and the `scoreboard` branch. | `board_poll.py` |

## 4. Merging

| # | Requirement | Enforced by |
|---|---|---|
| R4.1 | Auto-merge is configurable with `AUTO_MERGE`; **it is on by default**. `0`/`false`/`no`/`off` turn it off. | `board_poll.auto_merge_enabled`, `.gitlab-ci.yml`, `.github/workflows/board-agent.yml` |
| R4.2 | Merge only if: Opus approved, the coder's tests passed, Opus's own test run passed, there's no merge conflict, and the merge is pinned to the reviewed commit. | `board_poll.review_loop`, `merge` |
| R4.3 | **Merge conflicts are always resolved by a human.** The agent never rebases or resolves; it labels the MR `Merge Conflict`, lists the files once, and stops. | `board_poll.merge_conflicts`, `hand_conflict_to_human` |

## 5. Scoreboard

| # | Requirement | Enforced by |
|---|---|---|
| R5.1 | Ergo's performance on every issue is published on a page (`SCOREBOARD.md` on the `scoreboard` branch). The main README links to it statically. | `ci/scoreboard.py`, `board_poll.record` |
| R5.2 | The scores refresh automatically when an agent run ends and on every merged MR/PR. | `scoreboard` job in `.gitlab-ci.yml`, `.github/workflows/scoreboard.yml`, `board_poll.refresh_scoreboard` |
| R5.3 | Every number comes from the harness's own test runs and the reviewer's verdicts, never from the model's claims. | `ci/scoreboard.py` |

## 6. Safety

| # | Requirement | Enforced by |
|---|---|---|
| R6.1 | GitLab/GitHub tokens never reach AWS. The runtimes read and write only one S3 prefix. | bridge design (`ci/board_poll.py`), `agentcore/iam/*` |
| R6.2 | Agents never create real cloud resources: no `aws`, `kubectl`, `eksctl`, `helm`, `pip`, `create_cluster`, real-AWS notebooks or `--real`. Tests run offline or on emulators. Deploying real resources is a human step. | `guard.py` (`HUMAN_ONLY`, Bash allowlist) |
| R6.3 | Session subprocesses run without the runtime's AWS credentials (sandboxed with bubblewrap). | `claude_runner.py`, `agentcore/agent/Dockerfile` |
| R6.4 | CI files, `agentcore/`, `.github/`, `docs/misc/` and `.state/` are never writable by an agent. | `guard.py` |
| R6.5 | No account IDs, secrets or personal details in public docs. | review rule (R1.4 "scope and safety") |

## 7. Platforms

| # | Requirement | Enforced by |
|---|---|---|
| R7.1 | GitLab (in use) and GitHub (for when the repo is copied) share one backend. Any change to one trigger is made to the other too. | `.gitlab-ci.yml` ↔ `.github/workflows/*.yml`; platform differences only in `ci/board_poll.py` providers |

## 8. Repository hygiene

| # | Requirement | Enforced by |
|---|---|---|
| R8.1 | From `docs/`, only `docs/diagrams/` is committed (the solution diagram, its renderer and icons). `docs/misc/` and the vendored three.js (`docs/diagrams/vendor/`) stay local. | `.gitignore` |
| R8.2 | Local planning notes stay out of git. | `.git/info/exclude` |
| R8.3 | The first use case (`pytorch-with-ray-on-eks-trainium`) was built with Claude Opus 5.5, not by the Ergo agent. The README says so. | `README.md` disclaimer |
