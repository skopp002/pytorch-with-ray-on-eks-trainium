# Board agent: issue → "In Progress" → coding agent on AgentCore (Amazon Ergo 1.0) → MR / PR

Drag an issue into **In Progress** on the board. Within about 10 minutes a coding agent picks it up, works
on it inside the issue's use-case folder, runs the use case's tests, and opens a merge request (GitLab)
or pull request (GitHub). The issue then moves to **Agent Review**. Every LLM call goes to **Amazon
Ergo 1.0** (`global.amazon.ergo-1.0`), and IAM allows no other model.

```
 GitLab / GitHub (board)            CI runner (the bridge)                       AWS account (us-west-2)
 ───────────────────────            ──────────────────────                       ───────────────────────
 issue → "In Progress"  ──poll──▶  ci/board_poll.py                              AgentCore Runtime "board_agent"
                                    · claim: label "Agent Running"                (agentcore/agent, arm64 image)
                                    · git archive base ──▶ S3 agent-jobs/<id>/input ──▶ worker.py
                                    · InvokeAgentRuntime ───────────────────────▶   · Claude Code (Agent SDK)
                                                                                    │   └▶ LiteLLM :4747 (127.0.0.1)
                                                                                    │       └▶ Bedrock Responses API
                                                                                    │           global.amazon.ergo-1.0
                                    · wait for output/result.json ◀── S3 ◀──────    · scope check + verify commands
 MR/PR from agent/issue-<n> ◀──────  · git apply, push, open MR/PR                   · result.patch + result.json
 issue → "Agent Review" ◀──────────  · comment + relabel
```

**Why a bridge, not a webhook.** gitlab.aws.dev sits behind Midway, so AWS can't reach it and AWS IAM
can't read its OIDC discovery document (`CreateOpenIDConnectProvider` fails). Its shared runners can reach
AWS, though, and they get AWS credentials from the **AWS Credential Vendor**. So the runner does all GitLab
work, and the runtime only reads and writes one S3 prefix. The runtime never holds a GitLab or GitHub token.
On GitHub, the same script runs in Actions with OIDC.

## Layout
| Path | What |
|---|---|
| `agent/agent.py` | AgentCore entrypoint: validates the payload, runs the job as an async task (HealthyBusy), stops its session when done |
| `agent/worker.py` | one job: S3 snapshot → Claude Code session → revert out-of-scope edits → verify → `result.patch` / `result.json` |
| `agent/usecase.py` | issue → use case (`usecase:<name>` label or the only one) and param (`panel: 07`); write scope from `usecase.yaml`; verify commands |
| `agent/guard.py` | PreToolUse guard: writes only in scope; Bash allowlist; no git commit/push, network, `aws`/`kubectl`/`eksctl`/`helm`, or `create_cluster` |
| `agent/claude_runner.py` | one headless Claude Code session (Claude Agent SDK 0.2.189), every model slot set to Ergo |
| `agent/ergo_proxy.py`, `agent/ergo_litellm_hooks.py` | the [Ergo sample](https://github.com/aws-samples/amazon-ai-samples/tree/main/Ergo)'s LiteLLM proxy (`litellm[proxy]==1.108.1`) with short-term Bedrock keys from the runtime role. The hook is vendored unchanged (MIT-0) |
| `agent/Dockerfile`, `codebuild/buildspec.yml` | arm64 image built in CodeBuild from an S3 source zip, with one test venv per `usecases/*/requirements.txt` |
| `iam/*.json` | every policy, as templates: runtime (Ergo only + its S3 prefix), CodeBuild, CI bridge, trusts |
| `deploy.sh` | idempotent deploy; `--plan` prints what it would do and changes nothing |
| `../ci/board_poll.py` | the bridge, with a GitLab provider and a GitHub provider |
| `../.gitlab-ci.yml`, `../.github/workflows/board-agent.yml` | the two triggers, which run the same script |

## Set up on GitLab (gitlab.aws.dev)
Done already: the role `gitlab-ci-agent-bridge` (trusted by the credential vendor's jump role for
`skoppar/sample-ergo-solution-builder`, user `skoppar`) and the board list **In Progress**.

1. **Deploy** (you run this; it creates billable resources, small when idle):
   ```bash
   ./agentcore/deploy.sh --account 146666888814 --plan     # read-only preview
   ./agentcore/deploy.sh --account 146666888814            # ~20 min, mostly the image build
   ```
   It prints `AGENT_RUNTIME_ARN` and `AGENT_JOBS_BUCKET`, and adds the `board-agent-bridge` policy to
   `gitlab-ci-agent-bridge`.
2. **CI/CD variables** (Settings → CI/CD → Variables; untick *Protect variable*):
   `AGENT_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`, `AGENT_BASE_BRANCH`, and `GITLAB_AGENT_TOKEN` (**masked**).
   The token is a project access token (Settings → Access tokens) with role Developer and scopes `api` and `write_repository`.
3. **Schedule** (Build → Pipeline schedules → New): every 10 minutes (`*/10 * * * *`), branch = the
   branch that holds this code, variable `BOARD_AGENT=1`.
4. **Try it:** create an issue, for example *"Panel 07: print the resumed step number"* with the body
   line `panel: 07`, and drag it to **In Progress**. To run it now instead of waiting: Run pipeline with
   `ISSUE_NUMBER=<n>`.

The labels `Agent Running`, `Agent Review` and `Agent Failed` are created on the first run.

**Follow-ups with `/fix`.** On the agent's MR, the **issue's author** comments `/fix <what to change>` (also
`/agent fix ...`, in a normal or a diff comment). The next poll runs the agent on the MR's branch with the
request, the other review comments and the previous report. It pushes **one new commit to the same MR**
(no force-push) and replies with the summary and verify table. The agent acknowledges each `/fix` once and
never repeats it. A `/fix` from anyone else gets a reply and is ignored. `AGENT_FIX_USERS` (comma-separated)
allows more people. On GitHub, a `/fix` comment starts the workflow at once; on GitLab, the next scheduled run picks it up. Add **Agent
Review** as a board list if you want to see it there. To retry a failed issue, move it back to **In Progress**.

## Set up on GitHub (when you copy the repo)
1. `./agentcore/deploy.sh --account <id> --github-repo <owner>/<repo>` creates the GitHub OIDC
   provider (if missing) and the role `board-agent-github`, scoped to that repo.
2. Repo **variables**: `AWS_ROLE_ARN`, `AWS_REGION=us-west-2`, `AGENT_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`,
   `AGENT_BASE_BRANCH`. Settings → Actions → General: allow Actions to create pull requests.
3. Trigger: the label **In Progress**. For a Projects v2 board's *Status* column instead, add the secret
   `GH_PROJECT_TOKEN` (Projects: read) and the variables `PROJECT_OWNER`, `PROJECT_NUMBER`, `PROJECT_OWNER_TYPE`.
4. Remove the `AWS_CREDS_TARGET_ROLE` line from `.gitlab-ci.yml`, or the whole file, if GitLab is gone.

## Guardrails (outermost first)
1. **IAM.** The runtime role can call only the Ergo inference profiles (plus `CallWithBearerToken` for
   short-term keys), read and write `agent-jobs/*` in its bucket, write its logs, and stop its own sessions.
   The CI role can only invoke this runtime and use the same prefix.
2. **No forge tokens in AWS.** The GitLab/GitHub token stays in CI. The runtime returns a patch, and the
   runner pushes it to `agent/issue-<n>` (never to the base branch) and opens a **review** MR/PR.
   Failing verify means a **draft**.
3. **Scope.** `usecase.yaml: scope` limits writes (a panel issue: that panel, shared code, its specs).
   The guard refuses out-of-scope edits, and the worker reverts anything that slipped through, before
   and after verify. CI files, `agentcore/`, `docs/misc/` and `.state/` are never writable.
4. **Human-only actions.** The guard refuses the real-AWS notebook, `create_cluster`, `aws`, `kubectl`,
   `eksctl`, `helm`, and `--real` checks. The session's subprocesses get no credentials
   (`CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1`), and the use case's tests run on its laptop emulator.
5. **Honest results.** The harness re-runs the verify commands itself and puts the table, failing
   output, reverted files and refused tool calls in the MR/PR description.

## What has been tested
| | Status |
|---|---|
| Offline unit tests (`python -m pytest agentcore/agent/tests ci/tests`): scope against the real use case, guard, Ergo-only env + IAM, worker end to end with a scripted model (out-of-scope edits reverted), runtime payload validation, bridge end to end against a real temp git remote (push, MR, labels, draft on failing verify), `/fix` parsing, authorization (issue author only), handled-once, and a fast-forward commit on the same branch | ✅ 48 passed |
| `deploy.sh` to account 146666888814 (us-west-2) | ✅ image 934 MB (AgentCore caps images at 2048 MB), runtime READY, test invoke answered, Ergo proxy up (`global.amazon.ergo-1.0`) |
| GitLab runner → AWS (STS, S3, AgentCore endpoints), credential vendor → `gitlab-ci-agent-bridge` | ✅ CI jobs on gitlab.aws.dev |
| **Not run yet** | a Claude Code session through Ergo inside AgentCore, a full issue → MR run, a `/fix` round trip, the GitHub workflow |

## Known limits (v1)
- **One session per issue.** The reference repo's plan → sub-task → acceptance orchestrator isn't ported yet. Here the guard and scope keep one session on track. Porting it is the next step if issues get bigger.
- **Ergo through LiteLLM** is a translated path (Anthropic Messages → Responses API). Tool use is what the Ergo sample supports. The first real run will show how well it holds up over long sessions.
- **Budget** is capped by `max_turns` (`usecase.yaml: max_turns`, default 60) and the runtime's 8-hour lifetime. The Agent SDK can't price Ergo, so there's no dollar cap yet.
