# Board agent: issue → "In Progress" → Amazon Ergo 1.0 writes the code → Claude Opus 5.5 reviews → merge

Drag an issue into **In Progress** on the board. Within about 10 minutes:

1. The issue is routed to a **use case** (`usecases/<name>/`): from its `Usecase: <name>` label, or, if it has
   none, **Ergo decides** (an existing use case, or a new one) and the label is added.
2. A **new** use case is scaffolded first: Ergo writes `usecase.yaml`, `AGENT.md`, `requirements.txt` and
   `README.md`, and the harness checks them and builds the test venv. Nobody creates folders by hand.
3. Ergo plans the work and runs sub-task agents (in parallel where their files don't overlap). Every agent
   of the run commits to the **same branch, `agent/<issue>-<use case, cut at a word boundary within 12 chars>`**
   (e.g. `agent/42-cloudfront`), one commit per sub-task. One issue = one branch = one MR/PR.
4. The harness re-runs the tests and opens the MR/PR, listing the sub-task commits. **`/fix` comments,
   Opus-requested fixes and retries of that issue add commits to the same branch and the same MR/PR.**
5. **Claude Opus 5.5** (separate runtime, read-only) reviews it. Changes requested → back to Ergo (up to
   `REVIEW_ROUNDS`). Approved with every check green → **auto-merged** (on by default; `AUTO_MERGE=0` turns it off).

**Ergo writes every line of code; Opus only reviews and scores.** IAM enforces it (the coder runtime's role
can invoke only Ergo, the reviewer's role only Opus 5.5), and the reviewer session has no write tools.
Rules: [../REQUIREMENTS.md](../REQUIREMENTS.md).

**Scoreboard.** When an issue run ends, the bridge adds the run to `runs/<issue>.json` on the `scoreboard`
branch and re-renders `SCOREBOARD.md` / `scoreboard.csv` there (`ci/scoreboard.py`). The `scoreboard` CI job
(GitLab: push to the default branch; GitHub: `.github/workflows/scoreboard.yml`) marks MRs that people
merged or closed and re-renders the page. On GitLab, run it by hand with "Run pipeline", `SCOREBOARD=1`.

```
 GitLab / GitHub (board)            CI runner (the bridge)                     AWS account (us-west-2)
 ───────────────────────            ──────────────────────                     ───────────────────────
 issue → "In Progress"  ──poll──▶  ci/board_poll.py
                                    · use case? label, else ──classify──────▶  "board_agent" (Ergo only)
                                    · snapshot of the base ─▶ S3 ───────────▶   scaffold (new use case)
                                                                                plan → sub-tasks → commits
                                    · git am the commits ◀── S3 ◀───────────    verify → result.mbox/.json
 MR/PR agent/<n>-<short uc> ◀───────  · push, open MR (one per issue)
                                    · diff + head ─▶ S3 ─────────────────────▶ "board_reviewer" (Opus only)
                                    · verdict ◀── S3 ◀──────────────────────    reads, re-runs tests, verdict
 merged (AUTO_MERGE) ◀────────────  · approve: merge that sha; else Ergo fixes and Opus reviews again
```

**Why a bridge, not a webhook.** gitlab.aws.dev sits behind Midway, so AWS can't reach it and AWS IAM
can't read its OIDC discovery document. Its shared runners can reach AWS, and get AWS credentials from the
**AWS Credential Vendor**. So the runner does all GitLab work, and the runtimes only read and write one S3
prefix. They never hold a GitLab or GitHub token. On GitHub, the same script runs in Actions with OIDC.

## Writing an issue
Labels: **`Usecase: <name>`** (optional: without it Ergo picks one) and optional `panel: 07`-style labels.
For example, issue #42 labelled *"Usecase: cloudfront-sample-app"* creates `usecases/cloudfront-sample-app/`
on the branch `agent/42-cloudfront`. Issue #43 with the same label reuses that **folder** once #42 is merged,
on its own branch `agent/43-cloudfront`. The branch name keeps each issue's changes easy to spot, even after
the merge deletes the branch: the merge commit and the commit subjects say `agent/42-cloudfront` / `Resolve #42`.

While a **new** use case is still being created by an unmerged MR, other issues for it wait (label
`Agent Waiting`, one comment) rather than scaffolding the folder a second time. They start once that MR
merges or closes, and they don't hold up other issues. A body line `usecase: <name>` works like the label.
`base: <branch>` changes the base.

## Layout
| Path | What |
|---|---|
| `agent/agent.py` | AgentCore entrypoint; `AGENT_ROLE=coder` (Ergo: issue, fix, classify jobs) or `reviewer` (Opus) |
| `agent/classify.py` | Ergo, read-only: which use case an issue belongs to (existing, in-flight on a branch, or new) |
| `agent/worker.py` | one coder job: scaffold (new use case) → venv → orchestrator → verify → `result.mbox` / `result.json` |
| `agent/orchestrator.py` | planner session (read-only) → waves of sub-task sessions in git worktrees → one commit each |
| `agent/reviewer.py` | the Opus review: diff + issue + the coder's verify → reads, re-runs verify, `approve` / `request_changes` |
| `agent/usecase.py` | issue → use case (slugified label), new or existing; write scope from `usecase.yaml` (never outside its folder) |
| `agent/guard.py` | PreToolUse guard: writes only in scope; Bash allowlist; no git commit/push, pip, `aws`/`kubectl`/`eksctl`/`helm` |
| `agent/claude_runner.py` | one headless Claude Code session (Agent SDK 0.2.189): Ergo through the proxy, or Opus on Bedrock |
| `agent/ergo_proxy.py`, `agent/ergo_litellm_hooks.py` | the [Ergo sample](https://github.com/aws-samples/amazon-ai-samples/tree/main/Ergo)'s LiteLLM proxy with short-term Bedrock keys (hook vendored, MIT-0) |
| `agent/Dockerfile`, `codebuild/buildspec.yml` | arm64 image (≤ 2048 MB) with a prebuilt venv per `usecases/*/requirements.txt` |
| `iam/*.json` | runtime (Ergo only), reviewer (Opus 5.5 only), CodeBuild, CI bridge, trusts |
| `deploy.sh` | idempotent deploy of both runtimes; `--plan` prints what it would do and changes nothing |
| `../ci/board_poll.py` | the bridge (GitLab and GitHub providers): routing, branches, MRs, `/fix`, review loop, merge |

## Set up on GitLab (gitlab.aws.dev)
1. **Deploy** (creates billable resources, small when idle): `./agentcore/deploy.sh --account 146666888814`
   (`--plan` first for a preview). It prints `AGENT_RUNTIME_ARN`, `REVIEWER_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`.
2. **CI/CD variables** (Settings → CI/CD → Variables; untick *Protect variable*):

   | Variable | Value |
   |---|---|
   | `AGENT_RUNTIME_ARN`, `AGENT_JOBS_BUCKET` | from deploy.sh |
   | `REVIEWER_RUNTIME_ARN` | from deploy.sh; unset = no review, no merge |
   | `GITLAB_AGENT_TOKEN` (masked) | project access token, scopes `api` + `write_repository`; role **Developer**, or **Maintainer** for auto-merge into a protected `main` |
   | `AUTO_MERGE` (optional) | `1` = merge what Opus approved (**default**), `0` = off: Opus comments, a human merges |
   | `REVIEW_ROUNDS` (optional) | Opus → Ergo fix rounds before a human takes over, default `2` |
   | `AGENT_BASE_BRANCH`, `AGENT_FIX_USERS` (optional) | base branch; extra users allowed to `/fix` |

   `AUTO_MERGE` can also be set per schedule or per "Run pipeline" (it overrides the default in `.gitlab-ci.yml`).
3. **Auto-merge permission:** the token's user must be allowed to merge into the target branch. On a
   protected `main` with "Allowed to merge: Maintainers", give the token the **Maintainer** role (or allow
   Developers to merge). Otherwise the agent posts "Approved, but auto-merge failed" and a human merges.
4. **Schedule** (Build → Pipeline schedules): `*/10 * * * *`, variable `BOARD_AGENT=1`.

Labels `Agent Running`, `Agent Review`, `Agent Failed`, `Agent Waiting`, `Merge Conflict` and `usecase:<name>`
are created as needed.

**Follow-ups with `/fix`.** On an agent MR, the author of any issue it resolves comments `/fix <what to
change>` (or `/agent fix ...`). The next poll runs Ergo on the MR's branch and pushes new commits to the same
MR (no force-push). Then Opus reviews again. Anyone else's `/fix` gets a reply and is ignored;
`AGENT_FIX_USERS` allows more people.

## Set up on GitHub (when you copy the repo)
1. `./agentcore/deploy.sh --account <id> --github-repo <owner>/<repo>` (creates the OIDC role `board-agent-github`).
2. Repo **variables**: `AWS_ROLE_ARN`, `AWS_REGION`, `AGENT_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`, `REVIEWER_RUNTIME_ARN`,
   optional `AUTO_MERGE` (default `1`), `REVIEW_ROUNDS`, `AGENT_BASE_BRANCH`, `AGENT_FIX_USERS`. A manual run
   has an `auto_merge` input (`default`/`1`/`0`) for that run only. Allow Actions to create pull requests.
   Branch protection that requires reviews blocks the bot's merge, so allow it or merge by hand.
3. Trigger: the label **In Progress**, or a Projects v2 *Status* column (`GH_PROJECT_TOKEN`, `PROJECT_*`).

## Guardrails (outermost first)
1. **IAM.** Coder role: Ergo inference profiles only. Reviewer role: Claude Opus 5.5 only. Both read and
   write only `agent-jobs/*`. The CI role can only invoke these two runtimes and use that prefix.
2. **No forge tokens in AWS.** The runner pushes only to `agent/<n>-<short use case>` branches, never to the base.
3. **Scope.** `usecase.yaml: scope` limits writes, and it may only grant paths inside its own folder
   (an agent-written manifest can't widen itself). The scaffold session may write only the four manifest
   files. CI files, `agentcore/`, `.github/`, `docs/misc/` and `.state/` are never writable. Out-of-scope
   edits are refused, and anything that slipped through is reverted.
4. **Human-only actions.** No `aws`, `kubectl`, `eksctl`, `helm`, `pip`, `create_cluster`, the real-AWS
   notebook, or `--real`. Sessions' subprocesses get no credentials, and tests run offline or on emulators.
   Deploying a use case's real AWS resources is a human step.
5. **Merge gate.** Merge only if Opus approves with no blocker or major finding, Opus's own run of the
   verify commands passes, the coder's verify passed, the merge is pinned to the reviewed sha (a later push
   blocks it), and `AUTO_MERGE` isn't `0`.
6. **Merge conflicts are a human's job.** Before every review round and before merging, the bridge test-merges
   the MR into its target in memory (`git merge-tree`). On a conflict it stops (no review, no merge), lists
   the files on the MR, and labels the issue `Merge Conflict`. It never rebases or resolves anything. Once
   you've resolved it, merge it yourself, or comment `/fix ...` to send it back through Ergo and Opus. The
   label clears on the next agent run that finds no conflict.

## What has been tested
| | Status |
|---|---|
| Offline unit tests (`python -m pytest agentcore/agent/tests ci/tests`): scope, guard, Ergo-only / Opus-only env, orchestrator plans and multi-commit runs, reviewer verdict rules, **new use case scaffold → build**, venv reuse by requirements hash, Ergo routing, bridge end to end against a real git remote (**branch `agent/<n>-<short use case>` per issue, sub-task commits listed, retry and `/fix` reuse the same MR, second issue of a new use case waits**, routing + label, draft, `/fix` by the issue author only, **merge conflicts handed to a human (no review, no merge, comment once)**, review → Ergo fix → re-review → merge of the reviewed sha, `AUTO_MERGE` on/off) | ✅ 110 passed |
| `deploy.sh`, coder runtime (account 146666888814, us-west-2) | ✅ image 934 MB, runtime READY, Ergo proxy up |
| GitLab runner → AWS via the credential vendor | ✅ |
| **Not run yet** | the reviewer runtime (next deploy creates it), a real issue → MR → review → merge run, the GitHub workflow |

## Known limits
- **Ergo through LiteLLM** is a translated path (Anthropic Messages → Responses API). The first real runs will show how well long sessions hold up.
- **Venvs for new or changed requirements** are built during the job (pip with no credentials). A use case with heavy dependencies pays that time on its first job per runtime session. Redeploying bakes merged use cases into the image.
- **One branch per issue.** Two open issues of the same existing use case get separate MRs from `main`. If they touch the same lines, the second one conflicts once the first merges, and a human resolves it (see Guardrails).
- **Budget** is capped by `max_turns` and the runtime's 8-hour lifetime. There's no dollar cap for Ergo yet.
