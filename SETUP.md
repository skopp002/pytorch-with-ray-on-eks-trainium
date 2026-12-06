# Setting up the board agent

How to go from an empty AWS account and a GitLab project to "drag an issue to **In Progress**, get a reviewed,
merged MR". The GitHub variant is at the end. What each part does once it's running is in
[README.md](README.md); the rules it's built to are in [REQUIREMENTS.md](REQUIREMENTS.md).

![Solution architecture](docs/diagrams/solution-architecture.png)

*Amber: what `deploy.sh` does, once and after each change to `agentcore/`. Purple, green, blue and orange: what
happens on every scheduled run. Rose: steps a person does. Source: [`solution-architecture.html`](docs/diagrams/solution-architecture.html);
re-render with `docs/diagrams/render_diagrams.sh`.*

## What you need

| | |
|---|---|
| AWS | an account, region **us-west-2**, and credentials on your laptop that can create IAM roles, S3, ECR, CodeBuild and AgentCore resources (e.g. `aws sso login`) |
| Tools | AWS CLI v2, `python3`, `zip`, `git` |
| GitLab | a project you maintain, on the shared runners that have the AWS Credential Vendor (gitlab.aws.dev) |

Nothing here runs on your laptop after setup: the bridge runs in GitLab CI and both agents run in Amazon
Bedrock AgentCore Runtime.

## What you set, and where

Everything else is created by `deploy.sh`. There is **no personal access token**: the agent uses a *project*
access token, so it acts as a bot of this one project, not as you.

| Where | What you set | Step |
|---|---|---|
| AWS console → Amazon Bedrock | model access for Amazon Ergo 1.0 and Claude Opus 5.5 (optional: DeepSeek V3.2 for the test fallback) | [1](#1-bedrock-model-access) |
| Your laptop | AWS credentials (`aws sso login`), then `deploy.sh --account <id> --gitlab-project <group>/<project>` | [3](#3-deploy) |
| GitLab → Settings → **Access tokens** | a **project** access token: scopes `api` + `write_repository`, role Developer (Maintainer to auto-merge into a protected `main`) | [4](#4-gitlab-project-access-token) |
| GitLab → Settings → CI/CD → **Variables** (all Protected) | `GITLAB_AGENT_TOKEN` (the token, also Masked), and from `deploy.sh`'s output: `AWS_CREDS_TARGET_ROLE`, `AGENT_RUNTIME_ARN`, `REVIEWER_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`. Optional: `AUTO_MERGE`, `REVIEW_ROUNDS`, `AGENT_BASE_BRANCH`, `AGENT_FIX_USERS`, `ERGO_FALLBACK_MODEL` | [5](#5-cicd-variables) |
| GitLab → Plan → **Issue boards** | a list for the label `In Progress` | [6](#6-the-board) |
| GitLab → Build → **Pipeline schedules** | interval `*/10 * * * *` on the default branch, variable `BOARD_AGENT` = `1` | [7](#7-the-schedule) |
| GitLab → Build → Pipelines → **Run pipeline** (one-off) | `DIAGNOSE` = `1` (check AWS access), `BOARD_AGENT` = `1` + `ISSUE_NUMBER` = `<n>` (run one issue now), `SCOREBOARD` = `1` (re-render the scoreboard) | [8](#8-first-run) |

## 1. Bedrock model access

The coder may call only **Amazon Ergo 1.0** and the reviewer only **Claude Opus 5.5** (IAM enforces it). Check
that your account can invoke both:

```bash
aws bedrock-runtime converse --region us-west-2 --model-id global.amazon.ergo-1.0 \
  --messages '[{"role":"user","content":[{"text":"Reply OK"}]}]' --query 'output.message.content[0].text'
aws bedrock-runtime converse --region us-west-2 --model-id global.anthropic.claude-opus-5-5 \
  --messages '[{"role":"user","content":[{"text":"Reply OK"}]}]' --query 'output.message.content[0].text'
```

"The provided model identifier is invalid" for Ergo means the account doesn't have Ergo access yet. You can
still test the whole flow with the [test fallback](#9-optional-test-fallback-while-ergo-access-is-pending).

## 2. Preview the deployment

```bash
./agentcore/deploy.sh --account <id> --plan        # prints every change; changes nothing
```

## 3. Deploy

From a **clean checkout** (the image is built from your working tree, uncommitted changes included):

```bash
./agentcore/deploy.sh --account <id> --gitlab-project <group>/<project>
```

About 15 minutes, mostly the image build. It is idempotent: re-run it after any change to `agentcore/` or a use
case's `requirements.txt`. What it creates (all named `board-agent…`):

| Step | Resource | Purpose |
|---|---|---|
| 1 | S3 bucket `board-agent-jobs-<account>-<region>` | job hand-off (`agent-jobs/`, deleted after 14 days) and the build source (`build/`, 30 days). Public access blocked |
| 2 | ECR repository `board-agent` | the agents' container image (scan on push) |
| 3 | IAM roles `board-agent-runtime` (coder: Ergo only), `board-agent-reviewer` (Opus 5.5 only), `board-agent-codebuild` | least privilege per component; each runtime role reaches only `agent-jobs/*`, its logs and the image |
| 4–5 | CodeBuild project `board-agent-image` | builds the arm64 image from `build/source.zip` and pushes it to ECR. No Docker on your laptop |
| 6 | AgentCore runtimes `board_agent` (coder) and `board_reviewer` (reviewer) | the two agents, pinned to the new image digest |
| 7 | IAM role `gitlab-ci-agent-bridge` + inline policy `board-agent-bridge` | what CI may do in AWS: invoke those two runtimes and read/write `agent-jobs/*`. Nothing else |

The GitLab role is trusted only by the GitLab runners' role, for your group and project
([`agentcore/iam/bridge-trust-gitlab.json`](agentcore/iam/bridge-trust-gitlab.json)). `deploy.sh` creates it
only if it doesn't exist; it never changes an existing role's trust. To restrict it further to pipelines
started by one user, add `"aws:PrincipalTag/GitLab:User": "<username>"` to its trust condition.

At the end it prints the values for step 5.

## 4. GitLab project access token

Settings → Access tokens → **Add new token**: scopes `api` and `write_repository`. Role **Developer** is enough
to push `agent/*` branches, open MRs and comment. For **auto-merge into a protected `main`**, the role must be
allowed to merge there: **Maintainer**, or allow Developers to merge on that branch. Otherwise Opus approves,
the agent posts "Approved, but auto-merge failed", and a person merges.

## 5. CI/CD variables

Settings → CI/CD → Variables. **Tick "Protect variable" on every one.** The bridge runs only from the protected
default branch, and with every variable protected, pipelines on other branches (including the `agent/*`
branches the bot pushes, whose code Ergo wrote) get no GitLab token and no AWS credentials.

| Variable | Value | Protect | Mask |
|---|---|---|---|
| `GITLAB_AGENT_TOKEN` | the token from step 4. **The only secret** | ✅ | ✅ |
| `AWS_CREDS_TARGET_ROLE` | `arn:aws:iam::<id>:role/gitlab-ci-agent-bridge` (printed by `deploy.sh`). Not set in `.gitlab-ci.yml`, so only protected pipelines get AWS credentials | ✅ | optional |
| `AGENT_RUNTIME_ARN` | coder runtime ARN, printed by `deploy.sh` | ✅ | no need |
| `REVIEWER_RUNTIME_ARN` | reviewer runtime ARN, printed by `deploy.sh`. Unset = no review, no merge | ✅ | no need |
| `AGENT_JOBS_BUCKET` | bucket name, printed by `deploy.sh` | ✅ | no need |
| `AUTO_MERGE` *(optional)* | `1` (default) merges what Opus approved with every check green; `0`: Opus comments, a person merges | ✅ | no |
| `REVIEW_ROUNDS` *(optional)* | Opus → Ergo fix rounds before a person takes over (default `2`) | ✅ | no |
| `AGENT_BASE_BRANCH`, `AGENT_FIX_USERS` *(optional)* | branch the agent starts from (default: the default branch); extra users allowed to `/fix` | ✅ | no |
| `ERGO_FALLBACK_MODEL` *(optional, test only)* | empty = Ergo only. See step 9 | ✅ | no |

ARNs, the bucket name and switches aren't secrets: masking them only hides them in job logs, which makes
failures harder to read.

## 6. The board

Plan → Issue boards: add a list for the label **In Progress** (create the label if it doesn't exist). Moving an
issue into that list is what starts the agent. The agent creates its own labels as needed: `Agent Running`,
`Agent Review`, `Agent Failed`, `Agent Waiting`, `Merge Conflict`, `usecase:<name>`.

## 7. The schedule

Build → Pipeline schedules → **New schedule**: interval `*/10 * * * *`, target branch the protected default
branch, variable `BOARD_AGENT` = `1`. The schedule runs as its owner, so the owner must be someone the role's
trust allows.

## 8. First run

1. Check the AWS connection: Build → Pipelines → **Run pipeline** on the default branch with `DIAGNOSE` = `1`.
   The `aws-credential-vendor-test` job should print a role session in your account.
2. Write an issue (a title and a description; optionally a line `Usecase: <name>`) and drag it to
   **In Progress**.
3. Wait for the schedule, or **Run pipeline** now with `BOARD_AGENT` = `1` and `ISSUE_NUMBER` = `<n>`.
4. The issue gets `Agent Running`, then an MR from `agent/<n>-<use case>` with the sub-task commits and test
   results, then Opus's review with a quality score, then the merge. The run is recorded on the scoreboard
   (`SCOREBOARD.md` on the `scoreboard` branch).

If it fails, the issue gets `Agent Failed` and a comment with the error. The board-agent job log has the
bridge's side; the agents' logs are in CloudWatch under `/aws/bedrock-agentcore/runtimes/`. To retry, remove
`Agent Failed` and move the issue back to In Progress.

## 9. Optional: test fallback while Ergo access is pending

Off by default, and it takes two switches:

1. **Allow it** (once): `./agentcore/deploy.sh --account <id> --fallback-model deepseek.v3.2`. This adds the inline
   policy `board-agent-runtime-fallback` (that one model only) and tells the coder runtime it may use it.
2. **Turn it on** (per pipeline): CI/CD variable `ERGO_FALLBACK_MODEL` = `deepseek.v3.2`.

The coder still tries Ergo first and switches only if Bedrock refuses Ergo. The MR shows a **Test fallback**
warning and the scoreboard names the model that wrote the code. Turn it off by clearing the variable; remove the
permission by deploying again without `--fallback-model`.

## Changing or removing it

- **Code changes** to `agentcore/` (or a use case's `requirements.txt`): commit, then re-run step 3.
- **Pause** the agent: deactivate the schedule. **Stop auto-merging**: `AUTO_MERGE` = `0`.
- **Remove**: delete the schedule and variables, then the AgentCore runtimes `board_agent` and `board_reviewer`,
  the CodeBuild project, the ECR repository, the S3 bucket and the `board-agent-*` IAM roles (and the
  `board-agent-bridge` policy on `gitlab-ci-agent-bridge`).

## GitHub instead of GitLab

1. `./agentcore/deploy.sh --account <id> --github-repo <owner>/<repo>`: creates the OIDC provider (if needed) and
   the role `board-agent-github`, trusted only by that repository's workflows.
2. Repository **variables**: `AWS_ROLE_ARN` (printed), `AWS_REGION` (`us-west-2`), `AGENT_RUNTIME_ARN`,
   `REVIEWER_RUNTIME_ARN`, `AGENT_JOBS_BUCKET`, and the same optional ones as step 5. The workflow uses its own
   `GITHUB_TOKEN`, so there is no token to create.
3. Settings → Actions → General → Workflow permissions: allow GitHub Actions to create pull requests. Branch
   protection that requires reviews blocks the bot's merge, so allow it or merge by hand.
4. Trigger: the label **In Progress**, or a Projects v2 *Status* column (`GH_PROJECT_TOKEN`, `PROJECT_OWNER`,
   `PROJECT_NUMBER`, `PROJECT_OWNER_TYPE`).
