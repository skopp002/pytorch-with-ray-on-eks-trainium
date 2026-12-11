#!/usr/bin/env bash
# Deploy the board agent's AWS side (idempotent; safe to re-run after a code change).
#
#   ./agentcore/deploy.sh --account <12-digit id> [--region us-west-2] [--plan] [--skip-build]
#                         [--gitlab-project <group>/<project>] [--bridge-role gitlab-ci-agent-bridge]
#                         [--github-repo <owner>/<name>] [--fallback-model <id>|off]
#
# The step-by-step setup (Bedrock access, GitLab token, variables, board, schedule) is in SETUP.md.
#
# Creates or updates, all named "$NAME" (board-agent):
#   S3   $NAME-jobs-<account>-<region>   job hand-off (agent-jobs/*, expires after 14 days) + build/ (30 days)
#   ECR  $NAME                           the runtime image (scan on push)
#   IAM  $NAME-runtime                   coder role: Ergo only, its S3 prefix, logs, ECR pull, stop own session
#        (+ $NAME-runtime-fallback       only with --fallback-model: that one model)
#   IAM  $NAME-reviewer                  reviewer role: Claude Opus 5.5 only, same S3/logs/ECR
#   IAM  $NAME-codebuild                 builds the arm64 image from the S3 source zip (no local docker)
#   CodeBuild $NAME-image                ARM_CONTAINER, privileged
#   AgentCore runtimes board_agent (coder) and board_reviewer (reviewer), PUBLIC network
# and adds an inline policy "board-agent-bridge" to the CI role: InvokeAgentRuntime on those two runtimes + the
# agent-jobs/ prefix. The CI role is the GitLab credential-vendor role (--bridge-role; created from
# iam/bridge-trust-gitlab.json if --gitlab-project is given and it doesn't exist yet; an existing role's trust is
# never changed) or the GitHub OIDC role $NAME-github (--github-repo).
#
# The image is built from THIS working tree, uncommitted changes included: deploy from a clean checkout.
#
# Needs: aws CLI v2, python3, zip, and credentials for --account (e.g. `aws sso login`).
# --plan prints what it would do and changes nothing. --skip-build reuses the image already in ECR
# (e.g. to finish a run whose build succeeded but whose shell lost its connection).
# --fallback-model (TEST ONLY, default off): ALLOWS one Bedrock model, e.g. deepseek.v3.2, as the coder's fallback:
# inline policy $NAME-runtime-fallback for that one model, and runtime env ERGO_FALLBACK_ALLOWED. It is switched
# on per run by the CI/CD variable ERGO_FALLBACK_MODEL (same value), and used only if Bedrock refuses Ergo.
# Deploying without the flag removes the policy and the allowance.
set -euo pipefail

ACCOUNT="" REGION="us-west-2" BRIDGE_ROLE="gitlab-ci-agent-bridge" GITHUB_REPO="" GITLAB_PROJECT_PATH="" PLAN=0 SKIP_BUILD=0
NAME="board-agent" RUNTIME_NAME="board_agent" REVIEWER_NAME="board_reviewer"
REVIEW_MODEL="global.anthropic.claude-opus-5-5"
FALLBACK_MODEL=""
BRIDGE_SESSION_SECONDS=14400   # CI role max session (4h); see step 7
while [[ $# -gt 0 ]]; do
  case "$1" in
    --account) ACCOUNT="$2"; shift 2;;
    --region) REGION="$2"; shift 2;;
    --bridge-role) BRIDGE_ROLE="$2"; shift 2;;
    --github-repo) GITHUB_REPO="$2"; shift 2;;
    --gitlab-project) GITLAB_PROJECT_PATH="$2"; shift 2;;
    --plan) PLAN=1; shift;;
    --skip-build) SKIP_BUILD=1; shift;;
    --fallback-model) FALLBACK_MODEL="$2"; shift 2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
done
[[ "$FALLBACK_MODEL" =~ ^(0|off|false|no|none)$ ]] && FALLBACK_MODEL=""
[[ -z "$FALLBACK_MODEL" || "$FALLBACK_MODEL" =~ ^[a-z0-9.:-]+$ ]] || { echo "bad --fallback-model $FALLBACK_MODEL" >&2; exit 2; }
[[ "$ACCOUNT" =~ ^[0-9]{12}$ ]] || { echo "usage: $0 --account <12-digit id> [--region r] [--plan]" >&2; exit 2; }

HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/.." && pwd)"
[[ -z "$GITLAB_PROJECT_PATH" || "$GITLAB_PROJECT_PATH" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || {
  echo "--gitlab-project must be <group>/<project>" >&2; exit 2; }
GITLAB_GROUP="${GITLAB_PROJECT_PATH%%/*}" GITLAB_PROJECT="${GITLAB_PROJECT_PATH#*/}"
if [[ $SKIP_BUILD == 0 ]] && [[ -n "$(git -C "$ROOT" status --porcelain -- agentcore usecases 2>/dev/null)" ]]; then
  echo "!! agentcore/ or usecases/ has uncommitted changes; the image will include them." >&2
fi
BUCKET="$NAME-jobs-$ACCOUNT-$REGION"
ECR_REPO="$NAME"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

ME=$(aws sts get-caller-identity --query Account --output text)
[[ "$ME" == "$ACCOUNT" ]] || { echo "Your credentials are for account $ME, not $ACCOUNT. Stopping." >&2; exit 1; }

render() {  # render <template> -> stdout, replacing {{VAR}} with the shell variable VAR
  python3 - "$1" <<'PY'
import os, re, sys
text = open(sys.argv[1]).read()
print(re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: os.environ[m.group(1)], text))
PY
}
export ACCOUNT REGION BUCKET ECR_REPO NAME RUNTIME_NAME REVIEWER_NAME GITHUB_REPO GITLAB_GROUP GITLAB_PROJECT
do_() { if [[ $PLAN == 1 ]]; then echo "   [plan] $*" >&2; else "$@"; fi; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

echo "== account $ACCOUNT, region $REGION$( [[ $PLAN == 1 ]] && echo ' (PLAN ONLY: nothing is changed)')"

echo "== 1. S3 bucket $BUCKET"
if aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then echo "   exists"; else
  if [[ "$REGION" == us-east-1 ]]; then do_ aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else do_ aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null; fi
fi
do_ aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
do_ aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration \
  '{"Rules":[{"ID":"expire-jobs","Status":"Enabled","Filter":{"Prefix":"agent-jobs/"},"Expiration":{"Days":14}},
             {"ID":"expire-build","Status":"Enabled","Filter":{"Prefix":"build/"},"Expiration":{"Days":30}}]}'

echo "== 2. ECR repository $ECR_REPO"
aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1 && echo "   exists" || \
  do_ aws ecr create-repository --repository-name "$ECR_REPO" --image-scanning-configuration scanOnPush=true >/dev/null
do_ aws ecr put-lifecycle-policy --repository-name "$ECR_REPO" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"drop untagged images after a day","selection":{"tagStatus":"untagged","countType":"sinceImagePushed","countUnit":"days","countNumber":1},"action":{"type":"expire"}}]}' >/dev/null

ensure_role() {  # ensure_role <name> <trust-template> <policy-name> <policy-template>
  render "$HERE/iam/$2" > "$TMP/trust.json"; render "$HERE/iam/$4" > "$TMP/policy.json"
  if aws iam get-role --role-name "$1" >/dev/null 2>&1; then
    do_ aws iam update-assume-role-policy --role-name "$1" --policy-document "file://$TMP/trust.json"
  else
    do_ aws iam create-role --role-name "$1" --assume-role-policy-document "file://$TMP/trust.json" >/dev/null
  fi
  do_ aws iam put-role-policy --role-name "$1" --policy-name "$3" --policy-document "file://$TMP/policy.json"
}
echo "== 3. IAM roles $NAME-runtime (Ergo only), $NAME-reviewer (Opus only), $NAME-codebuild"
ensure_role "$NAME-runtime" runtime-trust.json "$NAME-runtime" runtime-policy.json          # coder: Ergo only
ensure_role "$NAME-reviewer" runtime-trust.json "$NAME-reviewer" reviewer-policy.json       # reviewer: Opus only
ensure_role "$NAME-codebuild" codebuild-trust.json "$NAME-codebuild" codebuild-policy.json
if [[ -n "$FALLBACK_MODEL" ]]; then
  echo "   TEST FALLBACK ALLOWED: the coder may invoke $FALLBACK_MODEL if Bedrock refuses Ergo and the CI/CD variable"
  echo "   ERGO_FALLBACK_MODEL=$FALLBACK_MODEL is set"
  cat > "$TMP/fallback.json" <<JSON
{"Version": "2012-10-17", "Statement": [{"Sid": "TestFallbackModel", "Effect": "Allow",
  "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
  "Resource": ["arn:aws:bedrock:$REGION::foundation-model/$FALLBACK_MODEL"]}]}
JSON
  do_ aws iam put-role-policy --role-name "$NAME-runtime" --policy-name "$NAME-runtime-fallback" \
    --policy-document "file://$TMP/fallback.json"
elif aws iam get-role-policy --role-name "$NAME-runtime" --policy-name "$NAME-runtime-fallback" >/dev/null 2>&1; then
  echo "   test fallback off: removing $NAME-runtime-fallback"
  do_ aws iam delete-role-policy --role-name "$NAME-runtime" --policy-name "$NAME-runtime-fallback"
fi
RUNTIME_ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$NAME-runtime"
[[ $PLAN == 1 ]] || sleep 10   # IAM propagation before CodeBuild/AgentCore assume the new roles

echo "== 4. CodeBuild project $NAME-image"
PROJECT_ENV=$(python3 -c 'import json,os; print(json.dumps({"type":"ARM_CONTAINER","computeType":"BUILD_GENERAL1_LARGE",
 "image":"aws/codebuild/amazonlinux2-aarch64-standard:3.0","privilegedMode":True,"environmentVariables":[
 {"name":"AWS_ACCOUNT_ID","value":os.environ["ACCOUNT"]},{"name":"ECR_REPOSITORY_NAME","value":os.environ["ECR_REPO"]},
 {"name":"IMAGE_TAG","value":"latest"}]}))')
SOURCE="{\"type\":\"S3\",\"location\":\"$BUCKET/build/source.zip\",\"buildspec\":\"agentcore/codebuild/buildspec.yml\"}"
if aws codebuild batch-get-projects --names "$NAME-image" --query 'projects[0].name' --output text | grep -q "$NAME-image"; then
  do_ aws codebuild update-project --name "$NAME-image" --source "$SOURCE" --environment "$PROJECT_ENV" \
    --service-role "arn:aws:iam::$ACCOUNT:role/$NAME-codebuild" --timeout-in-minutes 60 >/dev/null
else
  do_ aws codebuild create-project --name "$NAME-image" --source "$SOURCE" --artifacts type=NO_ARTIFACTS \
    --environment "$PROJECT_ENV" --service-role "arn:aws:iam::$ACCOUNT:role/$NAME-codebuild" --timeout-in-minutes 60 >/dev/null
fi

echo "== 5. Build the image from this working tree (agentcore/ + usecases/*/requirements.txt)"
[[ $SKIP_BUILD == 1 ]] || ( cd "$ROOT" && zip -qr "$TMP/source.zip" agentcore -x '*/__pycache__/*' '*/.pytest_cache/*' \
    && find usecases -maxdepth 2 -name requirements.txt -print | zip -q "$TMP/source.zip" -@ )
[[ $SKIP_BUILD == 1 ]] || do_ aws s3 cp --quiet "$TMP/source.zip" "s3://$BUCKET/build/source.zip"
if [[ $SKIP_BUILD == 1 ]]; then
  DIGEST=$(aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag=latest \
           --query 'imageDetails[0].imageDigest' --output text)
  IMAGE="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$ECR_REPO@$DIGEST"; echo "   --skip-build: reusing $IMAGE"
elif [[ $PLAN == 1 ]]; then echo "   [plan] aws codebuild start-build --project-name $NAME-image"; IMAGE="<digest after build>"; else
  BUILD=$(aws codebuild start-build --project-name "$NAME-image" --query build.id --output text)
  echo "   $BUILD (10-20 min: torch + ray for the use-case test env)"
  STATUS=IN_PROGRESS
  while [[ "$STATUS" == IN_PROGRESS ]]; do   # a failed poll (network blip, expired SSO) just retries
    sleep 20
    STATUS=$(aws codebuild batch-get-builds --ids "$BUILD" --query 'builds[0].buildStatus' --output text 2>/dev/null) \
      || { echo "   (couldn't read build status; retrying. If your SSO login expired: aws sso login)"; STATUS=IN_PROGRESS; }
  done
  [[ "$STATUS" == SUCCEEDED ]] || { echo "!! build $STATUS: $(aws codebuild batch-get-builds --ids "$BUILD" \
      --query 'builds[0].logs.deepLink' --output text)" >&2; exit 1; }
  DIGEST=$(aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag=latest \
           --query 'imageDetails[0].imageDigest' --output text)
  IMAGE="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$ECR_REPO@$DIGEST"
fi
echo "   image $IMAGE"
if [[ $PLAN == 0 ]]; then   # AgentCore Runtime caps images at 2048 MB (fixed quota): fail here, not at create
  MB=$(aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageDigest="${IMAGE##*@}" \
       --query 'imageDetails[0].imageSizeInBytes' --output text | awk '{printf "%d", $1/1048576}')
  echo "   size ${MB} MB (AgentCore limit 2048 MB)"
  (( MB <= 2048 )) || { echo "!! image too large for AgentCore Runtime; slim agentcore/agent/Dockerfile" >&2; exit 1; }
fi

echo "== 6. AgentCore runtimes $RUNTIME_NAME (coder, Ergo) and $REVIEWER_NAME (reviewer, Opus 5.5)"
runtime_id() {  # runtime_id <name>: its id, or empty. (--query --output text runs per page: don't.)
  aws bedrock-agentcore-control list-agent-runtimes --output json | WANT="$1" python3 -c \
    'import json,os,sys; print(next((r["agentRuntimeId"] for r in json.load(sys.stdin).get("agentRuntimes", [])
      if r["agentRuntimeName"] == os.environ["WANT"]), ""))'
}
ARTIFACT="{\"containerConfiguration\":{\"containerUri\":\"$IMAGE\"}}"
LIFE='{"idleRuntimeSessionTimeout":900,"maxLifetime":28800}'
ensure_runtime() {  # ensure_runtime <name> <role-arn> <env-json> <description>; prints the ARN
  local id; id=$(runtime_id "$1")
  if [[ -z "$id" ]]; then
    do_ aws bedrock-agentcore-control create-agent-runtime --agent-runtime-name "$1" --description "$4" \
      --agent-runtime-artifact "$ARTIFACT" --role-arn "$2" --network-configuration networkMode=PUBLIC \
      --lifecycle-configuration "$LIFE" --environment-variables "$3" >/dev/null
    id=$(runtime_id "$1")
  else
    do_ aws bedrock-agentcore-control update-agent-runtime --agent-runtime-id "$id" \
      --agent-runtime-artifact "$ARTIFACT" --role-arn "$2" --network-configuration networkMode=PUBLIC \
      --lifecycle-configuration "$LIFE" --environment-variables "$3" >/dev/null
  fi
  echo "arn:aws:bedrock-agentcore:$REGION:$ACCOUNT:runtime/${id:-<id after create>}"
}
RUNTIME_ARN=$(ensure_runtime "$RUNTIME_NAME" "$RUNTIME_ROLE_ARN" \
  "{\"AGENT_ROLE\":\"coder\",\"JOBS_BUCKET\":\"$BUCKET\",\"ERGO_REGION\":\"$REGION\",\"ERGO_MODEL_ID\":\"global.amazon.ergo-1.0\",\"ERGO_FALLBACK_ALLOWED\":\"$FALLBACK_MODEL\",\"LOG_LEVEL\":\"INFO\"}" \
  "Board agent coder: Claude Code on Amazon Ergo 1.0 writes the code")
REVIEWER_ARN=$(ensure_runtime "$REVIEWER_NAME" "arn:aws:iam::$ACCOUNT:role/$NAME-reviewer" \
  "{\"AGENT_ROLE\":\"reviewer\",\"JOBS_BUCKET\":\"$BUCKET\",\"REVIEW_MODEL_ID\":\"$REVIEW_MODEL\",\"AWS_REGION\":\"$REGION\",\"LOG_LEVEL\":\"INFO\"}" \
  "Board agent reviewer: Claude Opus 5.5 reviews (read-only) and decides merge")
echo "   coder    $RUNTIME_ARN"
echo "   reviewer $REVIEWER_ARN"

echo "== 7. CI role permissions (inline policy board-agent-bridge)"
export RUNTIME_ARN REVIEWER_ARN
render "$HERE/iam/bridge-policy.json" > "$TMP/bridge.json"
if [[ -n "$GITHUB_REPO" ]]; then
  BRIDGE_ROLE="$NAME-github"
  aws iam get-open-id-connect-provider --open-id-connect-provider-arn \
    "arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com" >/dev/null 2>&1 || \
    do_ aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com --client-id-list sts.amazonaws.com >/dev/null
  ensure_role "$BRIDGE_ROLE" bridge-trust-github.json board-agent-bridge bridge-policy.json
elif aws iam get-role --role-name "$BRIDGE_ROLE" >/dev/null 2>&1; then
  do_ aws iam put-role-policy --role-name "$BRIDGE_ROLE" --policy-name board-agent-bridge --policy-document "file://$TMP/bridge.json"
elif [[ -n "$GITLAB_PROJECT_PATH" ]]; then
  echo "   creating $BRIDGE_ROLE: trusted by the GitLab runners for $GITLAB_PROJECT_PATH only"
  ensure_role "$BRIDGE_ROLE" bridge-trust-gitlab.json board-agent-bridge bridge-policy.json
else
  echo "!! role $BRIDGE_ROLE not found: re-run with --gitlab-project <group>/<project> (SETUP.md, step 3)" >&2
fi
# Headroom for the GitHub OIDC role (4 h). The GitLab vendor's session is role-chained, which STS caps at 1 h
# whatever this says; there the bridge's wait budget (BRIDGE_BUDGET_MINUTES, 45) parks long jobs instead.
if aws iam get-role --role-name "$BRIDGE_ROLE" >/dev/null 2>&1; then
  do_ aws iam update-role --role-name "$BRIDGE_ROLE" --max-session-duration "$BRIDGE_SESSION_SECONDS"
fi

cat <<EOF

== Done. Set these CI/CD variables (SETUP.md, step 5). Tick "Protect variable" on all of them: the bridge runs
   only from the protected default branch, and pipelines on other branches then get none of them.
   AWS_CREDS_TARGET_ROLE = arn:aws:iam::$ACCOUNT:role/$BRIDGE_ROLE      (GitLab only)
   AGENT_RUNTIME_ARN     = $RUNTIME_ARN
   REVIEWER_RUNTIME_ARN  = $REVIEWER_ARN
   AGENT_JOBS_BUCKET     = $BUCKET
   GITLAB_AGENT_TOKEN    = <project access token>   (Protected + Masked: the only secret)
   optional: AUTO_MERGE (default 1), REVIEW_ROUNDS (2), AGENT_BASE_BRANCH, AGENT_FIX_USERS
EOF
[[ -z "$FALLBACK_MODEL" ]] || echo "   test only: ERGO_FALLBACK_MODEL = $FALLBACK_MODEL turns the allowed fallback on (empty = Ergo only)"
[[ -z "$GITHUB_REPO" ]] || echo "   GitHub: repo variables of the same names + AWS_ROLE_ARN=arn:aws:iam::$ACCOUNT:role/$BRIDGE_ROLE"
