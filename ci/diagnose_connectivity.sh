#!/usr/bin/env bash
# Answers, from inside a gitlab.aws.dev CI job, the questions that decide how the
# board -> AgentCore trigger can work. Sends no credentials anywhere and creates nothing.
#   1. Can this runner reach AWS public endpoints?        (needed: runner is the bridge)
#   2. Can this runner call the GitLab API (no Federate)? (needed: poll issues, open MRs)
#   3. What does the CI OIDC token look like?             (iss/aud/sub only -- never the token)
#   4. Is the OIDC issuer readable anonymously?           (AWS IAM must read it to trust the token)
set -uo pipefail
code() { curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$@" 2>/dev/null || true; }
verdict() { [[ "$1" == 000 ]] && echo "BLOCKED" || echo "reachable (HTTP $1)"; }

echo "== runner: ${CI_RUNNER_DESCRIPTION:-?}  tags=[${CI_RUNNER_TAGS:-}]  server=${CI_SERVER_URL:-?}"
echo "== 1. AWS endpoints from this runner (any HTTP code = network path exists; 000 = blocked)"
for h in sts.us-east-1.amazonaws.com s3.us-east-1.amazonaws.com bedrock-agentcore.us-east-1.amazonaws.com \
         bedrock-agentcore-control.us-east-1.amazonaws.com bedrock-runtime.us-east-1.amazonaws.com; do
  printf '   %-52s %s\n' "$h" "$(verdict "$(code "https://$h/")")"
done

echo "== 2. GitLab API from this runner with the job token"
c=$(code -H "JOB-TOKEN: ${CI_JOB_TOKEN:-}" "${CI_API_V4_URL:-}/projects/${CI_PROJECT_ID:-0}")
loc=$(curl -s -o /dev/null -w '%{redirect_url}' --max-time 10 "${CI_API_V4_URL:-}/version" 2>/dev/null | cut -c1-60)
echo "   GET projects/:id with JOB-TOKEN -> HTTP $c   (200/401/403 = API reachable; 302 = behind Federate)"
echo "   anonymous GET /version redirect -> ${loc:-none}"

echo "== 3. CI OIDC id_token claims (signature and token NOT printed)"
if [[ -n "${AWS_ID_TOKEN:-}" ]]; then
  payload=$(cut -d. -f2 <<<"$AWS_ID_TOKEN" | tr '_-' '/+'); while (( ${#payload} % 4 )); do payload+="="; done
  base64 -d <<<"$payload" 2>/dev/null | python3 -c 'import sys,json; c=json.load(sys.stdin); print("   iss =", c.get("iss")); print("   aud =", c.get("aud")); print("   sub =", c.get("sub"))' \
    || echo "   (could not decode)"
  iss=$(base64 -d <<<"$payload" 2>/dev/null | python3 -c 'import sys,json; print(json.load(sys.stdin).get("iss",""))' 2>/dev/null)
  echo "== 4. issuer discovery, anonymously (what AWS IAM would see)"
  c=$(code "$iss/.well-known/openid-configuration"); r=$(curl -s -o /dev/null -w '%{redirect_url}' --max-time 10 "$iss/.well-known/openid-configuration" | cut -c1-50)
  echo "   $iss/.well-known/openid-configuration -> HTTP $c ${r:+-> $r}"
  echo "   (200 = OIDC federation to AWS can work; 302 to idp.federate = it can't, use scoped IAM keys instead)"
else
  echo "   no AWS_ID_TOKEN (id_tokens not supported/enabled on this instance)"
fi
echo "== 5. GITLAB_AGENT_TOKEN: who it is and its role on this project (token NOT printed)"
if [[ -n "${GITLAB_AGENT_TOKEN:-}" ]]; then
  me=$(curl -s --max-time 10 -H "PRIVATE-TOKEN: $GITLAB_AGENT_TOKEN" "$CI_API_V4_URL/user")
  uid=$(python3 -c 'import sys,json; d=json.loads(sys.argv[1] or "{}"); print(d.get("id",""))' "$me" 2>/dev/null)
  name=$(python3 -c 'import sys,json; d=json.loads(sys.argv[1] or "{}"); print(d.get("username", d.get("message","?")))' "$me" 2>/dev/null)
  echo "   token user: ${name:-?}"
  if [[ -n "$uid" ]]; then
    lvl=$(curl -s --max-time 10 -H "PRIVATE-TOKEN: $GITLAB_AGENT_TOKEN" "$CI_API_V4_URL/projects/$CI_PROJECT_ID/members/all/$uid" \
          | python3 -c 'import sys,json; print(json.load(sys.stdin).get("access_level",""))' 2>/dev/null)
    case "$lvl" in
      10) role="Guest";; 15) role="Planner";; 20) role="Reporter";; 30) role="Developer";; 40) role="Maintainer";; 50) role="Owner";; *) role="unknown ($lvl)";;
    esac
    echo "   role on this project: $role   (the board agent needs Developer or higher)"
  fi
else
  echo "   GITLAB_AGENT_TOKEN not set"
fi
echo "SUCCESS: diagnostics complete -- paste this log back"
