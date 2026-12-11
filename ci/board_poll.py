#!/usr/bin/env python3
"""Board -> AgentCore bridge. Runs in CI (GitLab scheduled pipeline or GitHub Actions schedule).

    issue in "In Progress"  ->  which use case? (label `usecase:<name>`, else Ergo decides and the label is
    added)  ->  snapshot of the base branch  ->  S3  ->  InvokeAgentRuntime (a new use case is scaffolded
    first: usecase.yaml, AGENT.md, ...)  ->  wait for output/result.json  ->  the run's commits (one per
    sub-task agent) on agent/<issue>-<short use case>  ->  push  ->  ONE MR / PR per issue. /fix comments,
    review fixes and retries of that issue add commits to the same branch and the same MR / PR.
    ->  comment on the issue  ->  move it to "Agent Review" (or "Agent Failed")
    ->  Claude Opus 5.5 reviews (separate runtime, read-only)  ->  changes requested: Ergo fixes, re-review
    ->  approved + every check green + AUTO_MERGE=1: merge that exact commit (the issue closes itself)

The AgentCore runtime never talks to GitLab/GitHub and never sees their tokens. This script is
the only thing that does, so the platform differences live in two small providers below.

AWS credentials come from the CI platform: the gitlab.aws.dev AWS Credential Vendor
(AWS_CREDS_TARGET_ROLE) or GitHub OIDC (aws-actions/configure-aws-credentials).

Environment (both platforms):
  AGENT_RUNTIME_ARN    the runtime from agentcore/deploy.sh           (required)
  AGENT_JOBS_BUCKET    the jobs bucket from agentcore/deploy.sh       (required)
  AWS_REGION           default us-west-2
  AGENT_BASE_BRANCH    branch the agent starts from; default the repo's default branch.
                       An issue line `base: <branch>` overrides it.
  TRIGGER_LABEL / REVIEW_LABEL / RUNNING_LABEL / FAILED_LABEL
                       default "In Progress" / "Agent Review" / "Agent Running" / "Agent Failed"
  AGENT_MAX_JOBS       issues started per run, default 1
  AGENT_WAIT_MINUTES   how long one runtime job may take, default 80 (counted from its start, across pipelines)
  BRIDGE_BUDGET_MINUTES how long ONE CI job waits, default 45. GitLab's AWS session is role-chained and lasts
                       1 h, so a longer job would end in ExpiredToken. A job still running at the budget is
                       parked (agent-jobs/inflight/<issue>.json) and the next scheduled pipeline picks it up.
  ISSUE_NUMBER         run exactly this issue (manual trigger), skipping the board scan
  REVIEWER_RUNTIME_ARN the Claude Opus 5.5 reviewer runtime; when set, every agent MR/PR is reviewed
  REVIEW_ROUNDS        review -> Ergo fix rounds before handing to a human, default 2
  AUTO_MERGE           on/off switch, default ON: merge when Opus approves the exact head commit and all
                       verify runs pass. "0"/"false"/"off" = Opus only comments, a human merges
GitLab:  GITLAB_AGENT_TOKEN (project access token: Developer, api + write_repository), CI_* vars
GitHub:  GITHUB_TOKEN (contents/issues/pull-requests: write), GITHUB_REPOSITORY, GITHUB_SERVER_URL;
         optional GH_PROJECT_TOKEN + PROJECT_OWNER + PROJECT_NUMBER [+ PROJECT_OWNER_TYPE] to read
         the Projects v2 "Status" column instead of the trigger label.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


TRIGGER = env("TRIGGER_LABEL", "In Progress")
REVIEW = env("REVIEW_LABEL", "Agent Review")
RUNNING = env("RUNNING_LABEL", "Agent Running")
FAILED = env("FAILED_LABEL", "Agent Failed")
WAITING = env("WAITING_LABEL", "Agent Waiting")
CONFLICT = env("CONFLICT_LABEL", "Merge Conflict")
LABEL_COLORS = {REVIEW: "#1f75cb", RUNNING: "#e9be74", FAILED: "#dd2b0e", WAITING: "#9e9e9e", CONFLICT: "#8b0000"}


def log(msg: str) -> None:
    print(f"[board] {msg}", flush=True)


def http(method: str, url: str, headers: Dict[str, str], body: Any = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**headers, "Content-Type": "application/json",
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{method} {url.split('?')[0]} -> HTTP {exc.code}: {detail}") from None
    return json.loads(raw) if raw else None


IDENT = ["-c", "user.name=Board Agent (Ergo)", "-c", "user.email=board-agent@noreply.invalid"]


def git(*args: str, check: bool = True, secret: str = "") -> str:
    proc = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and proc.returncode:
        out = (proc.stdout + proc.stderr).replace(secret, "***") if secret else proc.stdout + proc.stderr
        cmd = " ".join(args).replace(secret, "***") if secret else " ".join(args)
        raise RuntimeError(f"git {cmd} failed: {out[-1500:]}")
    return proc.stdout


# --------------------------------------------------------------------------- providers

class GitLab:
    platform = "gitlab"
    change_word = "merge request"

    def __init__(self) -> None:
        self.api = env("CI_API_V4_URL")
        self.pid = env("CI_PROJECT_ID")
        self.token = env("GITLAB_AGENT_TOKEN")
        if not (self.api and self.pid and self.token):
            raise SystemExit("GitLab: CI_API_V4_URL, CI_PROJECT_ID and GITLAB_AGENT_TOKEN are required "
                             "(Settings > Access tokens: Developer, api + write_repository; masked CI/CD variable)")
        self.h = {"PRIVATE-TOKEN": self.token}
        self.default_branch = env("CI_DEFAULT_BRANCH", "main")
        self.web = env("CI_PROJECT_URL")

    def _u(self, path: str, **q: Any) -> str:
        qs = ("?" + urllib.parse.urlencode(q)) if q else ""
        return f"{self.api}/projects/{self.pid}{path}{qs}"

    def ensure_labels(self, labels: Optional[Dict[str, str]] = None) -> None:
        existing = {l["name"] for l in http("GET", self._u("/labels", search=next(iter(labels)), per_page=100)
                                             if labels else self._u("/labels", per_page=100), self.h)}
        for name, color in (labels or LABEL_COLORS).items():
            if name not in existing:
                try:
                    http("POST", self._u("/labels"), self.h, {"name": name, "color": color})
                except RuntimeError as exc:
                    if "HTTP 403" in str(exc) or "HTTP 401" in str(exc):
                        raise SystemExit(
                            "GITLAB_AGENT_TOKEN can read this project but not change it. Recreate the project "
                            "access token with role **Developer** (the default is Guest) and scopes api + "
                            "write_repository, then update the masked CI/CD variable.") from None
                    raise
                log(f"created label {name!r}")

    def candidates(self) -> List[Dict]:
        issues = http("GET", self._u("/issues", state="opened", labels=TRIGGER, per_page=50,
                                     order_by="updated_at", sort="asc"), self.h)
        return [self._norm(i) for i in issues if RUNNING not in i.get("labels", [])]

    def get(self, number: int) -> Dict:
        return self._norm(http("GET", self._u(f"/issues/{number}"), self.h))

    @staticmethod
    def _norm(i: Dict) -> Dict:
        return {"number": i["iid"], "title": i["title"], "body": i.get("description") or "",
                "labels": list(i.get("labels") or []), "url": i.get("web_url", ""),
                "author": (i.get("author") or {}).get("username", "")}

    def agent_changes(self) -> List[Dict]:
        mrs = http("GET", self._u("/merge_requests", state="opened", per_page=100), self.h)
        return [c for c in (_change(m["iid"], m["source_branch"], m["target_branch"], m["web_url"], m["title"],
                                    m.get("description") or "") for m in mrs) if c]

    def change_comments(self, number: int) -> List[Dict]:
        notes = http("GET", self._u(f"/merge_requests/{number}/notes", sort="asc", order_by="created_at",
                                    per_page=100), self.h)
        return [{"id": n["id"], "author": (n.get("author") or {}).get("username", ""), "body": n.get("body") or "",
                 "created": n.get("created_at", ""), "path": (n.get("position") or {}).get("new_path")}
                for n in notes if not n.get("system")]

    def comment_change(self, number: int, body: str) -> None:
        http("POST", self._u(f"/merge_requests/{number}/notes"), self.h, {"body": body})

    def find_change(self, head: str) -> Optional[Dict]:
        return next((c for c in self.agent_changes() if c["head"] == head), None)

    def change_state(self, number: int) -> str:
        """"opened" | "merged" | "closed" (scoreboard refresh)."""
        return http("GET", self._u(f"/merge_requests/{number}"), self.h).get("state", "opened")

    def mark_ready(self, number: int) -> None:
        mr = http("GET", self._u(f"/merge_requests/{number}"), self.h)
        title = re.sub(r"^(Draft:|\[Draft\]|\(Draft\))\s*", "", mr["title"], flags=re.I)
        if title != mr["title"]:
            http("PUT", self._u(f"/merge_requests/{number}"), self.h, {"title": title})

    def merge(self, number: int, sha: str) -> None:
        """Merge exactly ``sha``: when its pipeline succeeds if it has one, else now."""
        body = {"sha": sha, "should_remove_source_branch": True}
        try:
            http("PUT", self._u(f"/merge_requests/{number}/merge"), self.h, {**body, "merge_when_pipeline_succeeds": True})
        except RuntimeError as exc:
            if "HTTP 405" not in str(exc) and "HTTP 422" not in str(exc):
                raise
            http("PUT", self._u(f"/merge_requests/{number}/merge"), self.h, body)

    def relabel(self, number: int, add: List[str], remove: List[str]) -> None:
        http("PUT", self._u(f"/issues/{number}"), self.h,
             {"add_labels": ",".join(add), "remove_labels": ",".join(remove)})

    def comment(self, number: int, body: str) -> None:
        http("POST", self._u(f"/issues/{number}/notes"), self.h, {"body": body})

    def push_url(self) -> str:
        host = urllib.parse.urlparse(env("CI_SERVER_URL", "https://gitlab.aws.dev")).netloc
        return f"https://oauth2:{self.token}@{host}/{env('CI_PROJECT_PATH')}.git"

    def open_change(self, head: str, base: str, title: str, body: str, draft: bool) -> str:
        existing = http("GET", self._u("/merge_requests", state="opened", source_branch=head), self.h)
        if existing:
            http("PUT", self._u(f"/merge_requests/{existing[0]['iid']}"), self.h, {"description": body})
            return existing[0]["web_url"]
        mr = http("POST", self._u("/merge_requests"), self.h,
                  {"source_branch": head, "target_branch": base, "remove_source_branch": True,
                   "title": ("Draft: " if draft else "") + title, "description": body})
        return mr["web_url"]

    def run_url(self) -> str:
        return env("CI_JOB_URL") or env("CI_PIPELINE_URL")


class GitHub:
    platform = "github"
    change_word = "pull request"

    def __init__(self) -> None:
        self.repo = env("GITHUB_REPOSITORY")
        self.token = env("GITHUB_TOKEN")
        if not (self.repo and self.token):
            raise SystemExit("GitHub: GITHUB_REPOSITORY and GITHUB_TOKEN are required")
        self.api = env("GITHUB_API_URL", "https://api.github.com")
        self.h = {"Authorization": f"Bearer {self.token}", "X-GitHub-Api-Version": "2022-11-28"}
        info = http("GET", f"{self.api}/repos/{self.repo}", self.h)
        self.default_branch = info.get("default_branch", "main")

    def _u(self, path: str, **q: Any) -> str:
        qs = ("?" + urllib.parse.urlencode(q)) if q else ""
        return f"{self.api}/repos/{self.repo}{path}{qs}"

    def ensure_labels(self, labels: Optional[Dict[str, str]] = None) -> None:
        for name, color in (labels or LABEL_COLORS).items():
            try:
                http("GET", self._u(f"/labels/{urllib.parse.quote(name, safe='')}"), self.h)
            except RuntimeError as exc:
                if "HTTP 404" not in str(exc):
                    raise
                http("POST", self._u("/labels"), self.h, {"name": name, "color": color.lstrip("#")})
                log(f"created label {name!r}")

    def candidates(self) -> List[Dict]:
        if env("GH_PROJECT_TOKEN") and env("PROJECT_NUMBER"):
            numbers = self._project_in_progress()
            issues = [self.get(n) for n in numbers]
        else:
            raw = http("GET", self._u("/issues", state="open", labels=TRIGGER, per_page=50,
                                      sort="updated", direction="asc"), self.h)
            issues = [self._norm(i) for i in raw if "pull_request" not in i]
        return [i for i in issues if RUNNING not in i["labels"]]

    def _project_in_progress(self) -> List[int]:
        """Issue numbers whose Projects v2 "Status" equals TRIGGER (same scan as kaushalavardhanam)."""
        root = "organization" if env("PROJECT_OWNER_TYPE", "user") == "organization" else "user"
        q = ("query($login:String!,$number:Int!,$cursor:String){%s(login:$login){projectV2(number:$number){"
             "items(first:50,after:$cursor){pageInfo{hasNextPage endCursor} nodes{"
             "fieldValues(first:20){nodes{... on ProjectV2ItemFieldSingleSelectValue{name "
             "field{... on ProjectV2SingleSelectField{name}}}}}"
             "content{__typename ... on Issue{number state repository{nameWithOwner}}}}}}}}" % root)
        h = {"Authorization": f"Bearer {env('GH_PROJECT_TOKEN')}"}
        owner = env("PROJECT_OWNER", self.repo.split("/")[0])
        out, cursor = [], None
        norm = lambda s: re.sub(r"[^a-z]", "", (s or "").lower())  # noqa: E731
        while True:
            data = http("POST", f"{self.api}/graphql", h,
                        {"query": q, "variables": {"login": owner, "number": int(env("PROJECT_NUMBER")),
                                                   "cursor": cursor}})
            project = ((data.get("data") or {}).get(root) or {}).get("projectV2")
            if not project:
                raise RuntimeError(f"project {owner}/{env('PROJECT_NUMBER')} not readable: {data.get('errors')}")
            for node in project["items"]["nodes"]:
                c = node.get("content") or {}
                if c.get("__typename") != "Issue" or c.get("state") != "OPEN" \
                        or (c.get("repository") or {}).get("nameWithOwner") != self.repo:
                    continue
                status = next((fv.get("name") for fv in node["fieldValues"]["nodes"]
                               if norm((fv.get("field") or {}).get("name")) == "status"), "")
                if norm(status) == norm(TRIGGER):
                    out.append(c["number"])
            if not project["items"]["pageInfo"]["hasNextPage"]:
                return out
            cursor = project["items"]["pageInfo"]["endCursor"]

    def get(self, number: int) -> Dict:
        return self._norm(http("GET", self._u(f"/issues/{number}"), self.h))

    @staticmethod
    def _norm(i: Dict) -> Dict:
        return {"number": i["number"], "title": i["title"], "body": i.get("body") or "",
                "labels": [l["name"] for l in i.get("labels") or []], "url": i.get("html_url", ""),
                "author": (i.get("user") or {}).get("login", "")}

    def agent_changes(self) -> List[Dict]:
        prs = http("GET", self._u("/pulls", state="open", per_page=100), self.h)
        return [c for c in (_change(p["number"], p["head"]["ref"], p["base"]["ref"], p["html_url"], p["title"],
                                    p.get("body") or "") for p in prs
                            if (p["head"].get("repo") or {}).get("full_name") == self.repo) if c]   # never forks

    def change_comments(self, number: int) -> List[Dict]:
        talk = http("GET", self._u(f"/issues/{number}/comments", per_page=100), self.h)
        review = http("GET", self._u(f"/pulls/{number}/comments", per_page=100), self.h)
        out = [{"id": c["id"], "author": (c.get("user") or {}).get("login", ""), "body": c.get("body") or "",
                "created": c.get("created_at", ""), "path": c.get("path")} for c in talk + review]
        return sorted(out, key=lambda c: c["created"])

    def comment_change(self, number: int, body: str) -> None:
        http("POST", self._u(f"/issues/{number}/comments"), self.h, {"body": body})

    def find_change(self, head: str) -> Optional[Dict]:
        return next((c for c in self.agent_changes() if c["head"] == head), None)

    def change_state(self, number: int) -> str:
        """"opened" | "merged" | "closed" (scoreboard refresh)."""
        pr = http("GET", self._u(f"/pulls/{number}"), self.h)
        return "merged" if pr.get("merged_at") else ("closed" if pr.get("state") == "closed" else "opened")

    def mark_ready(self, number: int) -> None:
        pr = http("GET", self._u(f"/pulls/{number}"), self.h)
        if pr.get("draft"):
            http("POST", f"{self.api}/graphql", self.h,
                 {"query": "mutation($id:ID!){markPullRequestReadyForReview(input:{pullRequestId:$id}){clientMutationId}}",
                  "variables": {"id": pr["node_id"]}})

    def merge(self, number: int, sha: str) -> None:
        """Merge exactly ``sha`` (a merge commit keeps every sub-task commit). Branch protection still applies."""
        http("PUT", self._u(f"/pulls/{number}/merge"), self.h, {"sha": sha, "merge_method": "merge"})

    def relabel(self, number: int, add: List[str], remove: List[str]) -> None:
        if add:
            http("POST", self._u(f"/issues/{number}/labels"), self.h, {"labels": add})
        for name in remove:
            try:
                http("DELETE", self._u(f"/issues/{number}/labels/{urllib.parse.quote(name)}"), self.h)
            except RuntimeError:
                pass  # label wasn't on the issue (e.g. the Projects v2 path)

    def comment(self, number: int, body: str) -> None:
        http("POST", self._u(f"/issues/{number}/comments"), self.h, {"body": body})

    def push_url(self) -> str:
        host = urllib.parse.urlparse(env("GITHUB_SERVER_URL", "https://github.com")).netloc
        return f"https://x-access-token:{self.token}@{host}/{self.repo}.git"

    def open_change(self, head: str, base: str, title: str, body: str, draft: bool) -> str:
        owner = self.repo.split("/")[0]
        existing = http("GET", self._u("/pulls", state="open", head=f"{owner}:{head}"), self.h)
        if existing:
            http("PATCH", self._u(f"/pulls/{existing[0]['number']}"), self.h, {"body": body})
            return existing[0]["html_url"]
        pr = http("POST", self._u("/pulls"), self.h,
                  {"head": head, "base": base, "title": title, "body": body, "draft": draft})
        return pr["html_url"]

    def run_url(self) -> str:
        return f"{env('GITHUB_SERVER_URL', 'https://github.com')}/{self.repo}/actions/runs/{env('GITHUB_RUN_ID')}"


def provider():
    if env("GITLAB_CI") == "true" or env("CI_API_V4_URL"):
        return GitLab()
    if env("GITHUB_ACTIONS") == "true" or env("GITHUB_REPOSITORY"):
        return GitHub()
    raise SystemExit("not running in GitLab CI or GitHub Actions")


# --------------------------------------------------------------------------- use case -> branch -> MR

USECASE_COLOR = "#6699cc"


def slug(name: str) -> str:
    """Same rule as agentcore/agent/usecase.slug: 'CloudFront Sample App' -> 'cloudfront-sample-app'."""
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")[:50].strip("-")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,48}[a-z0-9]", s) or re.fullmatch(r"issue-\d+", s):
        raise ValueError(f"use-case name {name!r} doesn't make a usable folder/branch name")
    return s


def usecase_of(issue: Dict) -> Optional[str]:
    """The use case an issue names: label `Usecase: <name>` (any case/spacing), else a `usecase:` body line."""
    for label in issue["labels"]:
        k, sep, v = label.partition(":")
        if sep and re.sub(r"[^a-z]", "", k.lower()) == "usecase" and v.strip(":").strip():
            return slug(v.strip(":").strip())
    m = re.search(r"(?im)^\s*\**use[ -]?case\**\s*:\s*\**\s*`?([^`*\n]+?)`?\**\s*$", issue["body"])
    return slug(m.group(1)) if m else None


def usecase_label(name: str) -> str:
    return f"usecase:{name}"


USECASE_MARK = "board-agent:usecase:"   # hidden in the MR/PR description: the full use-case name


BRANCH_HINT = 12   # max characters of the use-case part of a branch name


def branch_name(n: int, uc: str) -> str:
    """agent/<issue>-<use case, cut at a word boundary within BRANCH_HINT chars>: one branch per issue.

    cloudfront-sample-app -> agent/42-cloudfront, pytorch-with-ray-on-eks-trainium -> agent/42-pytorch-with.
    The issue number makes it unique; the words are only a hint for people (the full name is in the MR).
    """
    words = uc.split("-")
    short = words[0][:BRANCH_HINT]
    for word in words[1:]:
        if len(short) + 1 + len(word) > BRANCH_HINT:
            break
        short += "-" + word
    return f"agent/{n}-{short.rstrip('-')}"


def _change(number: int, head: str, base: str, url: str, title: str, description: str) -> Optional[Dict]:
    """An open MR/PR the board agent owns: agent/<n>-<short use case> (or the older agent/issue-<n>)."""
    m = re.fullmatch(r"agent/(?:issue-)?(\d+)(?:-[a-z0-9-]+)?", head)
    if not m:
        return None
    uc = re.search(re.escape(USECASE_MARK) + r"([a-z0-9-]+)", description)
    n = int(m.group(1))
    return {"number": number, "head": head, "base": base, "url": url, "title": title, "description": description,
            "issues": [n], "issue": n, "usecase": uc.group(1) if uc else None}


def on_branch(ref: str, path: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], capture_output=True).returncode == 0


def blocked_by(scm, uc: str, n: int, base: str) -> Optional[Dict]:
    """The open MR of ANOTHER issue that is creating use case ``uc``, when ``uc`` isn't on the base yet.

    Two issues scaffolding the same new folder in parallel would conflict, so the later one waits for the
    first MR to merge (then the folder is on the base) or to close.
    """
    if on_branch(f"origin/{base}", f"usecases/{uc}/usecase.yaml"):
        return None
    return next((c for c in scm.agent_changes() if c["usecase"] == uc and c["issue"] != n), None)


def classify_issue(scm, aws, issue: Dict, base: str) -> Dict:
    """Ask Ergo (coder runtime, read-only) which use case the issue belongs to, or a new name."""
    in_flight = [{"name": c["usecase"], "title": c["title"]} for c in scm.agent_changes() if c["usecase"]]
    job = {"mode": "classify", "issue_iid": issue["number"], "title": issue["title"], "body": issue["body"],
           "branch_usecases": in_flight}
    result = dispatch(aws, new_job_id(issue["number"], "route"), f"origin/{base}", job)
    if result.get("status") != "classified":
        raise RuntimeError(f"couldn't decide the use case: {result.get('error')}. "
                           f"Add a label `usecase:<name>` and move the issue back to {TRIGGER}.")
    result["usecase"] = slug(result["usecase"])
    return result


# --------------------------------------------------------------------------- the job

def base_branch(scm, issue: Dict) -> str:
    m = re.search(r"(?im)^\s*base\s*:\s*`?([A-Za-z0-9_./\-]+)`?\s*$", issue["body"])
    return m.group(1) if m else (env("AGENT_BASE_BRANCH") or scm.default_branch)


def mr_body(issue: Dict, result: Dict, run_url: str) -> str:
    def verdict(v: Dict) -> str:
        return "✅ pass" if v["rc"] == 0 else f"❌ rc={v['rc']}"

    rows = "\n".join(f"| `{v['cmd']}` | {verdict(v)} | {v['seconds']}s |" for v in result.get("verify", []))
    failing = [v for v in result.get("verify", []) if v["rc"] != 0]
    tails = "".join(f"\n<details><summary>{v['cmd']} output (tail)</summary>\n\n```\n{v['tail'][-2000:]}\n```\n</details>\n"
                    for v in failing)
    reverted = "".join(f"\n- `{p}`" for p in result.get("reverted", []))
    denied = "".join(f"\n- {d}" for d in result.get("denied", [])[:15])
    new = " New use case: scaffolded `usecase.yaml`, `AGENT.md`, `requirements.txt`, `README.md`." \
        if result.get("new_usecase") else ""
    commits = "".join(f"\n1. {c}" for c in result.get("commits") or [])
    fallback = (f"> ⚠️ **Test fallback:** Bedrock refused Amazon Ergo 1.0 ({result['fallback_reason'][:200]}), so this code "
                f"was written by `{result.get('model')}`, not Ergo. Clear the CI/CD variable `ERGO_FALLBACK_MODEL` once "
                "Ergo access is granted.\n\n") if result.get("fallback_reason") else ""
    return (f"Resolves #{issue['number']} (board agent: Claude Code on Amazon Ergo 1.0, AgentCore Runtime).{new}\n\n"
            + fallback
            + (f"### Commits (one per sub-task agent)\n{commits}\n\n" if commits else "") +
            f"### Agent summary\n{result.get('summary') or '(none)'}\n\n"
            f"### Verify (re-run by the harness after the session)\n| command | result | time |\n|---|---|---|\n{rows or '| (none) | | |'}\n{tails}"
            + (f"\n### Reverted (outside this issue's scope)\n{reverted}\n" if reverted else "")
            + (f"\n### Refused tool calls\n{denied}\n" if denied else "")
            + f"\nUse case `{result.get('usecase')}`"
            + (f", `{result.get('param')}`" if result.get("param") else "")
            + f". Run: {run_url}\n\n🤖 Generated by the board agent. Review before merging.\n"
            + (f"<!-- {USECASE_MARK}{result['usecase']} -->\n" if result.get("usecase") else ""))


def new_job_id(n: int, kind: str = "") -> str:
    return f"{n}{kind}-{env('CI_PIPELINE_ID') or env('GITHUB_RUN_ID') or 'local'}-{uuid.uuid4().hex[:8]}"


# --------------------------------------------------------------------------- waits that survive the CI job

STARTED = time.time()
INFLIGHT = "agent-jobs/inflight"


class Pending(BaseException):
    """The CI job stops waiting; the runtime job goes on and the next pipeline picks up its result.

    A BaseException, so the ``except Exception`` blocks that report failures let it through: it isn't one.
    """

    def __init__(self, job_id: str, why: str, first: bool) -> None:
        super().__init__(f"{job_id}: {why}")
        self.job_id, self.why, self.first = job_id, why, first


def budget_left() -> float:
    """Seconds this CI job may still spend waiting for runtime jobs."""
    return STARTED + float(env("BRIDGE_BUDGET_MINUTES", "45")) * 60 - time.time()


def session_expired(exc: BaseException) -> bool:
    code = (getattr(exc, "response", None) or {}).get("Error", {}).get("Code", "")
    return code in ("ExpiredToken", "ExpiredTokenException", "RequestExpired") or "ExpiredToken" in str(exc)


def explain(exc: BaseException) -> str:
    """The error for a comment, with its real name when the CI job's AWS session ran out."""
    if session_expired(exc):
        return (f"the CI job's AWS session expired (GitLab's credential vendor gives 1 h): {exc}\n"
                f"Lower BRIDGE_BUDGET_MINUTES if this repeats.")
    return str(exc)


def park(aws, n: int, record: Dict) -> None:
    """Where to continue issue ``n`` once ``record['job_id']`` is done. Written BEFORE waiting: when the
    session has expired, nothing can be written any more."""
    aws.put_json(f"{INFLIGHT}/{n}.json", {**record, "issue": n, "parked": now()})
    aws.inflight.add(n)


def settle(aws, n: int) -> None:
    """Issue ``n``'s flow ended (done or failed): the next pipeline has nothing to pick up."""
    if n in aws.inflight:
        try:
            aws.put_json(f"{INFLIGHT}/{n}.json", {"issue": n, "done": True, "settled": now()})
            aws.inflight.discard(n)
        except Exception as exc:  # noqa: BLE001 - the next pipeline then resumes once more, harmlessly
            log(f"#{n}: couldn't clear its inflight record: {explain(exc)[:300]}")


def parked_flows(aws) -> List[Dict]:
    out = []
    for key in aws.list_keys(f"{INFLIGHT}/"):
        try:
            rec = aws.get_json(key)
        except Exception as exc:  # noqa: BLE001
            log(f"{key}: unreadable ({str(exc)[:200]})")
            continue
        if not rec.get("done"):
            out.append(rec)
    return sorted(out, key=lambda r: r.get("submitted", 0))


def collect(aws, job_id: str, submitted: float, parkable: bool, first: bool = True) -> Dict:
    """result.json of ``job_id``. Raises Pending when this CI job's budget (or AWS session) ends first."""
    minutes = int(env("AGENT_WAIT_MINUTES", "80"))
    job_left = submitted + minutes * 60 - time.time()
    budget = budget_left() if parkable else job_left
    try:
        result = aws.wait_result(f"agent-jobs/{job_id}/output/result.json", max(0.0, min(job_left, budget)))
    except TimeoutError:
        if parkable and budget < job_left:
            raise Pending(job_id, "still running at this CI job's wait budget", first) from None
        raise RuntimeError(f"no result after {minutes} min (s3://{env('AGENT_JOBS_BUCKET')}/agent-jobs/{job_id}/"
                           "output/result.json); check the runtime's CloudWatch logs") from None
    except Exception as exc:
        if parkable and session_expired(exc):
            raise Pending(job_id, "the CI job's AWS session expired", first) from None
        raise
    log(f"{job_id}: result {result.get('status')}, files={result.get('files')}")
    return result


def local_commit(sha: str, fallback: str) -> str:
    """``sha`` if this clone has it (the commit a parked job started from), else ``fallback``."""
    ok = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode == 0
    return sha if sha and ok else fallback


def dispatch(aws, job_id: str, ref: str, job: Dict, arn: str = "", resume_at: Optional[Dict] = None) -> Dict:
    """Snapshot ``ref`` + ``job`` to S3, invoke a runtime (default: the coder), wait for result.json.

    With ``resume_at`` (``{"issue": n, "stage": ..., ...}``) the wait may outlive this CI job: the job is parked
    first, and if it is still running at the budget, Pending is raised and the next pipeline continues there.
    """
    if not arn and env("ERGO_FALLBACK_MODEL"):   # coder jobs only; test-only fallback, off by default
        job = {**job, "fallback_model": env("ERGO_FALLBACK_MODEL")}
    arn = arn or env("AGENT_RUNTIME_ARN")
    prefix = f"agent-jobs/{job_id}"
    with tempfile.TemporaryDirectory() as tmp:
        tarball = os.path.join(tmp, "repo.tar.gz")
        git("archive", "--format=tar.gz", "-o", tarball, ref)
        jpath = os.path.join(tmp, "job.json")
        json.dump(job, open(jpath, "w"))
        aws.upload(tarball, f"{prefix}/input/repo.tar.gz")
        aws.upload(jpath, f"{prefix}/input/job.json")
    reply = aws.invoke({"job_id": job_id, "bucket": env("AGENT_JOBS_BUCKET"), "prefix": prefix,
                        "runtime_arn": arn}, session=f"board-{job_id}-{uuid.uuid4().hex}", arn=arn)
    log(f"{job_id}: runtime replied {reply}")
    if reply.get("status") not in ("accepted", "already_running"):
        raise RuntimeError(f"runtime refused the job: {reply}")
    submitted = time.time()
    if resume_at is not None:
        park(aws, resume_at["issue"], {**resume_at, "job_id": job_id, "submitted": submitted,
                                       "ref_sha": git("rev-parse", ref).strip()})
    return collect(aws, job_id, submitted, parkable=resume_at is not None)


def apply_result(aws, job_id: str, start_ref: str, branch: str, message: str, scm, *, force: bool) -> str:
    """Put the job's commits on top of ``start_ref`` and push them to ``branch``. Returns the new head sha.

    New runtimes return the whole commit series (one commit per sub-task, ``result.mbox``), applied with
    ``git am`` so each sub-task stays its own commit. Older ones return one patch, committed as one commit.
    """
    ident = IDENT
    with tempfile.TemporaryDirectory() as tmp:
        mbox, patch = os.path.join(tmp, "result.mbox"), os.path.join(tmp, "result.patch")
        git("checkout", "-q", "-B", branch, start_ref)
        try:
            aws.download(f"agent-jobs/{job_id}/output/result.mbox", mbox)
        except Exception:  # noqa: BLE001 - older runtime image: no mbox
            open(mbox, "w").close()
        if os.path.getsize(mbox):
            git(*ident, "am", "--quiet", "--keep-cr", mbox)
        else:
            aws.download(f"agent-jobs/{job_id}/output/result.patch", patch)
            git("apply", "--index", "--binary", patch)
            git(*ident, "commit", "-q", "-m",
                f"{message}\n\nGenerated by the board agent (Claude Code on Amazon Ergo 1.0), job {job_id}.")
    args = ["push", "--quiet"] + (["--force"] if force else []) + [scm.push_url(), f"HEAD:refs/heads/{branch}"]
    git(*args, secret=scm.token)
    return git("rev-parse", "HEAD").strip()


def no_change_reason(result: Dict) -> str:
    status = result.get("status")
    reason = result.get("error") or ("the agent made no change" if status == "no_changes" else status)
    return f"{reason}\n\nAgent summary:\n{result.get('summary') or '(none)'}"


DEFERRED = "deferred"


def defer(scm, issue: Dict, uc: str, other: Dict) -> str:
    """Leave the issue in the trigger column, marked waiting; say why once."""
    n = issue["number"]
    if WAITING not in issue["labels"]:
        scm.relabel(n, [WAITING], [RUNNING])
        scm.comment(n, f"🤖 Waiting: use case `{uc}` is new and is being created by #{other['issue']} "
                       f"({other['url']}). This issue starts once that is merged (or closed).")
    else:
        scm.relabel(n, [], [RUNNING])
    return DEFERRED


def run_issue(scm, issue: Dict, aws) -> str:
    """One issue -> its own branch agent/<n>-<short use case> -> one MR/PR (reused when the issue runs again)."""
    n = issue["number"]
    base = base_branch(scm, issue)
    git("fetch", "--quiet", "origin", f"+refs/heads/{base}:refs/remotes/origin/{base}")
    uc = usecase_of(issue)
    if uc and (other := blocked_by(scm, uc, n, base)):
        return defer(scm, issue, uc, other)
    job_id = new_job_id(n)
    labels = issue["labels"]
    attempt = new_attempt("issue", job_id)
    head = None
    scm.relabel(n, [RUNNING], [FAILED, WAITING])
    scm.comment(n, f"🤖 Picked up by the board agent (job `{job_id}`, base `{base}`). Run: {scm.run_url()}")
    try:
        if uc is None:
            routed = classify_issue(scm, aws, issue, base)
            uc = routed["usecase"]
            kind = "a **new** use case" if routed.get("new") else "the existing use case"
            scm.comment(n, f"🤖 Amazon Ergo routed this issue to {kind} `{uc}`: {routed.get('reason', '')}\n"
                           f"Wrong? Change the `{usecase_label(uc)}` label and move the issue back to {TRIGGER}.")
        label = usecase_label(uc)
        if label not in issue["labels"]:
            scm.ensure_labels({label: USECASE_COLOR})
            scm.relabel(n, [label], [])
        labels = [label] + [l for l in issue["labels"]
                            if re.sub(r"[^a-z]", "", l.partition(":")[0].lower()) != "usecase"]
        if other := blocked_by(scm, uc, n, base):
            return defer(scm, {**issue, "labels": labels}, uc, other)
        head = branch_name(n, uc)
        job = {"mode": "issue", "issue_iid": n, "title": issue["title"], "body": issue["body"],
               "labels": labels, "web_url": issue["url"], "base_branch": base, "platform": scm.platform}
        flow = {"flow": "issue", "issue": n, "uc": uc, "head": head, "base": base, "labels": labels,
                "attempt": attempt}
        result = dispatch(aws, job_id, f"origin/{base}", job, resume_at={**flow, "stage": "coder"})
    except Exception as exc:
        issue_failed(scm, issue, job_id, attempt, uc, head, exc)
        raise
    return issue_coded(scm, aws, issue, flow, job_id, result, f"origin/{base}")


def issue_failed(scm, issue: Dict, job_id: str, attempt: Dict, uc: Optional[str], head: Optional[str],
                 exc: BaseException) -> None:
    n = issue["number"]
    scm.comment(n, f"🤖 The board agent stopped on job `{job_id}`:\n\n```\n{explain(exc)[:3000]}\n```\n"
                   f"Move the issue back to **{TRIGGER}** to retry. Run: {scm.run_url()}")
    scm.relabel(n, [FAILED], [RUNNING, TRIGGER])
    record(scm, issue, attempt, "failed", usecase=uc, head=head, error=str(exc)[:500])


def issue_coded(scm, aws, issue: Dict, flow: Dict, job_id: str, result: Dict, start_ref: str) -> str:
    """The coder's result is in: its commits on the issue's branch, the MR/PR, then the review loop."""
    n, uc, head, base, attempt = issue["number"], flow["uc"], flow["head"], flow["base"], flow["attempt"]
    attempt["coder"] = coder_stats(result)
    status = result.get("status")
    try:
        if status not in ("changes", "changes_unverified"):
            raise RuntimeError(no_change_reason(result))
        # A retry of this issue replaces its branch; the MR/PR for the branch is reused.
        apply_result(aws, job_id, start_ref, head, f"Resolve #{n}: {issue['title']}"[:250], scm, force=True)
        link = scm.open_change(head, base, f"Resolve #{n}: {issue['title']}"[:250],
                               mr_body(issue, result, scm.run_url()), draft=status != "changes")
        note = "" if status == "changes" else " Some verify commands failed, so it's a draft. See its description."
        scm.comment(n, f"🤖 {scm.change_word.capitalize()} {link} (branch `{head}`).{note} "
                       f"To ask for changes, comment `{FIX_COMMANDS[0]} <what to change>` on it.")
        scm.relabel(n, [REVIEW], [RUNNING, TRIGGER])
    except Exception as exc:
        issue_failed(scm, issue, job_id, attempt, uc, head, exc)
        raise
    flow = {**flow, "status": status, "link": link}
    return flow_reviewed(scm, aws, issue, flow, result)


def flow_reviewed(scm, aws, issue: Dict, flow: Dict, coder_result: Dict, at: Optional[Dict] = None) -> str:
    """Review loop, then the scoreboard. Shared by issues, /fix requests and resumed flows."""
    loop = review_loop(scm, aws, {**issue, "labels": flow["labels"]}, flow["head"], flow["base"], coder_result,
                       card=flow["attempt"], flow=flow, at=at)
    record(scm, issue, flow["attempt"], outcome_of(loop, flow.get("status")), usecase=flow.get("uc"),
           head=flow["head"])
    return flow["link"]


# --------------------------------------------------------------------------- /fix on the agent's MR / PR

FIX_COMMANDS = ("/fix", "/agent fix")
FIX_MARK = "board-agent:fix:"          # hidden marker in the agent's reply = this comment is handled


def fix_request(body: str) -> Optional[str]:
    """The instruction after ``/fix`` (or ``/agent fix``) at the start of a comment, else None."""
    text = (body or "").strip()
    for cmd in sorted(FIX_COMMANDS, key=len, reverse=True):
        if text.lower().startswith(cmd) and (len(text) == len(cmd) or text[len(cmd)] in " \n\t:"):
            return text[len(cmd):].lstrip(" :\t\n")
    return None


def pending_fixes(scm) -> List[Dict]:
    """Unhandled /fix comments by the linked issue's author on open agent/issue-<n> MRs/PRs, oldest first."""
    extra = {u.strip().lower() for u in env("AGENT_FIX_USERS").split(",") if u.strip()}
    out = []
    for change in scm.agent_changes():
        comments = scm.change_comments(change["number"])
        handled = {m.group(1) for c in comments for m in re.finditer(FIX_MARK + r"(\w+)", c["body"])}
        authors = set()
        for i in change["issues"]:
            try:
                authors.add(scm.get(i)["author"].lower())
            except Exception as exc:  # noqa: BLE001 - issue deleted or moved
                log(f"{scm.change_word} {change['number']}: can't read issue #{i} ({exc})")
        if not authors:
            continue
        author = ", @".join(sorted(authors))
        allowed = authors | extra
        for c in comments:
            ask = fix_request(c["body"])
            if ask is None or str(c["id"]) in handled:
                continue
            if c["author"].lower() not in allowed:
                scm.comment_change(change["number"], f"🤖 `/fix` from @{c['author']} ignored: only the authors of its issues "
                                   f"(@{author}) can ask the board agent for changes. <!-- {FIX_MARK}{c['id']} -->")
                handled.add(str(c["id"]))
                continue
            out.append({**change, "comment": c, "ask": ask})
    return sorted(out, key=lambda f: f["comment"]["created"])


def fix_body(result: Dict, ask: str, run_url: str) -> str:
    """The MR/PR description's report (summary, verify table, ...) without its 'Resolves #n' line."""
    report = mr_body({"number": 0}, result, run_url)
    report = report[report.index("### Agent summary"):]
    return f"Follow-up for: _{ask[:300]}_\n\n{report}"


def fix_once(scm, aws, issue: Dict, change: Dict, ask: str, author: str, skip_id: Any = None,
             resume_at: Optional[Dict] = None) -> Dict:
    """One coder (Ergo) run on the MR's own branch for ``ask``. Pushes its commits; returns its result."""
    n, number, head = issue["number"], change["number"], change["head"]
    job_id = new_job_id(n, "fix")
    git("fetch", "--quiet", "origin", f"+refs/heads/{head}:refs/remotes/origin/{head}")
    thread = [x for x in scm.change_comments(number)
              if x["id"] != skip_id and FIX_MARK not in x["body"] and not x["body"].startswith("🤖")][-20:]
    job = {"mode": "fix", "issue_iid": n, "title": issue["title"], "body": issue["body"],
           "labels": issue["labels"], "web_url": change["url"], "base_branch": change["base"],
           "platform": scm.platform, "fix_request": ask, "fix_author": author,
           "change_description": change.get("description", "")[-6000:],
           "review_comments": [{"author": x["author"], "body": x["body"][:2000], "path": x.get("path")}
                               for x in thread]}
    park_at = None if resume_at is None else {**resume_at, "ask": ask, "change": _change_ref(change)}
    result = dispatch(aws, job_id, f"origin/{head}", job, resume_at=park_at)
    return fix_apply(scm, aws, issue, change, ask, job_id, result, f"origin/{head}")


def _change_ref(change: Dict) -> Dict:
    return {k: change.get(k) for k in ("number", "head", "base", "url", "issues")}


def fix_apply(scm, aws, issue: Dict, change: Dict, ask: str, job_id: str, result: Dict, start_ref: str) -> Dict:
    """A fix job's result is in: push its commits on top of ``start_ref`` (fast-forward only) and say so."""
    if result.get("status") not in ("changes", "changes_unverified"):
        raise RuntimeError(no_change_reason(result))
    apply_result(aws, job_id, start_ref, change["head"], f"Address /fix on #{issue['number']}: {ask[:150]}", scm,
                 force=False)
    scm.comment_change(change["number"], f"🤖 Pushed new commit(s) for this request (job `{job_id}`).\n\n"
                                         + fix_body(result, ask, scm.run_url()))
    return result


def fix_failed(scm, issue: Dict, number: int, attempt: Dict, flow: Dict, exc: BaseException) -> None:
    scm.comment_change(number, f"🤖 The board agent stopped on this `/fix`:\n\n```\n{explain(exc)[:3000]}\n```\n"
                               f"Comment `/fix ...` again to retry. Run: {scm.run_url()}")
    record(scm, issue, attempt, "failed", usecase=flow.get("uc"), head=flow["head"], error=str(exc)[:500])


def run_fix(scm, fix: Dict, aws) -> str:
    n, number, c = fix["issue"], fix["number"], fix["comment"]
    scm.comment_change(number, f"🤖 Working on this `/fix`. Run: {scm.run_url()} <!-- {FIX_MARK}{c['id']} -->")
    issue = scm.get(n)
    attempt = new_attempt("fix", "", ask=fix["ask"][:300], requested_by=c["author"])
    flow = {"flow": "fix", "issue": n, "uc": fix.get("usecase"), "head": fix["head"], "base": fix["base"],
            "labels": issue["labels"], "attempt": attempt, "link": fix["url"]}
    try:
        result = fix_once(scm, aws, issue, fix, fix["ask"], c["author"], skip_id=c["id"],
                          resume_at={**flow, "stage": "fix"})
        attempt["coder"] = coder_stats(result)
    except Exception as exc:
        fix_failed(scm, issue, number, attempt, flow, exc)
        raise
    return flow_reviewed(scm, aws, issue, {**flow, "status": result.get("status")}, result)


# --------------------------------------------------------------------------- review (Opus) + auto-merge

REVIEW_MARK = "board-agent:review:"


def auto_merge_enabled() -> bool:
    """AUTO_MERGE (default ON): merge what Opus approved. 0/false/no/off = Opus only comments, a human merges."""
    return env("AUTO_MERGE", "1").lower() not in ("0", "false", "no", "off")


def review_comment(verdict: Dict, round_no: int, sha: str) -> str:
    icon = "✅ Approved" if verdict.get("decision") == "approve" else "🔁 Changes requested"
    rows = "\n".join(f"| {f['severity']} | `{f.get('file') or ''}{':' + str(f['line']) if f.get('line') else ''}` | "
                     f"{f.get('issue', '')} | {f.get('fix', '')} |" for f in verdict.get("findings") or [])
    verify = ", ".join(f"{'✅' if v['rc'] == 0 else '❌'} `{v['cmd']}`" for v in verdict.get("verify") or [])
    scores = verdict.get("scores") or {}
    score = (f"**Quality score: {verdict['score']}/100**"
             + (" (" + ", ".join(f"{k.replace('_', ' ')} {v}/5" for k, v in scores.items()) + ")" if scores else "")
             + "\n\n") if verdict.get("score") is not None else ""
    return (f"### 🧐 Review by Claude Opus 5.5: {icon} (round {round_no}, `{sha[:10]}`)\n\n"
            f"{score}{verdict.get('summary') or ''}\n\n"
            + (f"| severity | where | issue | fix |\n|---|---|---|---|\n{rows}\n\n" if rows else "")
            + (f"Reviewer's own test run: {verify}\n\n" if verify else "")
            + f"_Code by Amazon Ergo 1.0; review and score by `{verdict.get('model', 'claude-opus-5-5')}` "
              f"(read-only: it never changes the code)._ "
            f"<!-- {REVIEW_MARK}{round_no}:{sha} -->")


def review_once(scm, aws, issue: Dict, change: Dict, coder_result: Dict, round_no: int,
                resume_at: Optional[Dict] = None) -> Dict:
    head, base = change["head"], change["base"]
    git("fetch", "--quiet", "origin", f"+refs/heads/{head}:refs/remotes/origin/{head}",
        f"+refs/heads/{base}:refs/remotes/origin/{base}")
    sha = git("rev-parse", f"origin/{head}").strip()
    job = {"mode": "review", "issue_iid": issue["number"], "title": issue["title"], "body": issue["body"],
           "labels": issue["labels"], "web_url": change["url"], "base_branch": base,
           "diff": git("diff", "--binary", f"origin/{base}...origin/{head}")[:400000],
           "coder_verify": coder_result.get("verify") or []}
    verdict = dispatch(aws, new_job_id(issue["number"], "review"), sha, job,
                       arn=env("REVIEWER_RUNTIME_ARN"), resume_at=resume_at)
    return review_posted(scm, change, verdict, round_no, sha)


def review_posted(scm, change: Dict, verdict: Dict, round_no: int, sha: str) -> Dict:
    verdict["sha"] = sha
    if verdict.get("status") != "reviewed":
        verdict = {**verdict, "decision": "error", "summary": f"review failed: {verdict.get('error')}"}
    scm.comment_change(change["number"], review_comment(verdict, round_no, sha))
    return verdict


CONFLICT_MARK = "board-agent:conflict:"


def merge_conflicts(base: str, head: str) -> List[str]:
    """Files that conflict when merging origin/<head> into origin/<base> (empty = merges cleanly).

    ``git merge-tree --write-tree`` does the merge in memory: no checkout, no working tree touched.
    """
    git("fetch", "--quiet", "origin", f"+refs/heads/{head}:refs/remotes/origin/{head}",
        f"+refs/heads/{base}:refs/remotes/origin/{base}")
    proc = subprocess.run(["git", "merge-tree", "--write-tree", "--name-only", "--no-messages",
                           f"origin/{base}", f"origin/{head}"], capture_output=True, text=True)
    if proc.returncode == 0:
        return []
    if proc.returncode == 1:          # conflicts: line 1 is the tree id, then one conflicted path per line
        return [p for p in proc.stdout.splitlines()[1:] if p.strip()] or ["(unknown files)"]
    raise RuntimeError(f"git merge-tree failed: {(proc.stdout + proc.stderr)[-500:]}")


def hand_conflict_to_human(scm, issue: Dict, change: Dict, files: List[str]) -> str:
    """The agent never resolves merge conflicts: flag the MR/PR and the issue for a human, once per head."""
    sha = git("rev-parse", f"origin/{change['head']}").strip()
    if not any(f"{CONFLICT_MARK}{sha}" in c["body"] for c in scm.change_comments(change["number"])):
        listing = "\n".join(f"- `{f}`" for f in files[:30])
        scm.comment_change(change["number"],
                           f"🤖 **Merge conflict with `{change['base']}`: a human needs to resolve it.** The board agent "
                           f"doesn't resolve conflicts, and won't review or merge this {scm.change_word} until they're "
                           f"gone.\n\nConflicting files:\n{listing}\n\nAfter resolving, merge it yourself, or comment "
                           f"`/fix <anything still to change>` to send it back through Ergo and the Opus review. "
                           f"<!-- {CONFLICT_MARK}{sha} -->")
        for i in change.get("issues") or [issue["number"]]:
            scm.relabel(i, [CONFLICT], [])
    return "merge_conflict"


def review_loop(scm, aws, issue: Dict, head: str, base: str, coder_result: Dict,
                card: Optional[Dict] = None, flow: Optional[Dict] = None, at: Optional[Dict] = None) -> str:
    """Opus reviews; on "request_changes" the Ergo coder fixes (up to REVIEW_ROUNDS); on approve, merge.

    Auto-merge needs ALL of: AUTO_MERGE=1, Opus approved this exact head commit, the coder's and the
    reviewer's verify runs passed, and the merge is pinned to that sha (a later push blocks it).
    ``flow`` lets a long wait be parked for the next pipeline; ``at`` continues a parked loop
    (stage "review" or "review_fix" of round ``at["round"]``, with that job's ``at["result"]``).
    """
    n = issue["number"]
    if at is None:
        change = scm.find_change(head)
        if change and (files := merge_conflicts(change["base"], head)):
            return hand_conflict_to_human(scm, issue, change, files)
        if change and CONFLICT in issue["labels"]:
            scm.relabel(n, [], [CONFLICT])       # a human resolved it since the last run
        if not env("REVIEWER_RUNTIME_ARN"):
            return "no_reviewer"
    rounds = int(env("REVIEW_ROUNDS", "2"))

    def here(stage: str, round_no: int) -> Optional[Dict]:
        if flow is None:
            return None
        return {**flow, "stage": stage, "round": round_no, "attempt": card,
                "coder_result": {"status": coder_result.get("status"), "verify": coder_result.get("verify") or []}}

    round_no = at["round"] if at else 1
    while round_no <= rounds + 1:
        change = scm.find_change(head)
        if not change:
            return "no_change_request"
        resumed = at["stage"] if at else ""
        if resumed != "review_fix":
            if round_no > 1 and not resumed and (files := merge_conflicts(change["base"], head)):   # base moved
                return hand_conflict_to_human(scm, issue, change, files)
            try:
                if resumed == "review":
                    verdict = review_posted(scm, change, at["result"], round_no, at["ref_sha"])
                else:
                    verdict = review_once(scm, aws, issue, change, coder_result, round_no,
                                          resume_at=here("review", round_no))
            except Exception as exc:  # noqa: BLE001 - leave it to a human
                scm.comment_change(change["number"], f"🤖 Review failed: `{explain(exc)[:500]}`. "
                                                     "A human needs to review.")
                return "review_error"
            if card is not None:
                card["reviews"].append(review_stats(verdict, round_no))
            decision = verdict.get("decision")
            if decision == "approve":
                return _approved(scm, issue, change, head, verdict, coder_result, round_no)
            if decision != "request_changes" or round_no > rounds:
                scm.comment_change(change["number"], f"🤖 Still not approved after {rounds} fix round(s): a human "
                                                     f"needs to look. Comment `/fix ...` to send the agent back in.")
                return "needs_human"
        try:
            if resumed == "review_fix":
                coder_result = fix_apply(scm, aws, issue, change, at["ask"], at["job_id"], at["result"],
                                         local_commit(at["ref_sha"], f"origin/{head}"))
            else:
                coder_result = fix_once(scm, aws, issue, change, _findings_as_request(verdict),
                                        author="reviewer (Claude Opus 5.5)", resume_at=here("review_fix", round_no))
            if card is not None:
                card["fixes"].append(coder_stats(coder_result))
        except Exception as exc:  # noqa: BLE001
            scm.comment_change(change["number"], f"🤖 The coder couldn't address the review: `{explain(exc)[:500]}`")
            return "fix_failed"
        at = None
        round_no += 1
    return "needs_human"


def _approved(scm, issue: Dict, change: Dict, head: str, verdict: Dict, coder_result: Dict, round_no: int) -> str:
    n = issue["number"]
    verified = coder_result.get("status") == "changes" and all(v["rc"] == 0 for v in verdict.get("verify") or [])
    if auto_merge_enabled() and verified:
        try:
            scm.mark_ready(change["number"])
            scm.merge(change["number"], verdict["sha"])
        except Exception as exc:  # noqa: BLE001 - e.g. protected branch, pipeline still running
            if files := merge_conflicts(change["base"], head):   # the base moved after the review
                return hand_conflict_to_human(scm, issue, change, files)
            scm.comment_change(change["number"], f"🤖 Approved, but auto-merge failed: `{str(exc)[:500]}`")
            return "approved_not_merged"
        for i in change.get("issues") or [n]:
            scm.comment(i, f"🤖 Merged {change['url']} after Claude Opus 5.5 approved it (round {round_no}).")
            scm.relabel(i, [], [REVIEW])
        return "merged"
    why = "AUTO_MERGE is off" if not auto_merge_enabled() else "some verify commands didn't pass"
    scm.comment_change(change["number"], f"🤖 Approved by the reviewer; not merged automatically ({why}).")
    return "approved"


def _findings_as_request(verdict: Dict) -> str:
    lines = [f"The reviewer (Claude Opus 5.5) requested changes: {verdict.get('summary', '')}"]
    for f in verdict.get("findings") or []:
        if f.get("severity") in ("blocker", "major", "minor"):
            where = f"{f.get('file') or ''}{':' + str(f['line']) if f.get('line') else ''}"
            lines.append(f"- [{f['severity']}] {where} {f.get('issue', '')} Fix: {f.get('fix', '')}".strip())
    return "\n".join(lines)


# --------------------------------------------------------------------------- scoreboard (how Ergo did, per issue)

SCOREBOARD_BRANCH = env("SCOREBOARD_BRANCH", "scoreboard")
OUTCOMES = {"merged": "merged", "approved": "approved", "approved_not_merged": "approved",
            "needs_human": "needs human", "review_error": "needs human", "fix_failed": "needs human",
            "merge_conflict": "merge conflict", "no_reviewer": "awaiting review", "no_change_request": "closed"}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_attempt(kind: str, job_id: str, **extra: Any) -> Dict:
    return {"kind": kind, "job_id": job_id, "started": now(), "coder": None, "reviews": [], "fixes": [], **extra}


def coder_stats(result: Dict) -> Dict:
    """What the HARNESS measured for one Ergo run (never the model's own claims)."""
    verify = result.get("verify") or []
    subtasks = result.get("subtasks") or []
    return {"status": result.get("status"), "tests_passed": bool(verify) and all(v["rc"] == 0 for v in verify),
            "verify": [{"cmd": v.get("cmd"), "rc": v.get("rc")} for v in verify],
            "turns": int(result.get("turns") or 0), "subtasks_planned": len(subtasks),
            "subtasks_done": sum(1 for t in subtasks if t.get("status") == "done"),
            "commits": len(result.get("commits") or []), "files": len(result.get("files") or []),
            "denied": len(result.get("denied") or []), "reverted": len(result.get("reverted") or []),
            "new_usecase": bool(result.get("new_usecase")), "model": result.get("model", ""),
            "error": (result.get("error") or "")[:300]}


def review_stats(verdict: Dict, round_no: int) -> Dict:
    sev: Dict[str, int] = {}
    for f in verdict.get("findings") or []:
        sev[f.get("severity", "major")] = sev.get(f.get("severity", "major"), 0) + 1
    verify = verdict.get("verify") or []
    return {"round": round_no, "decision": verdict.get("decision"), "findings": sev,
            "score": verdict.get("score"), "scores": verdict.get("scores") or {},
            "tests_passed": bool(verify) and all(v["rc"] == 0 for v in verify),
            "sha": (verdict.get("sha") or "")[:12], "model": verdict.get("model", "")}


def outcome_of(loop_result: str, coder_status: Optional[str]) -> str:
    outcome = OUTCOMES.get(loop_result, loop_result)
    if coder_status != "changes" and outcome in ("approved", "awaiting review"):
        return "draft"           # its tests failed: never merged automatically
    return outcome


def publish_scoreboard(scm, update, message: str) -> None:
    """Apply ``update(runs_dir)`` on the scoreboard branch, re-render the page and push (retries on races).

    The branch holds only data (runs/*.json) and the rendered page: the bot never pushes to the default branch.
    """
    import scoreboard   # ci/scoreboard.py, next to this file

    url = scm.push_url()
    for attempt in range(4):
        with tempfile.TemporaryDirectory() as tmp:
            git("init", "-q", tmp)
            if git("ls-remote", "--heads", url, f"refs/heads/{SCOREBOARD_BRANCH}", secret=scm.token).strip():
                git("-C", tmp, "fetch", "-q", url, f"refs/heads/{SCOREBOARD_BRANCH}", secret=scm.token)
                git("-C", tmp, "checkout", "-q", "-B", SCOREBOARD_BRANCH, "FETCH_HEAD")
            else:
                git("-C", tmp, "checkout", "-q", "--orphan", SCOREBOARD_BRANCH)
            os.makedirs(os.path.join(tmp, "runs"), exist_ok=True)
            update(os.path.join(tmp, "runs"))
            scoreboard.write(tmp)
            git("-C", tmp, "add", "-A")
            if not git("-C", tmp, "status", "--porcelain").strip():
                return
            git("-C", tmp, *IDENT, "commit", "-q", "-m", message)
            push = subprocess.run(["git", "-C", tmp, "push", "-q", url, f"HEAD:refs/heads/{SCOREBOARD_BRANCH}"],
                                  capture_output=True, text=True)
            if push.returncode == 0:
                return
            log(f"scoreboard push was rejected (try {attempt + 1}); fetching again")
    raise RuntimeError(f"could not update the {SCOREBOARD_BRANCH} branch")


def record(scm, issue: Dict, attempt: Dict, outcome: str, *, usecase: Optional[str] = None,
           head: Optional[str] = None, error: str = "") -> None:
    """Add this attempt to runs/<issue>.json and refresh the page. Never fails the issue run itself."""
    attempt.update(finished=now(), outcome=outcome, **({"error": error} if error else {}))
    change = scm.find_change(head) if head else None
    n = issue["number"]

    def update(runs: str) -> None:
        path = os.path.join(runs, f"{n}.json")
        rec = json.load(open(path)) if os.path.isfile(path) else {"issue": n, "attempts": []}
        rec.update(title=issue.get("title", ""), url=issue.get("url", ""), outcome=outcome, updated=now())
        if usecase:
            rec["usecase"] = usecase
        if head:
            rec["branch"] = head
        if change:
            rec["mr"] = {"number": change["number"], "url": change["url"]}
        rec["attempts"].append(attempt)
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)

    try:
        publish_scoreboard(scm, update, f"Scoreboard: #{n} {attempt['kind']} -> {outcome}")
    except Exception as exc:  # noqa: BLE001 - the scoreboard must never break the agent
        log(f"scoreboard not updated for #{n}: {str(exc)[:300]}")


def refresh_scoreboard(scm) -> None:
    """On every push to the default branch: mark MRs that people merged or closed, then re-render the page."""
    def update(runs: str) -> None:
        for path in sorted(os.listdir(runs)):
            if not path.endswith(".json"):
                continue
            full = os.path.join(runs, path)
            rec = json.load(open(full))
            number = (rec.get("mr") or {}).get("number")
            if not number or rec.get("outcome") in ("merged", "closed"):
                continue
            try:
                state = scm.change_state(number)
            except Exception as exc:  # noqa: BLE001
                log(f"scoreboard: can't read {scm.change_word} {number}: {exc}")
                continue
            if state in ("merged", "closed"):
                rec.update(outcome=state, updated=now(), **({"merged_by": "human"} if state == "merged" else {}))
                with open(full, "w") as fh:
                    json.dump(rec, fh, indent=1, sort_keys=True)

    publish_scoreboard(scm, update, "Scoreboard: refresh after a merge")


class Aws:
    def __init__(self) -> None:
        import boto3

        region = env("AWS_REGION") or env("AWS_DEFAULT_REGION") or "us-west-2"
        self.bucket = env("AGENT_JOBS_BUCKET")
        self.arn = env("AGENT_RUNTIME_ARN")
        if not (self.bucket and self.arn):
            raise SystemExit("AGENT_JOBS_BUCKET and AGENT_RUNTIME_ARN are required (outputs of agentcore/deploy.sh)")
        self.s3 = boto3.client("s3", region_name=region)
        self.ac = boto3.client("bedrock-agentcore", region_name=region)
        self.inflight: set = set()        # issues whose flow has an inflight record (see park)

    def put_json(self, key: str, obj: Dict) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=json.dumps(obj).encode(),
                           ContentType="application/json")

    def get_json(self, key: str) -> Dict:
        return json.loads(self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read())

    def list_keys(self, prefix: str) -> List[str]:
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return [o["Key"] for page in pages for o in page.get("Contents") or []]

    def upload(self, local: str, key: str) -> None:
        self.s3.upload_file(local, self.bucket, key)

    def download(self, key: str, local: str) -> None:
        self.s3.download_file(self.bucket, key, local)

    def invoke(self, payload: Dict, session: str, arn: str = "") -> Dict:
        resp = self.ac.invoke_agent_runtime(agentRuntimeArn=arn or self.arn, runtimeSessionId=session[:100],
                                            payload=json.dumps(payload).encode(),
                                            contentType="application/json", accept="application/json")
        body = resp["response"].read() if hasattr(resp.get("response"), "read") else resp.get("response", b"")
        try:
            return json.loads(body or b"{}")
        except ValueError:
            return {"status": "unparsed", "raw": body[:300].decode(errors="replace")}

    def wait_result(self, key: str, seconds: float) -> Dict:
        """result.json once it exists; TimeoutError after ``seconds`` (0 = look once)."""
        from botocore.exceptions import ClientError
        deadline = time.time() + seconds
        while True:
            try:
                obj = self.s3.get_object(Bucket=self.bucket, Key=key)
                return json.loads(obj["Body"].read())
            except self.s3.exceptions.NoSuchKey:
                pass
            except ClientError as exc:
                # Without s3:ListBucket, S3 answers "not written yet" with AccessDenied, not NoSuchKey.
                if exc.response.get("Error", {}).get("Code") not in ("AccessDenied", "403"):
                    raise
            if time.time() >= deadline:
                raise TimeoutError(key)
            time.sleep(max(0.0, min(20.0, deadline - time.time())))


def resume(scm, aws, rec: Dict) -> str:
    """Continue a flow an earlier pipeline parked: collect its job's result, then do what came next."""
    n, stage, job_id = rec["issue"], rec["stage"], rec["job_id"]
    aws.inflight.add(n)
    log(f"#{n}: resuming at {stage} (job {job_id})")
    issue = scm.get(n)
    try:
        result = collect(aws, job_id, rec["submitted"], parkable=True, first=False)
    except Exception as exc:
        where = scm.comment if stage == "coder" else (lambda _n, body: scm.comment_change(
            (rec.get("change") or scm.find_change(rec["head"]) or {"number": n})["number"], body))
        where(n, f"🤖 The board agent gave up on job `{job_id}` ({stage}, started by an earlier pipeline):"
                 f"\n\n```\n{explain(exc)[:3000]}\n```\nRun: {scm.run_url()}")
        if stage == "coder":
            scm.relabel(n, [FAILED], [RUNNING, TRIGGER])
        record(scm, issue, rec["attempt"], "failed", usecase=rec.get("uc"), head=rec["head"], error=str(exc)[:500])
        raise
    git("fetch", "--quiet", "origin", f"+refs/heads/{rec['base']}:refs/remotes/origin/{rec['base']}")
    if stage == "coder":
        return issue_coded(scm, aws, issue, rec, job_id, result,
                           local_commit(rec["ref_sha"], f"origin/{rec['base']}"))
    git("fetch", "--quiet", "origin", f"+refs/heads/{rec['head']}:refs/remotes/origin/{rec['head']}")
    if stage == "fix":
        change = rec["change"]
        try:
            fix_apply(scm, aws, issue, change, rec["ask"], job_id, result,
                      local_commit(rec["ref_sha"], f"origin/{rec['head']}"))
            rec["attempt"]["coder"] = coder_stats(result)
        except Exception as exc:
            fix_failed(scm, issue, change["number"], rec["attempt"], rec, exc)
            raise
        return flow_reviewed(scm, aws, issue, {**rec, "status": result.get("status")}, result)
    return flow_reviewed(scm, aws, issue, rec, rec["coder_result"], at={**rec, "result": result})


def drive(scm, aws, n: int, what: str, step) -> Optional[str]:
    """Run one flow of issue ``n``. A parked flow is reported (once per job), not counted as a failure."""
    try:
        out = step()
    except Pending as p:
        log(f"#{n}: {p.why}; job {p.job_id} is parked, the next pipeline continues it")
        if p.first:
            minutes = env("BRIDGE_BUDGET_MINUTES", "45")
            scm.comment(n, f"🤖 Still running: job `{p.job_id}`. This CI job stops waiting after {minutes} min "
                           f"(its AWS session would expire); the next scheduled pipeline picks up the result. "
                           f"Run: {scm.run_url()}")
        return None
    except Exception:
        settle(aws, n)
        raise
    settle(aws, n)
    log(f"{what}: {out}")
    return out


def main() -> int:
    if "--refresh-scoreboard" in sys.argv:      # the `scoreboard` CI job, on every push to the default branch
        refresh_scoreboard(provider())
        return 0
    scm = provider()
    scm.ensure_labels()
    aws = Aws()
    failed = 0
    parked = parked_flows(aws)
    for rec in parked:                 # first finish what earlier pipelines started
        try:
            drive(scm, aws, rec["issue"], f"#{rec['issue']} (resumed)", lambda rec=rec: resume(scm, aws, rec))
        except Exception as exc:  # noqa: BLE001 - reported on the issue / MR already
            failed += 1
            log(f"#{rec['issue']} (resumed) failed: {explain(exc)[:500]}")
    busy = set(aws.inflight)           # still parked: no new run, no /fix until it ends
    if budget_left() < 10 * 60:
        log("this CI job's wait budget is used up; new work waits for the next pipeline")
        return 1 if failed else 0
    limit = int(env("AGENT_MAX_JOBS", "1"))
    if env("ISSUE_NUMBER"):
        issues = [i for i in [scm.get(int(env("ISSUE_NUMBER")))] if RUNNING not in i["labels"]]
    else:
        issues = scm.candidates()
    issues = [i for i in issues if i["number"] not in busy]
    fixes = [] if env("ISSUE_NUMBER") else [f for f in pending_fixes(scm) if f["issue"] not in busy]
    if not issues and not fixes:
        log(f"no issue in {TRIGGER!r} and no /fix comment waiting for the agent")
        return 1 if failed else 0
    started = 0
    for issue in issues:       # waiting issues don't use up the AGENT_MAX_JOBS budget
        if started >= limit:
            break
        log(f"starting #{issue['number']}: {issue['title']}")
        try:
            outcome = drive(scm, aws, issue["number"], f"#{issue['number']}", lambda i=issue: run_issue(scm, i, aws))
            started += outcome != DEFERRED
        except Exception as exc:  # noqa: BLE001 - reported on the issue already
            failed += 1
            started += 1
            log(f"#{issue['number']} failed: {explain(exc)[:500]}")
    fixes = fixes[: max(0, limit - started)]
    for fix in fixes:
        log(f"starting /fix on {scm.change_word} {fix['number']} (issue #{fix['issue']}): {fix['ask'][:100]}")
        try:
            drive(scm, aws, fix["issue"], f"/fix {fix['number']}", lambda f=fix: run_fix(scm, f, aws))
        except Exception as exc:  # noqa: BLE001 - reported on the MR/PR already
            failed += 1
            log(f"/fix {fix['number']} failed: {explain(exc)[:500]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
