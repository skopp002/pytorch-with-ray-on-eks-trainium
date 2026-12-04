#!/usr/bin/env python3
"""Board -> AgentCore bridge. Runs in CI (GitLab scheduled pipeline or GitHub Actions schedule).

    issue in "In Progress"  ->  claim it  ->  repo snapshot + issue to S3  ->  InvokeAgentRuntime
    ->  wait for output/result.json  ->  apply patch on agent/issue-<n>  ->  push  ->  MR / PR
    ->  comment on the issue  ->  move it to "Agent Review" (or "Agent Failed")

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
  AGENT_WAIT_MINUTES   how long to wait for the runtime, default 80
  ISSUE_NUMBER         run exactly this issue (manual trigger), skipping the board scan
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
LABEL_COLORS = {REVIEW: "#1f75cb", RUNNING: "#e9be74", FAILED: "#dd2b0e"}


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

    def ensure_labels(self) -> None:
        existing = {l["name"] for l in http("GET", self._u("/labels", per_page=100), self.h)}
        for name, color in LABEL_COLORS.items():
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
        return [{"number": m["iid"], "head": m["source_branch"], "base": m["target_branch"], "url": m["web_url"],
                 "issue": int(m["source_branch"].rsplit("-", 1)[1]), "description": m.get("description") or ""}
                for m in mrs if re.fullmatch(r"agent/issue-\d+", m["source_branch"])]

    def change_comments(self, number: int) -> List[Dict]:
        notes = http("GET", self._u(f"/merge_requests/{number}/notes", sort="asc", order_by="created_at",
                                    per_page=100), self.h)
        return [{"id": n["id"], "author": (n.get("author") or {}).get("username", ""), "body": n.get("body") or "",
                 "created": n.get("created_at", ""), "path": (n.get("position") or {}).get("new_path")}
                for n in notes if not n.get("system")]

    def comment_change(self, number: int, body: str) -> None:
        http("POST", self._u(f"/merge_requests/{number}/notes"), self.h, {"body": body})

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

    def ensure_labels(self) -> None:
        existing = {l["name"] for l in http("GET", self._u("/labels", per_page=100), self.h)}
        for name, color in LABEL_COLORS.items():
            if name not in existing:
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
        return [{"number": p["number"], "head": p["head"]["ref"], "base": p["base"]["ref"], "url": p["html_url"],
                 "issue": int(p["head"]["ref"].rsplit("-", 1)[1]), "description": p.get("body") or ""}
                for p in prs if re.fullmatch(r"agent/issue-\d+", p["head"]["ref"])
                and (p["head"].get("repo") or {}).get("full_name") == self.repo]   # never act on forks

    def change_comments(self, number: int) -> List[Dict]:
        talk = http("GET", self._u(f"/issues/{number}/comments", per_page=100), self.h)
        review = http("GET", self._u(f"/pulls/{number}/comments", per_page=100), self.h)
        out = [{"id": c["id"], "author": (c.get("user") or {}).get("login", ""), "body": c.get("body") or "",
                "created": c.get("created_at", ""), "path": c.get("path")} for c in talk + review]
        return sorted(out, key=lambda c: c["created"])

    def comment_change(self, number: int, body: str) -> None:
        http("POST", self._u(f"/issues/{number}/comments"), self.h, {"body": body})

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
    return (f"Resolves #{issue['number']} (opened by the board agent: Claude Code on Amazon Ergo 1.0, AgentCore Runtime).\n\n"
            f"### Agent summary\n{result.get('summary') or '(none)'}\n\n"
            f"### Verify (re-run by the harness after the session)\n| command | result | time |\n|---|---|---|\n{rows or '| (none) | | |'}\n{tails}"
            + (f"\n### Reverted (outside this issue's scope)\n{reverted}\n" if reverted else "")
            + (f"\n### Refused tool calls\n{denied}\n" if denied else "")
            + f"\nUse case `{result.get('usecase')}`"
            + (f", `{result.get('param')}`" if result.get("param") else "")
            + f". Run: {run_url}\n\n🤖 Generated by the board agent. Review before merging.\n")


def new_job_id(n: int, kind: str = "") -> str:
    return f"{n}{kind}-{env('CI_PIPELINE_ID') or env('GITHUB_RUN_ID') or 'local'}-{uuid.uuid4().hex[:8]}"


def dispatch(aws, job_id: str, ref: str, job: Dict) -> Dict:
    """Snapshot ``ref`` + ``job`` to S3, invoke the runtime, wait for and return result.json."""
    prefix = f"agent-jobs/{job_id}"
    with tempfile.TemporaryDirectory() as tmp:
        tarball = os.path.join(tmp, "repo.tar.gz")
        git("archive", "--format=tar.gz", "-o", tarball, ref)
        jpath = os.path.join(tmp, "job.json")
        json.dump(job, open(jpath, "w"))
        aws.upload(tarball, f"{prefix}/input/repo.tar.gz")
        aws.upload(jpath, f"{prefix}/input/job.json")
    reply = aws.invoke({"job_id": job_id, "bucket": env("AGENT_JOBS_BUCKET"), "prefix": prefix,
                        "runtime_arn": env("AGENT_RUNTIME_ARN")}, session=f"board-{job_id}-{uuid.uuid4().hex}")
    log(f"{job_id}: runtime replied {reply}")
    if reply.get("status") not in ("accepted", "already_running"):
        raise RuntimeError(f"runtime refused the job: {reply}")
    result = aws.wait_result(f"{prefix}/output/result.json", int(env("AGENT_WAIT_MINUTES", "80")))
    log(f"{job_id}: result {result.get('status')}, files={result.get('files')}")
    return result


def apply_result(aws, job_id: str, start_ref: str, branch: str, message: str, scm, *, force: bool) -> None:
    """Apply the job's patch on top of ``start_ref``, commit as the agent, push to ``branch``."""
    with tempfile.TemporaryDirectory() as tmp:
        patch = os.path.join(tmp, "result.patch")
        aws.download(f"agent-jobs/{job_id}/output/result.patch", patch)
        git("checkout", "-q", "-B", branch, start_ref)
        git("apply", "--index", "--binary", patch)
    git("-c", "user.name=Board Agent (Ergo)", "-c", "user.email=board-agent@noreply.invalid",
        "commit", "-q", "-m", f"{message}\n\nGenerated by the board agent (Claude Code on Amazon Ergo 1.0), job {job_id}.")
    args = ["push", "--quiet"] + (["--force"] if force else []) + [scm.push_url(), f"HEAD:refs/heads/{branch}"]
    git(*args, secret=scm.token)


def no_change_reason(result: Dict) -> str:
    status = result.get("status")
    reason = result.get("error") or ("the agent made no change" if status == "no_changes" else status)
    return f"{reason}\n\nAgent summary:\n{result.get('summary') or '(none)'}"


def run_issue(scm, issue: Dict, aws) -> str:
    n = issue["number"]
    base = base_branch(scm, issue)
    job_id = new_job_id(n)
    scm.relabel(n, [RUNNING], [FAILED])
    scm.comment(n, f"🤖 Picked up by the board agent (job `{job_id}`, base `{base}`). Run: {scm.run_url()}")
    head = f"agent/issue-{n}"
    try:
        git("fetch", "--quiet", "origin", f"+refs/heads/{base}:refs/remotes/origin/{base}")
        job = {"mode": "issue", "issue_iid": n, "title": issue["title"], "body": issue["body"],
               "labels": issue["labels"], "web_url": issue["url"], "base_branch": base, "platform": scm.platform}
        result = dispatch(aws, job_id, f"origin/{base}", job)
        status = result.get("status")
        if status not in ("changes", "changes_unverified"):
            raise RuntimeError(no_change_reason(result))
        title = f"Resolve #{n}: {issue['title']}"[:250]
        apply_result(aws, job_id, f"origin/{base}", head, title, scm, force=True)
        link = scm.open_change(head, base, title, mr_body(issue, result, scm.run_url()),
                               draft=status != "changes")
        note = "" if status == "changes" else " Some verify commands failed, so it's a draft. See its description."
        scm.comment(n, f"🤖 Opened {scm.change_word} {link}.{note} "
                       f"To ask for changes, comment `{FIX_COMMANDS[0]} <what to change>` on it.")
        scm.relabel(n, [REVIEW], [RUNNING, TRIGGER])
        return link
    except Exception as exc:
        scm.comment(n, f"🤖 The board agent stopped on job `{job_id}`:\n\n```\n{str(exc)[:3000]}\n```\n"
                       f"Move the issue back to **{TRIGGER}** to retry. Run: {scm.run_url()}")
        scm.relabel(n, [FAILED], [RUNNING, TRIGGER])
        raise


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
        try:
            author = scm.get(change["issue"])["author"].lower()
        except Exception as exc:  # noqa: BLE001 - issue deleted or moved
            log(f"{scm.change_word} {change['number']}: can't read issue #{change['issue']} ({exc}); skipping")
            continue
        allowed = {author} | extra
        for c in comments:
            ask = fix_request(c["body"])
            if ask is None or str(c["id"]) in handled:
                continue
            if c["author"].lower() not in allowed:
                scm.comment_change(change["number"], f"🤖 `/fix` from @{c['author']} ignored: only the issue author "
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


def run_fix(scm, fix: Dict, aws) -> str:
    n, number, head, c = fix["issue"], fix["number"], fix["head"], fix["comment"]
    job_id = new_job_id(n, "fix")
    scm.comment_change(number, f"🤖 Working on this `/fix` (job `{job_id}`). Run: {scm.run_url()} "
                               f"<!-- {FIX_MARK}{c['id']} -->")
    try:
        issue = scm.get(n)
        git("fetch", "--quiet", "origin", f"+refs/heads/{head}:refs/remotes/origin/{head}")
        thread = [x for x in scm.change_comments(number)
                  if x["id"] != c["id"] and FIX_MARK not in x["body"] and not x["body"].startswith("🤖")][-20:]
        job = {"mode": "fix", "issue_iid": n, "title": issue["title"], "body": issue["body"],
               "labels": issue["labels"], "web_url": fix["url"], "base_branch": fix["base"],
               "platform": scm.platform, "fix_request": fix["ask"], "fix_author": c["author"],
               "change_description": fix.get("description", "")[:6000],
               "review_comments": [{"author": x["author"], "body": x["body"][:2000], "path": x.get("path")}
                                   for x in thread]}
        result = dispatch(aws, job_id, f"origin/{head}", job)
        status = result.get("status")
        if status not in ("changes", "changes_unverified"):
            raise RuntimeError(no_change_reason(result))
        apply_result(aws, job_id, f"origin/{head}", head, f"Address /fix on #{n}: {fix['ask'][:150]}", scm, force=False)
        scm.comment_change(number, "🤖 Pushed a new commit for this `/fix`.\n\n" + fix_body(result, fix["ask"], scm.run_url()))
        return fix["url"]
    except Exception as exc:
        scm.comment_change(number, f"🤖 The board agent stopped on `/fix` job `{job_id}`:\n\n```\n{str(exc)[:3000]}\n```\n"
                                   f"Comment `/fix ...` again to retry. Run: {scm.run_url()}")
        raise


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

    def upload(self, local: str, key: str) -> None:
        self.s3.upload_file(local, self.bucket, key)

    def download(self, key: str, local: str) -> None:
        self.s3.download_file(self.bucket, key, local)

    def invoke(self, payload: Dict, session: str) -> Dict:
        resp = self.ac.invoke_agent_runtime(agentRuntimeArn=self.arn, runtimeSessionId=session[:100],
                                            payload=json.dumps(payload).encode(),
                                            contentType="application/json", accept="application/json")
        body = resp["response"].read() if hasattr(resp.get("response"), "read") else resp.get("response", b"")
        try:
            return json.loads(body or b"{}")
        except ValueError:
            return {"status": "unparsed", "raw": body[:300].decode(errors="replace")}

    def wait_result(self, key: str, minutes: int) -> Dict:
        deadline = time.time() + minutes * 60
        while time.time() < deadline:
            try:
                obj = self.s3.get_object(Bucket=self.bucket, Key=key)
                return json.loads(obj["Body"].read())
            except self.s3.exceptions.NoSuchKey:
                time.sleep(20)
        raise RuntimeError(f"no result after {minutes} min (s3://{self.bucket}/{key}); "
                           "check the runtime's CloudWatch logs")


def main() -> int:
    scm = provider()
    scm.ensure_labels()
    limit = int(env("AGENT_MAX_JOBS", "1"))
    if env("ISSUE_NUMBER"):
        issues = [i for i in [scm.get(int(env("ISSUE_NUMBER")))] if RUNNING not in i["labels"]]
    else:
        issues = scm.candidates()[:limit]
    fixes = [] if env("ISSUE_NUMBER") else pending_fixes(scm)[: max(0, limit - len(issues))]
    if not issues and not fixes:
        log(f"no issue in {TRIGGER!r} and no /fix comment waiting for the agent")
        return 0
    aws = Aws()
    failed = 0
    for issue in issues:
        log(f"starting #{issue['number']}: {issue['title']}")
        try:
            log(f"#{issue['number']}: {run_issue(scm, issue, aws)}")
        except Exception as exc:  # noqa: BLE001 - reported on the issue already
            failed += 1
            log(f"#{issue['number']} failed: {str(exc)[:500]}")
    for fix in fixes:
        log(f"starting /fix on {scm.change_word} {fix['number']} (issue #{fix['issue']}): {fix['ask'][:100]}")
        try:
            log(f"/fix {fix['number']}: {run_fix(scm, fix, aws)}")
        except Exception as exc:  # noqa: BLE001 - reported on the MR/PR already
            failed += 1
            log(f"/fix {fix['number']} failed: {str(exc)[:500]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
