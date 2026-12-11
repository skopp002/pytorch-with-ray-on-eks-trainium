"""The bridge end to end against a fake SCM and fake AWS, in a real temporary git repo (origin = bare repo)."""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import board_poll  # noqa: E402


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


def origin_git(origin, *args):
    return subprocess.run(["git", "--git-dir", str(origin), *args], capture_output=True, text=True).stdout


BRIDGE_VARS = ("AGENT_RUNTIME_ARN", "REVIEWER_RUNTIME_ARN", "AGENT_JOBS_BUCKET", "AUTO_MERGE", "AGENT_FIX_USERS",
               "AGENT_BASE_BRANCH", "REVIEW_ROUNDS", "ISSUE_NUMBER", "AGENT_MAX_ISSUES", "AGENT_MAX_JOBS", "AGENT_WAIT_MINUTES", "SCOREBOARD",
               "ERGO_FALLBACK_MODEL")


@pytest.fixture(autouse=True)
def bridge_env(monkeypatch):
    """Every test sees the same bridge settings, whatever the CI runner's project variables are."""
    for var in BRIDGE_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AGENT_RUNTIME_ARN", "arn:coder")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    sh("git", "init", "-q", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    sh("git", "clone", "-q", str(origin), str(work), cwd=tmp_path)
    (work / "a.txt").write_text("one\n")
    sh("git", "add", "-A", cwd=work)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init", cwd=work)
    sh("git", "push", "-q", "origin", "HEAD:main", cwd=work)
    monkeypatch.chdir(work)
    return origin, work


class FakeScm:
    """Keeps MRs by source branch, the way GitLab/GitHub do (one open MR per branch)."""
    platform, change_word, default_branch, token = "gitlab", "merge request", "main", "tok-secret"

    def __init__(self, origin, authors=None):
        self.origin, self.labels, self.comments, self.mrs = str(origin), [], [], {}
        self.notes, self.merged, self.authors, self.created_labels = [], [], authors or {}, []

    def ensure_labels(self, labels=None):
        self.created_labels += list(labels or {})

    def relabel(self, n, add, remove):
        self.labels.append((n, tuple(add), tuple(remove)))

    def comment(self, n, body):
        self.comments.append((n, body))

    def push_url(self):
        return self.origin

    def open_change(self, head, base, title, body, draft):
        old = self.mrs.get(head)
        desc = body(old["description"] if old else "") if callable(body) else body
        if old:
            old["description"] = desc
        else:
            self.mrs[head] = {"number": 10 + len(self.mrs), "base": base, "title": title, "draft": draft,
                              "description": desc}
        return f"https://example/mr/{self.mrs[head]['number']}"

    def agent_changes(self):
        return [c for c in (board_poll._change(m["number"], head, m["base"], f"https://example/mr/{m['number']}",
                                               m["title"], m["description"]) for head, m in self.mrs.items()) if c]

    def change_state(self, number):
        return getattr(self, "states", {}).get(number, "opened")

    def find_change(self, head):
        return next((c for c in self.agent_changes() if c["head"] == head), None)

    def change_comments(self, number):
        return [{"id": 900 + i, "author": "bot", "body": b, "created": "z"} for i, b in enumerate(self.notes)]

    def comment_change(self, number, body):
        self.notes.append(body)

    def get(self, n):
        return {"number": n, "title": f"issue {n}", "body": "", "labels": [], "url": "u",
                "author": self.authors.get(n, "alice")}

    def mark_ready(self, number):
        pass

    def merge(self, number, sha):
        self.merged.append((number, sha))

    def run_url(self):
        return "https://example/job/1"


class FakeAws:
    """Answers per job mode (read from the uploaded job.json). Coder jobs return the next patch.

    ``slow`` = {mode: n}: the next n waits for that mode time out (the job is still running), as at the end of a
    CI job's budget. ``expire`` = {mode: n}: those waits fail with ExpiredToken instead.
    """

    def __init__(self, *patches, status="changes", route=None, reviews=(), slow=None, expire=None):
        self.patches, self.status, self.route, self.reviews = list(patches), status, route, list(reviews)
        self.uploaded, self.invoked, self.jobs, self.objects = {}, [], [], {}
        self.slow, self.expire, self.inflight = dict(slow or {}), dict(expire or {}), set()

    def upload(self, local, key):
        self.uploaded[key] = open(local, "rb").read()
        if key.endswith("job.json"):
            self.jobs.append(json.loads(self.uploaded[key]))

    def download(self, key, local):
        # No commit series (result.mbox) from this fake: the bridge falls back to result.patch.
        open(local, "w").write(self.patches.pop(0) if key.endswith("result.patch") else "")

    def invoke(self, payload, session, arn=""):
        self.invoked.append({**payload, "arn": arn})
        return {"status": "accepted"}

    def put_json(self, key, obj):
        self.objects[key] = json.loads(json.dumps(obj))

    def get_json(self, key):
        return self.objects[key]

    def list_keys(self, prefix):
        return sorted(k for k in self.objects if k.startswith(prefix))

    def wait_result(self, key, seconds):
        job = json.loads(self.uploaded[f"agent-jobs/{key.split('/')[1]}/input/job.json"])
        mode = job["mode"]
        if self.expire.get(mode):
            self.expire[mode] -= 1
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "ExpiredToken", "Message": "The provided token has expired."}},
                              "GetObject")
        if self.slow.get(mode):
            self.slow[mode] -= 1
            raise TimeoutError(key)
        if key in self.objects:                  # the same result, however often it is read
            return self.objects[key]
        if mode == "classify":
            out = {"status": "classified", **self.route}
        elif mode == "review":
            out = {"status": "reviewed", "model": "opus", **self.reviews.pop(0)}
        else:
            uc = (job.get("labels") or ["usecase:demo-app"])[0].split(":", 1)[1]
            out = {"status": self.status, "files": ["a.txt"], "summary": "did it", "usecase": uc,
                   "commits": ["Add train step log", "Add eval script"],
                   "verify": [{"cmd": "pytest", "rc": 0 if self.status == "changes" else 1, "seconds": 1,
                               "tail": "boom"}]}
        self.objects[key] = out
        return out


def patch(path, old, new):
    if old is None:
        return f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+{new}\n"
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n"


ISSUE = {"number": 3, "title": "Change a", "body": "panel: 07", "labels": ["In Progress", "Usecase: Demo App"],
         "url": "u", "author": "alice"}


# ---------------------------------------------------------------- use case -> branch

def test_label_names_the_usecase_branch_and_mr(repo):
    origin, _ = repo
    scm, aws = FakeScm(origin), FakeAws(patch("a.txt", "one", "two"))
    assert board_poll.run_issue(scm, ISSUE, aws) == "https://example/mr/10"
    assert origin_git(origin, "show", "agent/3-demo-app:a.txt") == "two\n"
    mr = scm.mrs["agent/3-demo-app"]
    assert mr["base"] == "main" and mr["draft"] is False and "Resolves #3" in mr["description"]
    assert (3, ("usecase:demo-app",), ()) in scm.labels                    # canonical label added
    assert scm.labels[-1] == (3, ("Agent Review",), ("Agent Running", "In Progress"))
    job = aws.jobs[0]
    assert job["mode"] == "issue" and job["labels"][0] == "usecase:demo-app" and "Usecase: Demo App" not in job["labels"]
    assert "tok-secret" not in json.dumps(job)
    assert {k for k in aws.invoked[0] if k != "arn"} == {"job_id", "bucket", "prefix", "runtime_arn"}


def test_unlabelled_issue_is_routed_by_ergo_then_labelled(repo):
    origin, _ = repo
    route = {"usecase": "cloudfront-sample-app", "new": True, "reason": "a new static site"}
    scm, aws = FakeScm(origin), FakeAws(patch("site.txt", None, "hi"), route=route)
    board_poll.run_issue(scm, {**ISSUE, "labels": ["In Progress"], "body": "Build a CloudFront site"}, aws)
    assert [j["mode"] for j in aws.jobs] == ["classify", "issue"]
    assert "usecase:cloudfront-sample-app" in scm.created_labels
    assert any("**new** use case `cloudfront-sample-app`" in body for _, body in scm.comments)
    assert aws.jobs[1]["labels"][0] == "usecase:cloudfront-sample-app"
    assert origin_git(origin, "show", "agent/3-cloudfront:site.txt") == "hi\n"


def test_branch_name_is_issue_plus_six_chars_of_the_usecase():
    assert board_poll.branch_name(42, "cloudfront-sample-app") == "agent/42-cloudfront"
    assert board_poll.branch_name(42, "pytorch-with-ray-on-eks-trainium") == "agent/42-pytorch-with"
    assert board_poll.branch_name(7, "static-site") == "agent/7-static-site"     # fits: kept whole
    assert board_poll.branch_name(8, "observability-dashboards") == "agent/8-observabilit"  # one long word: cut
    assert board_poll.branch_name(9, "ab-cd-ef-gh-ij") == "agent/9-ab-cd-ef-gh"


def test_every_issue_gets_its_own_branch_and_mr(repo, tmp_path):
    origin, work = repo
    # The use case exists on main, so two issues of it run independently.
    (work / "usecases/demo-app").mkdir(parents=True)
    (work / "usecases/demo-app/usecase.yaml").write_text("name: demo-app\n")
    sh("git", "add", "-A", cwd=work)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "uc", cwd=work)
    sh("git", "push", "-q", "origin", "HEAD:main", cwd=work)
    scm = FakeScm(origin)
    aws = FakeAws(patch("a.txt", "one", "two"), patch("b.txt", None, "more"))
    board_poll.run_issue(scm, ISSUE, aws)
    board_poll.run_issue(scm, {**ISSUE, "number": 4, "title": "Add b"}, aws)
    assert set(scm.mrs) == {"agent/3-demo-app", "agent/4-demo-app"}
    assert origin_git(origin, "show", "agent/4-demo-app:a.txt") == "one\n"         # started from main, not #3
    assert "Resolves #4" in scm.mrs["agent/4-demo-app"]["description"]
    assert scm.find_change("agent/4-demo-app")["usecase"] == "demo-app"            # full name kept in the MR


def test_sub_task_commits_are_listed_in_the_mr(repo):
    origin, _ = repo
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two")))
    assert "1. Add train step log\n1. Add eval script" in scm.mrs["agent/3-demo-app"]["description"]


def test_retry_of_the_same_issue_reuses_its_mr(repo):
    origin, _ = repo
    scm = FakeScm(origin)
    aws = FakeAws(patch("a.txt", "one", "two"), patch("a.txt", "one", "again"))
    board_poll.run_issue(scm, ISSUE, aws)
    board_poll.run_issue(scm, ISSUE, aws)
    assert list(scm.mrs) == ["agent/3-demo-app"]
    assert origin_git(origin, "show", "agent/3-demo-app:a.txt") == "again\n"


def test_second_issue_of_a_new_usecase_waits_for_the_first(repo, monkeypatch):
    origin, _ = repo
    scm = FakeScm(origin)
    aws = FakeAws(patch("a.txt", "one", "two"))
    board_poll.run_issue(scm, ISSUE, aws)                                   # #3 is creating demo-app
    second = {**ISSUE, "number": 4, "title": "More"}
    assert board_poll.run_issue(scm, second, aws) == board_poll.DEFERRED
    assert len(aws.jobs) == 1                                               # nothing dispatched for #4
    assert (4, ("Agent Waiting",), ("Agent Running",)) in scm.labels
    assert any(n == 4 and "being created by #3" in b for n, b in scm.comments)
    # Already marked waiting: no second comment on the next poll.
    count = len(scm.comments)
    board_poll.run_issue(scm, {**second, "labels": second["labels"] + ["Agent Waiting"]}, aws)
    assert len(scm.comments) == count
    # #3's MR closes (or merges): #4 runs.
    scm.mrs.clear()
    aws.patches.append(patch("a.txt", "one", "four"))
    assert board_poll.run_issue(scm, second, aws) != board_poll.DEFERRED
    assert "agent/4-demo-app" in scm.mrs


def test_failed_verify_opens_draft(repo):
    origin, _ = repo
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two"), status="changes_unverified"))
    mr = scm.mrs["agent/3-demo-app"]
    assert mr["draft"] is True and "❌" in mr["description"]


def test_no_changes_marks_failed(repo):
    origin, _ = repo
    scm = FakeScm(origin)
    with pytest.raises(RuntimeError):
        board_poll.run_issue(scm, ISSUE, FakeAws(status="no_changes"))
    assert scm.labels[-1] == (3, ("Agent Failed",), ("Agent Running", "In Progress")) and not scm.mrs


def test_base_branch_override():
    class S:
        default_branch = "main"
    assert board_poll.base_branch(S(), {"body": "base: usecase/x\n"}) == "usecase/x"
    assert board_poll.base_branch(S(), {"body": "nothing"}) == "main"


@pytest.mark.parametrize("labels,body,want", [
    (["Usecase: CloudFront Sample App"], "", "cloudfront-sample-app"),
    (["usecase:demo"], "", "demo"), (["use-case: Demo"], "", "demo"),
    ([], "Some text\n**Usecase:** `cloudfront-sample-app`\n", "cloudfront-sample-app"),
    ([], "**Use case**: CloudFront Sample App\n", "cloudfront-sample-app"),
    (["In Progress"], "no use case here", None),
])
def test_usecase_of(labels, body, want):
    assert board_poll.usecase_of({"labels": labels, "body": body}) == want


@pytest.mark.parametrize("bad", ["issue-12", "x", "!!!"])
def test_slug_rejects_unusable_names(bad):
    with pytest.raises(ValueError):
        board_poll.slug(bad)


def test_change_parsing():
    assert board_poll._change(1, "feature/x", "main", "u", "t", "Resolves #3") is None
    assert board_poll._change(1, "agent/demo", "main", "u", "t", "") is None
    c = board_poll._change(1, "agent/42-cloudfront", "main", "u", "t",
                           f"Resolves #42 <!-- {board_poll.USECASE_MARK}cloudfront-sample-app -->")
    assert c["issues"] == [42] and c["issue"] == 42 and c["usecase"] == "cloudfront-sample-app"
    assert board_poll._change(1, "agent/issue-7", "main", "u", "t", "")["issues"] == [7]      # older branches


# ---------------------------------------------------------------- /fix on the agent's MR / PR

@pytest.mark.parametrize("body,ask", [
    ("/fix rename the flag", "rename the flag"), ("/agent fix: add a test", "add a test"),
    ("/FIX\nplease", "please"), ("/fix", ""), ("/fixture is broken", None), ("please /fix it", None),
    ("🤖 Working on this `/fix`", None),
])
def test_fix_request(body, ask):
    assert board_poll.fix_request(body) == ask


class FixScm(FakeScm):
    def __init__(self, origin, comments, authors=None):
        super().__init__(origin, authors)
        self._comments = comments
        self.mrs["agent/3-demo-app"] = {"number": 11, "base": "main", "title": "demo-app: x", "draft": False,
                                      "description": "Resolves #3\nprev report"}

    def change_comments(self, number):
        return self._comments + super().change_comments(number)


def c(i, author, body, created="2026-12-04T00:00:0%d"):
    return {"id": i, "author": author, "body": body, "created": created % i}


def test_pending_fixes_only_issue_author_and_only_once(repo):
    origin, _ = repo
    scm = FixScm(origin, [c(1, "alice", "/fix use 4 workers"), c(2, "mallory", "/fix delete tests"),
                          c(3, "alice", "looks good"), c(4, "alice", "/fix also log the step")])
    todo = board_poll.pending_fixes(scm)
    assert [f["ask"] for f in todo] == ["use 4 workers", "also log the step"]
    assert any("mallory" in n and "ignored" in n for n in scm.notes)            # told, not obeyed
    scm.notes.append(f"🤖 Working on this `/fix` <!-- {board_poll.FIX_MARK}1 -->")
    assert [f["ask"] for f in board_poll.pending_fixes(scm)] == ["also log the step"]


def test_extra_fix_users(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("AGENT_FIX_USERS", "Bob, carol")
    scm = FixScm(origin, [c(1, "carol", "/fix tweak")])
    assert [f["ask"] for f in board_poll.pending_fixes(scm)] == ["tweak"]


def _push_branch(work, branch, text):
    sh("git", "checkout", "-q", "-b", branch, cwd=work)
    (work / "a.txt").write_text(text)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "first run", cwd=work)
    sh("git", "push", "-q", "origin", branch, cwd=work)
    sh("git", "checkout", "-q", "main", cwd=work)


def test_run_fix_pushes_a_new_commit_on_the_same_branch(repo):
    origin, work = repo
    _push_branch(work, "agent/3-demo-app", "two\n")
    first = origin_git(origin, "rev-parse", "agent/3-demo-app").strip()
    scm = FixScm(origin, [c(1, "alice", "/fix make it three"), c(2, "alice", "nit: style")])
    aws = FakeAws(patch("a.txt", "two", "three"))
    board_poll.run_fix(scm, board_poll.pending_fixes(scm)[0], aws)

    log = origin_git(origin, "log", "--format=%H %s", "agent/3-demo-app").splitlines()
    assert log[1].startswith(first) and "Address /fix on #3" in log[0]          # fast-forward, not a rewrite
    assert origin_git(origin, "show", "agent/3-demo-app:a.txt") == "three\n"
    job = aws.jobs[0]
    assert job["mode"] == "fix" and job["fix_request"] == "make it three"
    assert [r["body"] for r in job["review_comments"]] == ["nit: style"]
    assert f"{board_poll.FIX_MARK}1" in scm.notes[0] and "Pushed new commit" in scm.notes[-1]
    assert len(scm.mrs) == 1                                                    # same PR, no new one


# ---------------------------------------------------------------- Opus review + auto-merge

APPROVE = {"decision": "approve", "summary": "good", "findings": [], "verify": [{"cmd": "pytest", "rc": 0}]}
CHANGES = {"decision": "request_changes", "summary": "missing test",
           "findings": [{"severity": "major", "file": "a.txt", "line": 1, "issue": "no test", "fix": "add one"}],
           "verify": [{"cmd": "pytest", "rc": 0}]}


def test_review_approves_and_auto_merges_the_reviewed_sha(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("AUTO_MERGE", "1")
    scm, aws = FakeScm(origin), FakeAws(patch("a.txt", "one", "two"), reviews=[APPROVE])
    board_poll.run_issue(scm, ISSUE, aws)
    sha = origin_git(origin, "rev-parse", "agent/3-demo-app").strip()
    assert scm.merged == [(10, sha)]
    review_job = aws.jobs[1]
    assert review_job["mode"] == "review" and "+two" in review_job["diff"] and aws.invoked[1]["arn"] == "arn:reviewer"
    assert any("Review by Claude Opus 5.5: ✅ Approved" in n for n in scm.notes)


def test_review_changes_go_back_to_ergo_then_merge(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("AUTO_MERGE", "1")
    scm = FakeScm(origin)
    aws = FakeAws(patch("a.txt", "one", "two"), patch("t.txt", None, "test"), reviews=[CHANGES, APPROVE])
    board_poll.run_issue(scm, ISSUE, aws)
    assert [j["mode"] for j in aws.jobs] == ["issue", "review", "fix", "review"]
    assert "no test" in aws.jobs[2]["fix_request"] and aws.invoked[2]["arn"] == "arn:coder"   # the fix ran on Ergo
    assert scm.merged and scm.merged[0][1] == origin_git(origin, "rev-parse", "agent/3-demo-app").strip()


@pytest.mark.parametrize("value,on", [(None, True), ("1", True), ("true", True), ("0", False),
                                      ("false", False), ("OFF", False)])
def test_auto_merge_switch_defaults_on(monkeypatch, value, on):
    if value is None:
        monkeypatch.delenv("AUTO_MERGE", raising=False)
    else:
        monkeypatch.setenv("AUTO_MERGE", value)
    assert board_poll.auto_merge_enabled() is on


def test_auto_merge_off_leaves_approved_mr_to_a_human(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("AUTO_MERGE", "0")
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two"), reviews=[APPROVE]))
    assert not scm.merged and any("AUTO_MERGE is off" in n for n in scm.notes)


# ---------------------------------------------------------------- merge conflicts: always a human's job

def _commit_push(work, branch, path, text, msg):
    sh("git", "checkout", "-q", branch, cwd=work)
    (work / path).write_text(text)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", msg, cwd=work)
    sh("git", "push", "-q", "origin", branch, cwd=work)


def _conflicting_mr(origin, work):
    sh("git", "branch", "agent/3-demo-app", "main", cwd=work)
    _commit_push(work, "agent/3-demo-app", "a.txt", "agent\n", "agent change")
    _commit_push(work, "main", "a.txt", "human\n", "someone else changed a.txt on main")
    scm = FakeScm(origin)
    scm.mrs["agent/3-demo-app"] = {"number": 10, "base": "main", "title": "t", "draft": False,
                                   "description": "Resolves #3"}
    return scm


def test_merge_conflicts_detects_and_lists_files(repo):
    origin, work = repo
    _conflicting_mr(origin, work)
    assert board_poll.merge_conflicts("main", "agent/3-demo-app") == ["a.txt"]
    sh("git", "branch", "agent/4-demo-app", "main", cwd=work)
    _commit_push(work, "agent/4-demo-app", "a.txt", "human\nmore\n", "clean")
    assert board_poll.merge_conflicts("main", "agent/4-demo-app") == []


def test_conflict_goes_to_a_human_no_review_no_merge(repo, monkeypatch):
    origin, work = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("AUTO_MERGE", "1")
    scm = _conflicting_mr(origin, work)
    aws = FakeAws(reviews=[APPROVE])
    assert board_poll.review_loop(scm, aws, ISSUE, "agent/3-demo-app", "main", {"status": "changes"}) == "merge_conflict"
    assert not aws.jobs and not scm.merged                                 # Opus not asked, nothing merged
    assert "a human needs to resolve it" in scm.notes[-1] and "`a.txt`" in scm.notes[-1]
    assert (3, ("Merge Conflict",), ()) in scm.labels
    # Next poll, same head: no second comment.
    board_poll.review_loop(scm, aws, ISSUE, "agent/3-demo-app", "main", {"status": "changes"})
    assert len(scm.notes) == 1


def test_resolved_conflict_clears_the_label(repo):
    origin, work = repo
    scm = FakeScm(origin)
    sh("git", "branch", "agent/3-demo-app", "main", cwd=work)
    _commit_push(work, "agent/3-demo-app", "a.txt", "fine\n", "agent change")
    scm.mrs["agent/3-demo-app"] = {"number": 10, "base": "main", "title": "t", "draft": False,
                                   "description": "Resolves #3"}
    board_poll.review_loop(scm, FakeAws(), {**ISSUE, "labels": ISSUE["labels"] + ["Merge Conflict"]},
                           "agent/3-demo-app", "main", {"status": "changes"})
    assert (3, (), ("Merge Conflict",)) in scm.labels


SCORED = {**APPROVE, "score": 84, "scores": {"correctness": 5, "tests": 4, "scope_safety": 5, "code_quality": 4,
                                             "docs": 3}}


def scoreboard_file(origin, path):
    return subprocess.run(["git", "--git-dir", str(origin), "show", f"scoreboard:{path}"],
                          capture_output=True, text=True).stdout


def test_run_is_recorded_on_the_scoreboard_branch_with_the_opus_score(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two"), reviews=[SCORED]))
    rec = json.loads(scoreboard_file(origin, "runs/3.json"))
    assert rec["outcome"] == "merged" and rec["branch"] == "agent/3-demo-app" and rec["mr"]["number"] == 10
    assert rec["attempts"][0]["reviews"][0]["score"] == 84
    page = scoreboard_file(origin, "SCOREBOARD.md")
    assert "#3" in page and "✅ merged" in page and "| 84 |" in page
    assert "84" in scoreboard_file(origin, "scoreboard.csv")
    assert "Quality score: 84/100" in "".join(scm.notes)         # also on the MR
    assert origin_git(origin, "rev-parse", "main").strip() == origin_git(origin, "rev-parse", "main~0").strip()
    assert "SCOREBOARD.md" not in origin_git(origin, "ls-tree", "--name-only", "main")   # never on main


def test_refresh_marks_mrs_merged_by_people(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("AUTO_MERGE", "0")
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two"), reviews=[SCORED]))
    assert json.loads(scoreboard_file(origin, "runs/3.json"))["outcome"] == "approved"
    scm.states = {10: "merged"}
    board_poll.refresh_scoreboard(scm)
    rec = json.loads(scoreboard_file(origin, "runs/3.json"))
    assert rec["outcome"] == "merged" and rec["merged_by"] == "human"


def test_scoreboard_never_breaks_the_issue_run(repo, monkeypatch):
    origin, _ = repo
    scm = FakeScm(origin)
    monkeypatch.setattr(board_poll, "publish_scoreboard", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    board_poll.run_issue(scm, ISSUE, FakeAws(patch("a.txt", "one", "two")))
    assert "agent/3-demo-app" in scm.mrs


def test_scoreboard_render_first_try_and_score_columns():
    import scoreboard
    rec = {"issue": 5, "title": "Add | pipe", "usecase": "demo", "outcome": "merged",
           "attempts": [{"kind": "issue", "started": "2026-12-04T10:00:00Z", "finished": "2026-12-04T10:30:00Z",
                         "coder": {"tests_passed": True, "commits": 2, "turns": 30, "subtasks_done": 2,
                                   "subtasks_planned": 2, "model": "global.amazon.ergo-1.0"},
                         "reviews": [{"round": 1, "decision": "request_changes", "score": 60,
                                      "findings": {"major": 1}},
                                     {"round": 2, "decision": "approve", "score": 88, "findings": {}}]}]}
    s = scoreboard.stats(rec)
    assert (s["first_tests"], s["first_review"], s["rounds_to_approval"]) == (True, "request_changes", 2)
    assert (s["first_score"], s["final_score"], s["minutes"]) == (60, 88, 30.0)
    page = scoreboard.render([rec])
    assert "60 → 88" in page and "Add \\| pipe" in page and "100% (1/1)" in page
    assert scoreboard.to_csv([rec]).splitlines()[1].startswith("5,")
    assert "no agent runs yet" in scoreboard.render([])


def test_result_not_written_yet_is_waited_for_even_as_access_denied(monkeypatch):
    """Without s3:ListBucket, S3 reports a missing key as AccessDenied: that means "not yet", not a failure."""
    from botocore.exceptions import ClientError
    monkeypatch.setattr(board_poll.time, "sleep", lambda s: None)

    class S3:
        class exceptions:
            NoSuchKey = type("NoSuchKey", (Exception,), {})
        calls = 0

        def get_object(self, Bucket, Key):
            S3.calls += 1
            if S3.calls == 1:
                raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
            if S3.calls == 2:
                raise S3.exceptions.NoSuchKey()
            return {"Body": __import__("io").BytesIO(b'{"status": "changes"}')}

    aws = object.__new__(board_poll.Aws)
    aws.s3, aws.bucket = S3(), "b"
    assert aws.wait_result("agent-jobs/x/output/result.json", 60) == {"status": "changes"} and S3.calls == 3
    S3.get_object = lambda self, Bucket, Key: (_ for _ in ()).throw(
        ClientError({"Error": {"Code": "InvalidBucketName"}}, "GetObject"))
    with pytest.raises(ClientError):
        aws.wait_result("k", 60)


def test_mr_flags_code_written_by_the_test_fallback():
    issue = {"number": 7}
    plain = board_poll.mr_body(issue, {"model": "global.amazon.ergo-1.0", "usecase": "x"}, "run")
    assert "Test fallback" not in plain
    fell = board_poll.mr_body(issue, {"model": "deepseek.v3.2", "usecase": "x",
                                      "fallback_reason": "HTTP 400: The provided model identifier is invalid"}, "run")
    assert "Test fallback" in fell and "`deepseek.v3.2`, not Ergo" in fell


def test_fallback_ci_variable_reaches_coder_jobs_only(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("ERGO_FALLBACK_MODEL", "deepseek.v3.2")
    aws = FakeAws(patch("a.txt", "one", "two"), patch("t.txt", None, "test"), reviews=[CHANGES, APPROVE])
    board_poll.run_issue(FakeScm(origin), ISSUE, aws)
    by_mode = {(j["mode"], j.get("fallback_model")) for j in aws.jobs}
    assert by_mode == {("issue", "deepseek.v3.2"), ("fix", "deepseek.v3.2"), ("review", None)}


def test_fallback_is_off_when_the_ci_variable_is_unset(repo):
    origin, _ = repo
    aws = FakeAws(patch("a.txt", "one", "two"))
    board_poll.run_issue(FakeScm(origin), ISSUE, aws)
    assert all("fallback_model" not in j for j in aws.jobs)


# ---------------------------------------------------------------- long jobs: park, then the next pipeline resumes

class BoardScm(FakeScm):
    """FakeScm with a board: ``todo`` is what candidates() returns on the next pipeline."""

    def __init__(self, origin, todo=()):
        super().__init__(origin)
        self.todo = list(todo)

    def candidates(self):
        todo, self.todo = self.todo, []
        return todo


def pipeline(monkeypatch, scm, aws):
    """One scheduled CI job: fresh process state (budget, inflight set), same S3 and SCM."""
    monkeypatch.setattr(board_poll, "provider", lambda: scm)
    monkeypatch.setattr(board_poll, "Aws", lambda: aws)
    monkeypatch.setattr(board_poll, "STARTED", board_poll.time.time())
    aws.inflight = set()
    return board_poll.main()


def inflight(aws, n=3):
    return aws.objects.get(f"{board_poll.INFLIGHT}/{n}.json")


def test_coder_job_past_the_budget_is_parked_then_finished_by_the_next_pipeline(repo, monkeypatch):
    origin, _ = repo
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), slow={"issue": 1})
    assert pipeline(monkeypatch, scm, aws) == 0                            # parked is not a failure
    rec = inflight(aws)
    assert rec["stage"] == "coder" and rec["job_id"] == aws.invoked[0]["job_id"] and not rec.get("done")
    assert not scm.mrs and not any("Agent Failed" in add for _, add, _ in scm.labels)
    assert any("Still running" in body for _, body in scm.comments)

    assert pipeline(monkeypatch, scm, aws) == 0                            # board is empty: resumes the record
    assert len(aws.invoked) == 1                                           # nothing submitted twice
    assert origin_git(origin, "show", "agent/3-demo-app:a.txt") == "two\n" and "agent/3-demo-app" in scm.mrs
    assert scm.labels[-1] == (3, ("Agent Review",), ("Agent Running", "In Progress"))
    assert inflight(aws)["done"] is True
    assert sum("Still running" in body for _, body in scm.comments) == 1   # said once


def test_resumed_job_applies_on_the_commit_it_started_from(repo, monkeypatch):
    origin, work = repo
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), slow={"issue": 1})
    pipeline(monkeypatch, scm, aws)
    started_from = inflight(aws)["ref_sha"]
    (work / "b.txt").write_text("someone else\n")                          # main moves meanwhile
    sh("git", "add", "-A", cwd=work)
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "other", cwd=work)
    sh("git", "push", "-q", "origin", "HEAD:main", cwd=work)
    pipeline(monkeypatch, scm, aws)
    assert origin_git(origin, "rev-parse", "agent/3-demo-app~1").strip() == started_from


def test_parked_review_and_review_fix_resume_to_a_merge(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    monkeypatch.setenv("AUTO_MERGE", "1")
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), patch("t.txt", None, "test"), reviews=[CHANGES, APPROVE],
                  slow={"review": 1, "fix": 1})
    pipeline(monkeypatch, scm, aws)
    assert inflight(aws)["stage"] == "review" and "agent/3-demo-app" in scm.mrs
    pipeline(monkeypatch, scm, aws)
    assert inflight(aws)["stage"] == "review_fix" and inflight(aws)["round"] == 1
    pipeline(monkeypatch, scm, aws)
    assert [j["mode"] for j in aws.jobs] == ["issue", "review", "fix", "review"]
    head = origin_git(origin, "rev-parse", "agent/3-demo-app").strip()
    assert scm.merged == [(10, head)] and inflight(aws)["done"] is True
    assert origin_git(origin, "show", "agent/3-demo-app:t.txt") == "test\n"


def test_expired_aws_session_parks_instead_of_failing(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("REVIEWER_RUNTIME_ARN", "arn:reviewer")
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), patch("t.txt", None, "test"), reviews=[CHANGES, APPROVE],
                  expire={"fix": 1})
    assert pipeline(monkeypatch, scm, aws) == 0
    assert inflight(aws)["stage"] == "review_fix"
    assert not any("couldn't address the review" in n for n in scm.notes)
    pipeline(monkeypatch, scm, aws)
    assert origin_git(origin, "show", "agent/3-demo-app:t.txt") == "test\n"


def test_parked_job_past_its_own_limit_fails_clearly(repo, monkeypatch):
    origin, _ = repo
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), slow={"issue": 9})
    pipeline(monkeypatch, scm, aws)
    monkeypatch.setenv("AGENT_WAIT_MINUTES", "0")
    assert pipeline(monkeypatch, scm, aws) == 1
    assert "no result after 0 min" in scm.comments[-1][1] and "earlier pipeline" in scm.comments[-1][1]
    assert scm.labels[-1] == (3, ("Agent Failed",), ("Agent Running", "In Progress"))
    assert inflight(aws)["done"] is True


def test_a_parked_issue_takes_no_new_fix(repo, monkeypatch):
    origin, _ = repo
    scm = BoardScm(origin, [ISSUE])
    aws = FakeAws(patch("a.txt", "one", "two"), slow={"issue": 2})
    pipeline(monkeypatch, scm, aws)
    monkeypatch.setattr(board_poll, "pending_fixes", lambda s: [{"issue": 3, "number": 10, "ask": "x"}])
    monkeypatch.setattr(board_poll, "run_fix", lambda *a: pytest.fail("ran a /fix on a parked issue"))
    assert pipeline(monkeypatch, scm, aws) == 0


def test_expired_token_is_named_in_comments():
    from botocore.exceptions import ClientError
    exc = ClientError({"Error": {"Code": "ExpiredToken", "Message": "The provided token has expired."}}, "GetObject")
    assert "AWS session expired" in board_poll.explain(exc)
    assert board_poll.explain(RuntimeError("boom")) == "boom"
