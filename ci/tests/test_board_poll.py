"""run_issue end to end against a fake SCM and fake AWS, in a real temporary git repo."""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import board_poll  # noqa: E402


def sh(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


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
    platform, change_word, default_branch, token = "gitlab", "merge request", "main", "tok-secret"

    def __init__(self, origin):
        self.origin, self.labels, self.comments, self.changes = str(origin), [], [], []

    def relabel(self, n, add, remove):
        self.labels.append((tuple(add), tuple(remove)))

    def comment(self, n, body):
        self.comments.append(body)

    def push_url(self):
        return self.origin

    def open_change(self, head, base, title, body, draft):
        self.changes.append((head, base, title, draft, body))
        return "https://example/mr/1"

    def run_url(self):
        return "https://example/job/1"


class FakeAws:
    def __init__(self, status, patch, tmp):
        self.status, self.patch, self.tmp, self.uploaded, self.invoked = status, patch, tmp, {}, []

    def upload(self, local, key):
        self.uploaded[key] = open(local, "rb").read()

    def download(self, key, local):
        open(local, "w").write(self.patch)

    def invoke(self, payload, session):
        self.invoked.append(payload)
        return {"status": "accepted"}

    def wait_result(self, key, minutes):
        return {"status": self.status, "files": ["a.txt"], "summary": "did it",
                "verify": [{"cmd": "pytest", "rc": 0 if self.status == "changes" else 1, "seconds": 1, "tail": "boom"}],
                "usecase": "demo", "param": "07"}


PATCH = "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n+two\n"
ISSUE = {"number": 3, "title": "Change a", "body": "panel: 07", "labels": ["In Progress"], "url": "u"}


def test_success_pushes_branch_opens_change_and_moves_issue(repo, tmp_path, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("AGENT_JOBS_BUCKET", "bkt")
    scm, aws = FakeScm(origin), FakeAws("changes", PATCH, tmp_path)
    assert board_poll.run_issue(scm, ISSUE, aws) == "https://example/mr/1"
    show = subprocess.run(["git", "--git-dir", str(origin), "show", "agent/issue-3:a.txt"],
                          capture_output=True, text=True).stdout
    assert show == "two\n"
    head, base, title, draft, body = scm.changes[0]
    assert (head, base, draft) == ("agent/issue-3", "main", False) and "Resolves #3" in body
    assert scm.labels[-1] == (("Agent Review",), ("Agent Running", "In Progress"))
    job = json.loads(aws.uploaded[next(k for k in aws.uploaded if k.endswith("job.json"))])
    assert job["issue_iid"] == 3 and "tok-secret" not in json.dumps(job)
    assert set(aws.invoked[0]) == {"job_id", "bucket", "prefix", "runtime_arn"}


def test_failed_verify_opens_draft(repo, tmp_path, monkeypatch):
    origin, _ = repo
    scm = FakeScm(origin)
    board_poll.run_issue(scm, ISSUE, FakeAws("changes_unverified", PATCH, tmp_path))
    assert scm.changes[0][3] is True and "❌" in scm.changes[0][4]


def test_no_changes_marks_failed(repo, tmp_path):
    origin, _ = repo
    scm = FakeScm(origin)
    with pytest.raises(RuntimeError):
        board_poll.run_issue(scm, ISSUE, FakeAws("no_changes", "", tmp_path))
    assert scm.labels[-1] == (("Agent Failed",), ("Agent Running", "In Progress")) and not scm.changes


def test_base_branch_override():
    class S:
        default_branch = "main"
    assert board_poll.base_branch(S(), {"body": "base: usecase/x\n"}) == "usecase/x"
    assert board_poll.base_branch(S(), {"body": "nothing"}) == "main"


# ---------------------------------------------------------------- /fix on the agent's MR / PR

@pytest.mark.parametrize("body,ask", [
    ("/fix rename the flag", "rename the flag"), ("/agent fix: add a test", "add a test"),
    ("/FIX\nplease", "please"), ("/fix", ""), ("/fixture is broken", None), ("please /fix it", None),
    ("🤖 Working on this `/fix`", None),
])
def test_fix_request(body, ask):
    assert board_poll.fix_request(body) == ask


class FixScm(FakeScm):
    def __init__(self, origin, comments, issue_author="alice"):
        super().__init__(origin)
        self._comments, self.issue_author, self.change_notes = comments, issue_author, []

    def agent_changes(self):
        return [{"number": 11, "head": "agent/issue-3", "base": "main", "url": "https://example/mr/11",
                 "issue": 3, "description": "prev report"}]

    def change_comments(self, number):
        return self._comments + [{"id": 900 + i, "author": "bot", "body": b, "created": "z"}
                                 for i, b in enumerate(self.change_notes)]

    def comment_change(self, number, body):
        self.change_notes.append(body)

    def get(self, n):
        return {**ISSUE, "author": self.issue_author}


def c(i, author, body, created="2026-12-04T00:00:0%d"):
    return {"id": i, "author": author, "body": body, "created": created % i}


def test_pending_fixes_only_issue_author_and_only_once(repo):
    origin, _ = repo
    scm = FixScm(origin, [c(1, "alice", "/fix use 4 workers"), c(2, "mallory", "/fix delete tests"),
                          c(3, "alice", "looks good"), c(4, "alice", "/fix also log the step")])
    todo = board_poll.pending_fixes(scm)
    assert [f["ask"] for f in todo] == ["use 4 workers", "also log the step"]
    assert any("mallory" in n and "ignored" in n for n in scm.change_notes)        # told, not obeyed
    # Once the agent has acknowledged a comment (hidden marker), it is never picked up again.
    scm.change_notes.append(f"🤖 Working on this `/fix` <!-- {board_poll.FIX_MARK}1 -->")
    assert [f["ask"] for f in board_poll.pending_fixes(scm)] == ["also log the step"]
    assert not any(f["comment"]["author"] == "mallory" for f in board_poll.pending_fixes(scm))


def test_extra_fix_users(repo, monkeypatch):
    origin, _ = repo
    monkeypatch.setenv("AGENT_FIX_USERS", "Bob, carol")
    scm = FixScm(origin, [c(1, "bob", "/fix tweak")])
    assert [f["ask"] for f in board_poll.pending_fixes(scm)] == ["tweak"]


def test_run_fix_pushes_a_new_commit_on_the_same_branch(repo, tmp_path):
    origin, work = repo
    # The agent's branch already exists with the first run's work.
    sh("git", "checkout", "-q", "-b", "agent/issue-3", cwd=work)
    (work / "a.txt").write_text("two\n")
    sh("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "first run", cwd=work)
    sh("git", "push", "-q", "origin", "agent/issue-3", cwd=work)
    sh("git", "checkout", "-q", "main", cwd=work)
    first = subprocess.run(["git", "--git-dir", str(origin), "rev-parse", "agent/issue-3"],
                           capture_output=True, text=True).stdout.strip()

    scm = FixScm(origin, [c(1, "alice", "/fix make it three"), c(2, "alice", "nit: style")])
    patch = "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-two\n+three\n"
    aws = FakeAws("changes", patch, tmp_path)
    fix = board_poll.pending_fixes(scm)[0]
    board_poll.run_fix(scm, fix, aws)

    log = subprocess.run(["git", "--git-dir", str(origin), "log", "--format=%H %s", "agent/issue-3"],
                         capture_output=True, text=True).stdout.splitlines()
    assert log[1].startswith(first) and "Address /fix on #3" in log[0]       # fast-forward, not a rewrite
    assert subprocess.run(["git", "--git-dir", str(origin), "show", "agent/issue-3:a.txt"],
                          capture_output=True, text=True).stdout == "three\n"
    job = json.loads(aws.uploaded[next(k for k in aws.uploaded if k.endswith("job.json"))])
    assert job["mode"] == "fix" and job["fix_request"] == "make it three"
    assert [r["body"] for r in job["review_comments"]] == ["nit: style"]
    assert f"{board_poll.FIX_MARK}1" in scm.change_notes[0] and "Pushed a new commit" in scm.change_notes[-1]
    assert not scm.changes                                                     # no second MR
