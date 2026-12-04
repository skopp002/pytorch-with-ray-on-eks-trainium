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
