import pytest

import guard


@pytest.mark.parametrize("cmd", [
    "python -m pytest -q tests/test_offline.py",
    "cd usecases/x && python tools/build_notebook.py",
    "git diff --stat", "ls -la | head", "grep -rn foo comic/",
])
def test_allowed(cmd):
    assert guard.check_bash(cmd) is None


@pytest.mark.parametrize("cmd,why", [
    ("git commit -m x", "git commit"), ("git push origin HEAD", "git push"),
    ("curl https://example.com", "allowlist"), ("echo $(cat ~/.aws/credentials)", "substitution"),
    ("echo hi > file.py", "redirection"), ("python -m pip install requests", "installing"),
    ("python -c 'from comic import realaws; realaws.create_cluster(s)'", "human-only"),
    ("aws s3 ls", "human-only"), ("kubectl get nodes", "human-only"),
    ("python tools/check_emulator_fidelity.py --real --profile p", "human-only"),
    ("find . -name '*.py' -delete", "find"), ("sed -i s/a/b/ f.py", "sed -i"),
])
def test_denied(cmd, why):
    reason = guard.check_bash(cmd)
    assert reason and why.split()[0] in reason, reason


def test_write_scope(tmp_path):
    ok = lambda p: p.startswith("usecases/x/")  # noqa: E731
    assert guard.check_tool("Write", {"file_path": "usecases/x/a.py"}, cwd=str(tmp_path), may_write=ok) is None
    assert guard.check_tool("Edit", {"file_path": str(tmp_path / "usecases/y/a.py")}, cwd=str(tmp_path), may_write=ok)
    assert guard.check_tool("Write", {"file_path": "../escape.py"}, cwd=str(tmp_path), may_write=ok)
    assert guard.check_tool("WebFetch", {"url": "x"}, cwd=str(tmp_path), may_write=ok)
