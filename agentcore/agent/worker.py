"""One coding job inside the AgentCore runtime: S3 in -> Claude Code on Ergo -> verify -> S3 out.

The runtime never talks to GitLab or GitHub. The CI runner (``ci/board_poll.py``) uploads

    s3://<bucket>/<prefix>/input/job.json      issue number, title, body, labels, base branch, web url
    s3://<bucket>/<prefix>/input/repo.tar.gz   ``git archive`` of the base branch

and this worker writes

    s3://<bucket>/<prefix>/output/result.patch  ``git diff --binary`` against the base (may be empty)
    s3://<bucket>/<prefix>/output/result.json   status, summary, files, verify results, denied calls

``result.json`` is ALWAYS written (also on failure), so the runner never waits for nothing.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tarfile
import time
from typing import Any, Callable, Dict, List

import usecase

logger = logging.getLogger(__name__)

WORK = os.environ.get("AGENT_WORK_DIR", "/tmp/work")
TESTENV_ROOT = os.environ.get("TESTENV_ROOT", "/opt/testenv")
VERIFY_TIMEOUT = int(os.environ.get("AGENT_VERIFY_TIMEOUT", "1800"))
SETUP_TIMEOUT = int(os.environ.get("AGENT_SETUP_TIMEOUT", "600"))
TAIL = 3000

SYSTEM_RULES = """You are a coding agent working on ONE issue (or a /fix request on your own merge request),
unattended, in a fresh checkout.
- Make the smallest complete change that resolves the issue. Stay inside the use-case scope given
  below. Edits outside it are refused, and you should name them in your summary instead.
- Run the use case's tests yourself (python -m pytest ...) before you finish. The harness runs the
  verify commands again afterwards and reports the results on the merge request.
- You cannot commit, push, open merge requests, use the network, or call AWS/Kubernetes. The
  harness does the git work. Never try to create cloud resources.
- Finish with a short plain-text summary for the merge request: what changed, which tests you ran
  and their result, and anything a human must still do.
"""


def _sh(cmd: List[str] | str, cwd: str, *, timeout: int, env: Dict[str, str] | None = None) -> Dict[str, Any]:
    started = time.time()
    try:
        proc = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True,
                              text=True, timeout=timeout, env=env)
        rc, out = proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        rc, out = 124, f"timed out after {timeout}s\n{(exc.stdout or '')[-TAIL:]}"
    return {"rc": rc, "seconds": round(time.time() - started, 1), "tail": out[-TAIL:]}


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def test_env(uc: "usecase.UseCase") -> Dict[str, str]:
    """Env for setup/verify: the use case's own venv first on PATH, and no credentials."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("AWS_", "ANTHROPIC_", "LITELLM_", "ERGO_", "CLAUDE_"))}
    venv_bin = os.path.join(TESTENV_ROOT, uc.name, "bin")
    if os.path.isdir(venv_bin):
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = os.path.dirname(venv_bin)
    return env


def prepare_repo(tarball: str, dest: str) -> str:
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    with tarfile.open(tarball) as tar:
        tar.extractall(dest, filter="data")   # refuses absolute paths, .. and device files
    _git(dest, "init", "-q", "-b", "base")
    _git(dest, "-c", "user.name=agent", "-c", "user.email=agent@localhost", "add", "-A")
    _git(dest, "-c", "user.name=agent", "-c", "user.email=agent@localhost",
         "commit", "-q", "-m", "base", "--allow-empty")
    return dest


def enforce_scope(repo: str, uc: "usecase.UseCase") -> List[str]:
    """Undo every change outside the issue's scope. Returns the reverted paths."""
    _git(repo, "add", "-A")
    changed = [line for line in _git(repo, "diff", "--cached", "--name-only", "base").splitlines() if line]
    reverted = [p for p in changed if not usecase.may_write(uc, p)]
    for path in reverted:
        _git(repo, "reset", "-q", "base", "--", path)
        tracked = subprocess.run(["git", "cat-file", "-e", f"base:{path}"], cwd=repo,
                                 capture_output=True).returncode == 0
        if tracked:
            _git(repo, "checkout", "-q", "base", "--", path)
        elif os.path.exists(os.path.join(repo, path)):
            os.remove(os.path.join(repo, path))
    return reverted


def build_prompt(job: Dict[str, Any], uc: "usecase.UseCase") -> str:
    scope = "\n".join(f"  - {g}" for g in uc.allowed)
    never = "\n".join(f"  - {g}" for g in uc.never)
    checks = "\n".join(f"  - (cd {v.get('cwd', '.')} && {v['cmd']})" for v in usecase.verify_commands(uc))
    param = f"{uc.manifest.get('issue_param')}: {uc.param}\n" if uc.param else ""
    footer = (f"---\nUse case: {uc.name} ({uc.root})\n{param}"
              f"You may create or edit files matching:\n{scope}\nNever touch:\n{never}\n"
              f"Verify commands the harness will run afterwards:\n{checks or '  (none)'}\n")
    issue = (f"Issue #{job['issue_iid']}: {job['title']}\n\n{job.get('body') or '(no description)'}\n\n")
    if job.get("mode") == "fix":
        thread = "\n".join(f"- {c['author']}{' on ' + c['path'] if c.get('path') else ''}: {c['body']}"
                           for c in job.get("review_comments") or []) or "(none)"
        return ("FOLLOW-UP on your own merge request. This checkout is its branch: your earlier work for the "
                "issue is already here. Keep it, and change only what the request below asks for.\n\n"
                f"Requested by {job.get('fix_author', 'the issue author')} ({job.get('web_url', '')}):\n"
                f">>> {job['fix_request'] or '(no details: re-check the review comments and failing verify output)'}\n\n"
                f"Earlier review comments on the merge request:\n{thread}\n\n"
                f"The merge request description (the previous run's report):\n{job.get('change_description') or '(none)'}\n\n"
                f"Original {issue}{footer}")
    return f"{issue}{job.get('web_url', '')}\n\n{footer}"


def run(job: Dict[str, Any], *, fetch: Callable[[str, str], None], put: Callable[[str, str], None],
        make_runner: Callable[..., Any]) -> Dict[str, Any]:
    """Run one job. ``fetch(key, local)`` / ``put(local, key)`` are relative to the job prefix."""
    jid = job["job_id"]
    base = os.path.join(WORK, jid)
    os.makedirs(base, exist_ok=True)
    result: Dict[str, Any] = {"job_id": jid, "status": "error", "summary": "", "files": [],
                              "reverted": [], "verify": [], "setup": [], "denied": []}
    patch_path = os.path.join(base, "result.patch")
    open(patch_path, "w").close()
    try:
        fetch("input/repo.tar.gz", os.path.join(base, "repo.tar.gz"))
        repo = prepare_repo(os.path.join(base, "repo.tar.gz"), os.path.join(base, "repo"))
        uc = usecase.resolve(repo, job.get("labels") or [], job.get("body") or "")
        result.update(usecase=uc.name, param=uc.param, scope=uc.allowed)
        uc_dir = os.path.join(repo, uc.root)
        env = test_env(uc)
        for cmd in uc.setup:
            result["setup"].append({"cmd": cmd, **_sh(cmd, uc_dir, timeout=SETUP_TIMEOUT, env=env)})

        runner = make_runner(repo, lambda p: usecase.may_write(uc, p),
                             {"PATH": env["PATH"], **({"VIRTUAL_ENV": env["VIRTUAL_ENV"]} if "VIRTUAL_ENV" in env else {})})
        session = runner.run(build_prompt(job, uc), system_append=SYSTEM_RULES + "\n\n" + uc.agent_md,
                             max_turns=uc.max_turns)
        result.update(summary=session.text.strip(), turns=session.turns, denied=session.denied,
                      session_ok=session.ok, session_subtype=session.subtype)

        result["reverted"] = enforce_scope(repo, uc)
        for v in usecase.verify_commands(uc):
            cwd = os.path.join(repo, v.get("cwd", "."))
            result["verify"].append({"cmd": v["cmd"], "cwd": v.get("cwd", "."),
                                     **_sh(v["cmd"], cwd, timeout=VERIFY_TIMEOUT, env=env)})
        # Verify may leave caches/state behind: only the scoped source change is the result.
        enforce_scope(repo, uc)
        _git(repo, "add", "-A")
        result["files"] = [p for p in _git(repo, "diff", "--cached", "--name-only", "base").splitlines() if p]
        with open(patch_path, "w") as fh:
            fh.write(_git(repo, "diff", "--cached", "--binary", "base"))
        passed = all(v["rc"] == 0 for v in result["verify"])
        if not result["files"]:
            result["status"] = "no_changes"
        else:
            result["status"] = "changes" if passed and session.ok else "changes_unverified"
    except Exception as exc:  # noqa: BLE001 - reported to the issue by the runner
        logger.exception("job %s failed", jid)
        result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        put(patch_path, "output/result.patch")
        result_path = os.path.join(base, "result.json")
        with open(result_path, "w") as fh:
            json.dump(result, fh, indent=1)
        put(result_path, "output/result.json")   # last: the runner waits for this key
    return result


def s3_io(bucket: str, prefix: str):
    import boto3

    s3 = boto3.client("s3")
    prefix = prefix.rstrip("/")
    return (lambda key, local: s3.download_file(bucket, f"{prefix}/{key}", local),
            lambda local, key: s3.upload_file(local, bucket, f"{prefix}/{key}"))
