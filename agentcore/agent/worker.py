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

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tarfile
import time
from typing import Any, Callable, Dict, List

import orchestrator
import usecase

logger = logging.getLogger(__name__)

WORK = os.environ.get("AGENT_WORK_DIR", "/tmp/work")
TESTENV_ROOT = os.environ.get("TESTENV_ROOT", "/opt/testenv")          # venvs baked into the image
RUNTIME_VENVS = os.environ.get("RUNTIME_VENV_ROOT", "/tmp/testenv")     # venvs built for new/changed requirements
VENV_TIMEOUT = int(os.environ.get("AGENT_VENV_TIMEOUT", "1200"))
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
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


def _clean_env() -> Dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("AWS_", "ANTHROPIC_", "LITELLM_", "ERGO_", "CLAUDE_"))}


def test_env(uc: "usecase.UseCase", venv: str | None = None) -> Dict[str, str]:
    """Env for setup/verify: the use case's venv first on PATH, and no credentials."""
    env = _clean_env()
    venv_bin = os.path.join(venv or os.path.join(TESTENV_ROOT, uc.name), "bin")
    if os.path.isdir(venv_bin):
        env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
        env["VIRTUAL_ENV"] = os.path.dirname(venv_bin)
    return env


def requirements_path(repo: str, uc: "usecase.UseCase") -> str:
    rel = (uc.manifest.get("test_env") or {}).get("requirements") or f"{uc.root}/requirements.txt"
    return os.path.join(repo, rel)


def ensure_venv(repo: str, uc: "usecase.UseCase", log: List[Dict[str, Any]]) -> str | None:
    """The venv for this use case's requirements.txt AS IT IS IN THIS CHECKOUT.

    The image's prebuilt venv when its requirements are unchanged (Dockerfile records their sha256);
    otherwise (a new use case, or the branch changed requirements.txt) one built here under
    RUNTIME_VENVS, keyed by that sha. pip runs with no credentials in its environment.
    """
    prebuilt = os.path.join(TESTENV_ROOT, uc.name)
    req = requirements_path(repo, uc)
    if not os.path.isfile(req):
        return prebuilt if os.path.isdir(prebuilt) else None
    text = open(req, "rb").read()
    sha = hashlib.sha256(text).hexdigest()
    stamp = os.path.join(prebuilt, ".requirements.sha256")
    if os.path.isdir(prebuilt) and (not os.path.isfile(stamp) or open(stamp).read().strip() == sha):
        return prebuilt   # no stamp = an older image: trust it rather than rebuild torch at runtime
    target = os.path.join(RUNTIME_VENVS, f"{uc.name}-{sha[:12]}")
    if os.path.isfile(os.path.join(target, ".ready")):
        return target
    shutil.rmtree(target, ignore_errors=True)
    env = _clean_env()
    pip = os.path.join(target, "bin", "pip")
    steps = [["python3", "-m", "venv", target]]
    torch = next((l.split("#")[0].strip() for l in text.decode().splitlines() if l.strip().startswith("torch==")), "")
    if torch:   # CPU wheels: PyPI's arm64 torch drags in GBs of CUDA the microVM can't use
        steps.append([pip, "install", "-q", "--index-url", TORCH_CPU_INDEX, torch])
    steps += [[pip, "install", "-q", "-r", req], [pip, "install", "-q", "pytest"]]
    for cmd in steps:
        r = _sh(cmd, repo, timeout=VENV_TIMEOUT, env=env)
        log.append({"cmd": " ".join(cmd[:3] + (["..."] if len(cmd) > 3 else [])), **r})
        if r["rc"]:
            raise VenvError(os.path.relpath(req, repo), r["tail"])
    open(os.path.join(target, ".ready"), "w").close()
    return target


class VenvError(RuntimeError):
    """pip could not install requirements.txt. ``errors`` holds pip's ERROR: lines, which are what matter
    ("No matching distribution found for cfn-lint==0.90.4") but come last, after a long list of versions."""

    def __init__(self, req: str, tail: str):
        lines = [l.strip() for l in tail.splitlines() if l.strip().startswith("ERROR:")]
        self.req = req
        self.errors = "\n".join(l if len(l) < 400 else l[:200] + " … " + l[-150:] for l in lines[-5:])
        # The ERROR: lines first: every reader (job log, issue comment, result.json) truncates the head.
        super().__init__(f"building the test venv from {req} failed: {self.errors or '(no ERROR: line)'}\n"
                         f"--- pip output (tail) ---\n{tail[-1500:]}")


VENV_REPAIRS = int(os.environ.get("AGENT_VENV_REPAIRS", "2"))

VENV_REPAIR_RULES = """pip could not install this use case's requirements.txt. Fix ONLY that file so it installs:
- Keep every package the code and its offline tests need; change versions, don't drop packages to dodge errors.
- Pin only versions that really exist and support Python 3.12. A pin from memory is often wrong: pip's error
  lists the versions that DO exist, so pick one from that list (usually the newest stable one).
- If two pins conflict, relax the less important one.
Finish with one line saying what you changed."""


def ensure_venv_repaired(repo: str, uc: "usecase.UseCase", log: List[Dict[str, Any]],
                         make_runner: Callable[..., Any], repairs: List[Dict[str, Any]]) -> str | None:
    """ensure_venv, but a requirements.txt pip rejects goes back to the model (up to VENV_REPAIRS times)
    with pip's error, instead of ending the job. Each fix is its own commit."""
    req_rel = os.path.relpath(requirements_path(repo, uc), repo)
    for attempt in range(VENV_REPAIRS + 1):
        try:
            return ensure_venv(repo, uc, log)
        except VenvError as exc:
            if attempt == VENV_REPAIRS:
                raise
            prompt = (f"Installing {req_rel} failed:\n\n{exc.errors or str(exc)[-1500:]}\n\n"
                      f"Edit only {req_rel}.")
            session = make_runner(repo, lambda p: p == req_rel, {}).run(
                prompt, system_append=VENV_REPAIR_RULES, max_turns=10)
            reverted = revert_outside(repo, lambda p: p == req_rel, "HEAD")
            changed = bool(_git(repo, "status", "--porcelain", "--", req_rel).strip())
            repairs.append({"error": exc.errors, "ok": session.ok, "turns": session.turns,
                            "changed": changed, "reverted": reverted})
            if not changed:
                raise   # the model didn't touch the file: retrying the same pins would fail the same way
            _git(repo, "add", "--", req_rel)
            _git(repo, *orchestrator.IDENT, "commit", "-q", "-m",
                 f"Fix {os.path.basename(req_rel)} so pip can install it\n\n{exc.errors[:500]}")
    return None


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


def revert_outside(repo: str, may_write: Callable[[str], bool], ref: str = "base") -> List[str]:
    """Undo every change (vs ``ref``) that ``may_write`` rejects. Returns the reverted paths."""
    _git(repo, "add", "-A")
    changed = [line for line in _git(repo, "diff", "--cached", "--name-only", ref).splitlines() if line]
    reverted = [p for p in changed if not may_write(p)]
    for path in reverted:
        _git(repo, "reset", "-q", ref, "--", path)
        tracked = subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], cwd=repo,
                                 capture_output=True).returncode == 0
        if tracked:
            _git(repo, "checkout", "-q", ref, "--", path)
        elif os.path.exists(os.path.join(repo, path)):
            os.remove(os.path.join(repo, path))
    return reverted


def enforce_scope(repo: str, uc: "usecase.UseCase") -> List[str]:
    return revert_outside(repo, lambda p: usecase.may_write(uc, p))


SCAFFOLD_FILES = ("usecase.yaml", "AGENT.md", "requirements.txt", "README.md")

SCAFFOLD_RULES = """You are STARTING a new use case of this repository. In this session write ONLY these four
files in the use-case folder named below; the code comes in the next session, which reads them:
- usecase.yaml   the manifest the harness reads. Keep this shape (paths in scope are relative to the folder):
    name: <folder name>
    title: "<one line>"
    scope:
      shared: ["**"]
      never: [".state/**", ".venv/**"]
    test_env:
      python: "3.12"
      requirements: usecases/<folder name>/requirements.txt
      setup: []          # commands run before the tests; local emulators only, never real AWS
    verify:              # offline tests that must pass after every change
      - {cmd: "python -m pytest -q", cwd: "usecases/<folder name>"}
    max_turns: 80
- requirements.txt  every package the code AND its offline tests need, pinned with ==, including pytest.
  Pin only versions you are sure exist (a guessed pin fails the install); if unsure, use the latest you know.
  Tests mock or emulate the cloud (e.g. moto, CDK assertions): the harness has no AWS credentials.
- AGENT.md       rules for the coding agents that work here later: layout, how to run the tests offline,
  conventions, and what is human-only (deploying, anything that creates billable resources).
- README.md      what the use case is, its layout, how to test it offline, and how a human deploys it.
Look at the existing use cases for style. Finish with a two-line summary."""


def scaffold(repo: str, job: Dict[str, Any], uc: "usecase.UseCase", make_runner: Callable[..., Any]) -> Dict[str, Any]:
    """Phase 1 of a NEW use case: Ergo writes its manifest files, the harness checks and commits them."""
    files = {f"{uc.root}/{f}" for f in SCAFFOLD_FILES}
    allowed = lambda p: p in files  # noqa: E731
    others = ", ".join(usecase.list_usecases(repo)) or "(none)"
    prompt = (f"Issue #{job['issue_iid']}: {job['title']}\n\n{job.get('body') or '(no description)'}\n\n"
              f"---\nNew use-case folder: {uc.root}/ (folder name: {uc.name})\nWrite only: "
              f"{', '.join(sorted(files))}\nExisting use cases, for style: {others}\n")
    session = make_runner(repo, allowed, {}).run(prompt, system_append=SCAFFOLD_RULES, max_turns=30)
    reverted = revert_outside(repo, allowed, "work")
    root = os.path.join(repo, uc.root)
    os.makedirs(root, exist_ok=True)
    filled = []
    if not os.path.isfile(os.path.join(root, "usecase.yaml")):
        import yaml
        with open(os.path.join(root, "usecase.yaml"), "w") as fh:
            yaml.safe_dump({**usecase.default_manifest(uc.name), "title": job["title"][:120]}, fh, sort_keys=False)
        filled.append("usecase.yaml")
    defaults = {"requirements.txt": "pytest\n", "AGENT.md": f"# {uc.name}\n\nTests run offline: `python -m pytest -q`.\n",
                "README.md": f"# {uc.name}\n\n{job['title']}\n"}
    for name, text in defaults.items():
        if not os.path.isfile(os.path.join(root, name)):
            with open(os.path.join(root, name), "w") as fh:
                fh.write(text)
            filled.append(name)
    _git(repo, "add", "-A")
    _git(repo, *orchestrator.IDENT, "commit", "-q", "-m", f"Scaffold use case {uc.name}\n\nFor #{job['issue_iid']}.")
    return {"summary": session.text[-1500:], "ok": session.ok, "turns": session.turns, "reverted": reverted,
            "denied": session.denied, "defaults_written": filled}


def build_prompt(job: Dict[str, Any], uc: "usecase.UseCase") -> str:
    scope = "\n".join(f"  - {g}" for g in uc.allowed)
    never = "\n".join(f"  - {g}" for g in uc.never)
    checks = "\n".join(f"  - (cd {v.get('cwd', '.')} && {v['cmd']})" for v in usecase.verify_commands(uc))
    param = f"{uc.manifest.get('issue_param')}: {uc.param}\n" if uc.param else ""
    state = ""
    if job.get("new_usecase"):
        state = ("This use case is NEW: its first commit (usecase.yaml, AGENT.md, requirements.txt, README.md) was "
                 "written moments ago from this issue. Now build what the issue asks, following them; update "
                 "them if the code needs it (e.g. a missing pinned requirement).\n")
    footer = (f"---\n{state}Use case: {uc.name} ({uc.root})\n{param}"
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
                              "reverted": [], "verify": [], "setup": [], "denied": [], "venv_repairs": [],
                              "model": os.environ.get("ERGO_MODEL_ID", "global.amazon.ergo-1.0")}
    patch_path = os.path.join(base, "result.patch")
    mbox_path = os.path.join(base, "result.mbox")      # the commit series (git format-patch)
    open(patch_path, "w").close()
    open(mbox_path, "w").close()
    try:
        fetch("input/repo.tar.gz", os.path.join(base, "repo.tar.gz"))
        repo = prepare_repo(os.path.join(base, "repo.tar.gz"), os.path.join(base, "repo"))
        labels, body = job.get("labels") or [], job.get("body") or ""
        uc = usecase.resolve(repo, labels, body)
        _git(repo, "checkout", "-q", "-b", "work")
        if uc.new:
            # A use case with no folder yet: Ergo writes usecase.yaml/AGENT.md/requirements.txt/README.md
            # first (one commit), then the run continues with the scope and tests it just declared.
            result["scaffold"] = scaffold(repo, job, uc, make_runner)
            uc = usecase.resolve(repo, labels, body, allow_new=False)
            result["new_usecase"] = job["new_usecase"] = True
        result.update(usecase=uc.name, param=uc.param, scope=uc.allowed)
        uc_dir = os.path.join(repo, uc.root)
        env = test_env(uc, ensure_venv_repaired(repo, uc, result["setup"], make_runner, result["venv_repairs"]))
        for cmd in uc.setup:
            result["setup"].append({"cmd": cmd, **_sh(cmd, uc_dir, timeout=SETUP_TIMEOUT, env=env)})

        runner_env = {"PATH": env["PATH"], **({"VIRTUAL_ENV": env["VIRTUAL_ENV"]} if "VIRTUAL_ENV" in env else {})}
        shared = [os.path.join(uc.root, d) for d in (uc.manifest.get("test_env") or {}).get("shared_state", [".state"])]

        def make_task_runner(cwd, may_write, renv):
            # Sub-task worktrees see the setup's local state (e.g. the laptop emulator's .state/).
            for rel in shared:
                src, dst = os.path.join(repo, rel), os.path.join(cwd, rel)
                if cwd != repo and os.path.isdir(src) and not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.symlink(src, dst)
            return make_runner(cwd, may_write, renv)

        title = f"Resolve #{job['issue_iid']}: {job['title']}"[:120] if job.get("mode") != "fix" \
            else f"Address /fix: {(job.get('fix_request') or 'review feedback')[:100]}"
        plan = orchestrator.run(
            repo, base_prompt=build_prompt(job, uc), system_append=SYSTEM_RULES + "\n\n" + uc.agent_md,
            max_turns=uc.max_turns, may_write=lambda p: usecase.may_write(uc, p),
            make_runner=make_task_runner, runner_env=runner_env,
            # Shared-state symlinks are reverted like any out-of-scope path, just not reported as edits.
            enforce=lambda path, allowed, ref: [p for p in revert_outside(path, allowed, ref)
                                                if not any(p == r or p.startswith(r + "/") for r in shared)],
            default_title=title)
        sc = result.get("scaffold") or {}
        result.update(summary=plan["summary"], turns=plan["turns"] + sc.get("turns", 0),
                      denied=sc.get("denied", []) + plan["denied"], reverted=sc.get("reverted", []) + plan["reverted"], subtasks=plan["subtasks"], plan_note=plan["plan_note"],
                      session_ok=plan["ok"])

        # The session may have changed requirements.txt: verify in a venv that matches the final one.
        env = test_env(uc, ensure_venv_repaired(repo, uc, result["setup"], make_runner, result["venv_repairs"]))
        for v in usecase.verify_commands(uc):
            cwd = os.path.join(repo, v.get("cwd", "."))
            result["verify"].append({"cmd": v["cmd"], "cwd": v.get("cwd", "."),
                                     **_sh(v["cmd"], cwd, timeout=VERIFY_TIMEOUT, env=env)})
        # The result is the commits only: drop whatever verify left in the working tree.
        _git(repo, "reset", "-q", "--hard", "HEAD")
        _git(repo, "clean", "-q", "-fd")
        result["files"] = [p for p in _git(repo, "diff", "--name-only", "base", "work").splitlines() if p]
        result["commits"] = _git(repo, "log", "--reverse", "--format=%s", "base..work").splitlines()
        with open(patch_path, "w") as fh:
            fh.write(_git(repo, "diff", "--binary", "base", "work"))
        with open(mbox_path, "w") as fh:
            fh.write(_git(repo, "format-patch", "--binary", "--stdout", "base..work") if result["commits"] else "")
        passed = all(v["rc"] == 0 for v in result["verify"])
        if not result["files"]:
            result["status"] = "no_changes"
        else:
            result["status"] = "changes" if passed and plan["ok"] else "changes_unverified"
    except Exception as exc:  # noqa: BLE001 - reported to the issue by the runner
        logger.exception("job %s failed", jid)
        result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        put(patch_path, "output/result.patch")
        put(mbox_path, "output/result.mbox")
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
