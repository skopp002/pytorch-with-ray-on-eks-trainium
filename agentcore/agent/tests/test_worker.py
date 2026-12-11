"""worker.run end to end with a scripted 'Claude' and local files instead of S3."""
import io
import json
import os
import shutil
import sys
import tarfile

import pytest

import worker
from claude_runner import RunResult

UC = "usecases/demo"
MANIFEST = f"""name: demo
issue_param: panel
scope:
  per_panel: ["panels/{{panel}}_*/**"]
  shared: ["README.md"]
  never: [".state/**"]
verify:
  - {{cmd: "{sys.executable} -c 'import sys; sys.exit(0)'", cwd: "usecases/demo"}}
"""


def make_store(tmp_path, files):
    store = tmp_path / "s3"
    (store / "input").mkdir(parents=True)
    with tarfile.open(store / "input" / "repo.tar.gz", "w:gz") as tar:
        for path, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    fetch = lambda key, local: shutil.copy(store / key, local)  # noqa: E731

    def put(local, key):
        (store / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(local, store / key)
    return store, fetch, put


class ScriptedRunner:
    """Writes one in-scope and one out-of-scope file, like a model that overreaches."""

    def __init__(self, cwd, may_write, env):
        self.cwd, self.may_write, self.env = cwd, may_write, env

    def run(self, prompt, *, system_append, max_turns):
        assert "panel: 07" in prompt and "usecases/demo/panels/07_*" in prompt
        if "BEGIN_PLAN" in prompt:                 # planner: no usable plan -> one task (fallback)
            return RunResult(ok=True, subtype="success", text="just do it", turns=1)
        assert "AGENT RULES" in system_append
        with open(os.path.join(self.cwd, UC, "panels/07_ray/train.py"), "a") as fh:
            fh.write("print('SUCCESS')\n")
        with open(os.path.join(self.cwd, ".gitlab-ci.yml"), "w") as fh:
            fh.write("evil: true\n")
        os.makedirs(os.path.join(self.cwd, UC, ".state"), exist_ok=True)
        open(os.path.join(self.cwd, UC, ".state", "junk"), "w").close()
        return RunResult(ok=True, subtype="success", text="Added a SUCCESS line.", turns=3)


def test_patch_contains_only_in_scope_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    store, fetch, put = make_store(tmp_path, {
        f"{UC}/usecase.yaml": MANIFEST, f"{UC}/AGENT.md": "AGENT RULES\n",
        f"{UC}/panels/07_ray/train.py": "x = 1\n", ".gitlab-ci.yml": "ok: true\n"})
    job = {"job_id": "7-1-abc", "issue_iid": 7, "title": "t", "body": "panel: 07", "labels": []}
    res = worker.run(job, fetch=fetch, put=put, make_runner=ScriptedRunner)
    assert res["status"] == "changes", res
    assert res["files"] == [f"{UC}/panels/07_ray/train.py"]
    assert ".gitlab-ci.yml" in res["reverted"]
    patch = (store / "output" / "result.patch").read_text()
    assert "SUCCESS" in patch and "evil" not in patch and ".state" not in patch
    assert json.loads((store / "output" / "result.json").read_text())["verify"][0]["rc"] == 0


def test_failure_still_writes_result(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    store, fetch, put = make_store(tmp_path, {"README.md": "no use case here\n"})
    res = worker.run({"job_id": "1-1-x", "issue_iid": 1, "title": "t"}, fetch=fetch, put=put,
                     make_runner=ScriptedRunner)
    assert res["status"] == "error" and "use case" in res["error"]
    assert (store / "output" / "result.json").exists() and (store / "output" / "result.patch").exists()


def test_fix_prompt_carries_request_and_thread(tmp_path, monkeypatch):
    import usecase as uc_mod
    root = tmp_path / "repo" / UC
    root.mkdir(parents=True)
    (root / "usecase.yaml").write_text(MANIFEST)
    uc = uc_mod.resolve(str(tmp_path / "repo"), [], "panel: 07")
    prompt = worker.build_prompt({"mode": "fix", "issue_iid": 7, "title": "t", "body": "panel: 07",
                                  "fix_request": "use 4 workers", "fix_author": "alice",
                                  "review_comments": [{"author": "bob", "body": "nit", "path": "x.py"}],
                                  "change_description": "prev"}, uc)
    assert "FOLLOW-UP" in prompt and ">>> use 4 workers" in prompt and "bob on x.py: nit" in prompt
    assert "usecases/demo/panels/07_*" in prompt


class PlanningRunner:
    """Planner returns two independent sub-tasks; each sub-task agent writes only its own file."""
    plan = ('BEGIN_PLAN {"subtasks": ['
            '{"id": "t1", "title": "Add train step log", "files": ["usecases/demo/panels/07_ray/train.py"]},'
            '{"id": "t2", "title": "Add eval script", "files": ["usecases/demo/panels/07_ray/eval.py"]}]} END_PLAN')

    def __init__(self, cwd, may_write, env):
        self.cwd, self.may_write = cwd, may_write

    def run(self, prompt, *, system_append, max_turns):
        if "BEGIN_PLAN" in prompt:
            assert not self.may_write(f"{UC}/panels/07_ray/train.py")          # planner is read-only
            return RunResult(ok=True, subtype="success", text=self.plan, turns=2)
        mine = "train.py" if "sub-task t1" in prompt else "eval.py"
        assert self.may_write(f"{UC}/panels/07_ray/{mine}")
        assert not self.may_write(f"{UC}/panels/07_ray/{'eval.py' if mine == 'train.py' else 'train.py'}")
        with open(os.path.join(self.cwd, UC, "panels/07_ray", mine), "a") as fh:
            fh.write(f"# {mine} by its own agent\n")
        return RunResult(ok=True, subtype="success", text=f"did {mine}", turns=3)


def test_plan_runs_subtasks_as_separate_commits_on_one_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    store, fetch, put = make_store(tmp_path, {
        f"{UC}/usecase.yaml": MANIFEST, f"{UC}/AGENT.md": "AGENT RULES\n",
        f"{UC}/panels/07_ray/train.py": "x = 1\n"})
    res = worker.run({"job_id": "7-2-plan", "issue_iid": 7, "title": "t", "body": "panel: 07", "labels": []},
                     fetch=fetch, put=put, make_runner=PlanningRunner)
    assert res["status"] == "changes", res
    assert res["commits"] == ["Add train step log", "Add eval script"]
    assert [t["status"] for t in res["subtasks"]] == ["done", "done"]
    mbox = (store / "output" / "result.mbox").read_text()
    assert mbox.count("Subject: [PATCH") == 2


# ---------------------------------------------------------------- new use case: scaffold, venv, routing

class ScaffoldingRunner:
    """Session 1 writes the manifest files (and tries to overreach); session 2 writes the code + a test."""
    calls = []

    def __init__(self, cwd, may_write, env):
        self.cwd, self.may_write, self.env = cwd, may_write, env

    def run(self, prompt, *, system_append, max_turns):
        root = os.path.join(self.cwd, "usecases/site")
        if "STARTING a new use case" in system_append:
            ScaffoldingRunner.calls.append("scaffold")
            assert self.may_write("usecases/site/usecase.yaml") and not self.may_write("usecases/site/app.py")
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, "usecase.yaml"), "w") as fh:
                fh.write("name: site\ntitle: Site\nscope: {shared: ['**'], never: ['.state/**']}\n"
                         f"verify:\n  - {{cmd: \"{sys.executable} -c 'import app'\", cwd: usecases/site}}\n")
            with open(os.path.join(root, "AGENT.md"), "w") as fh:
                fh.write("SITE RULES\n")
            with open(os.path.join(root, "app.py"), "w") as fh:     # out of the scaffold's scope: reverted
                fh.write("early\n")
            return RunResult(ok=True, subtype="success", text="scaffolded", turns=2)
        if "BEGIN_PLAN" in prompt:
            return RunResult(ok=True, subtype="success", text="one task", turns=1)
        ScaffoldingRunner.calls.append("code")
        assert "SITE RULES" in system_append and "This use case is NEW" in prompt
        with open(os.path.join(root, "app.py"), "w") as fh:
            fh.write("X = 1\n")
        return RunResult(ok=True, subtype="success", text="built it", turns=4)


def test_new_usecase_is_scaffolded_then_built(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(worker, "ensure_venv", lambda repo, uc, log: None)   # no pip in unit tests
    ScaffoldingRunner.calls = []
    store, fetch, put = make_store(tmp_path, {"README.md": "repo\n"})
    res = worker.run({"job_id": "9-1-new", "issue_iid": 9, "title": "Static site", "body": "",
                      "labels": ["usecase:site"]}, fetch=fetch, put=put, make_runner=ScaffoldingRunner)
    assert res["status"] == "changes", res
    assert ScaffoldingRunner.calls == ["scaffold", "code"] and res["new_usecase"]
    assert res["commits"][0] == "Scaffold use case site"
    assert {"usecases/site/usecase.yaml", "usecases/site/AGENT.md", "usecases/site/requirements.txt",
            "usecases/site/README.md", "usecases/site/app.py"} <= set(res["files"])
    assert sorted(res["scaffold"]["defaults_written"]) == ["README.md", "requirements.txt"]
    assert "usecases/site/app.py" in res["scaffold"]["reverted"]
    assert res["verify"][0]["rc"] == 0


def test_ensure_venv_reuses_prebuilt_only_when_requirements_match(tmp_path, monkeypatch):
    import hashlib
    import usecase
    monkeypatch.setattr(worker, "TESTENV_ROOT", str(tmp_path / "opt"))
    monkeypatch.setattr(worker, "RUNTIME_VENVS", str(tmp_path / "rt"))
    repo = tmp_path / "repo"
    (repo / "usecases/demo").mkdir(parents=True)
    (repo / "usecases/demo/requirements.txt").write_text("pytest\n")
    pre = tmp_path / "opt/demo"
    pre.mkdir(parents=True)
    uc = usecase.UseCase(name="demo", root="usecases/demo", manifest={})
    assert worker.ensure_venv(str(repo), uc, []) == str(pre)                 # no stamp: older image, trusted
    (pre / ".requirements.sha256").write_text(hashlib.sha256(b"pytest\n").hexdigest())
    assert worker.ensure_venv(str(repo), uc, []) == str(pre)                 # stamp matches
    (repo / "usecases/demo/requirements.txt").write_text("pytest\nrequests==2.32.5\n")
    sha = hashlib.sha256(b"pytest\nrequests==2.32.5\n").hexdigest()
    built = tmp_path / "rt" / f"demo-{sha[:12]}"
    built.mkdir(parents=True)
    (built / ".ready").touch()                                                # already built for this sha
    assert worker.ensure_venv(str(repo), uc, []) == str(built)


def test_classify_picks_existing_or_new(tmp_path, monkeypatch):
    import classify
    monkeypatch.setattr(worker, "WORK", str(tmp_path / "work"))
    store, fetch, put = make_store(tmp_path, {f"{UC}/usecase.yaml": MANIFEST, f"{UC}/README.md": "Demo comic\n"})

    class Router:
        def __init__(self, cwd, may_write, env):
            assert not may_write(f"{UC}/README.md")                           # read-only
        def run(self, prompt, *, system_append, max_turns):
            assert "### demo" in prompt and "### site" in prompt and "being created" in prompt
            return RunResult(ok=True, subtype="success", turns=2,
                             text='BEGIN_USECASE {"usecase": "Site", "new": true, "reason": "same site"} END_USECASE')

    res = classify.run({"job_id": "9-r", "issue_iid": 9, "title": "t", "body": "b",
                        "branch_usecases": [{"name": "site", "title": "site: first"}]},
                       fetch=fetch, put=put, make_runner=Router)
    assert res == {"job_id": "9-r", "status": "classified", "usecase": "site", "new": False, "reason": "same site"}
    assert classify.parse('BEGIN_USECASE {"usecase": "CloudFront App"} END_USECASE', ["demo"])["new"] is True


# ---- requirements.txt that pip rejects: the model gets pip's error and fixes the pin, the job goes on ----

PIP_TAIL = ("ERROR: Could not find a version that satisfies the requirement cfn-lint==0.90.4 (from versions: "
            + ", ".join(f"1.{i}.0" for i in range(60)) + ")\n[notice] A new release of pip is available\n"
            "ERROR: No matching distribution found for cfn-lint==0.90.4\n")


def test_venv_error_puts_pips_error_lines_first():
    exc = worker.VenvError("usecases/site/requirements.txt", PIP_TAIL)
    head = str(exc)[:500]                     # what the CI job log shows
    assert "No matching distribution found for cfn-lint==0.90.4" in head
    assert "No matching distribution found for cfn-lint==0.90.4" in exc.errors


def _git_repo(tmp_path, req):
    import subprocess
    import usecase
    repo = tmp_path / "repo"
    (repo / "usecases/site").mkdir(parents=True)
    (repo / "usecases/site/requirements.txt").write_text(req)
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    return str(repo), usecase.UseCase(name="site", root="usecases/site", manifest={})


def _pip_accepts_only(good, monkeypatch):
    def fake(repo, uc, log):
        text = open(os.path.join(repo, uc.root, "requirements.txt")).read()
        if good not in text:
            raise worker.VenvError(f"{uc.root}/requirements.txt", PIP_TAIL)
        return "/venv"
    monkeypatch.setattr(worker, "ensure_venv", fake)


def test_rejected_pin_is_repaired_and_committed(tmp_path, monkeypatch):
    repo, uc = _git_repo(tmp_path, "cfn-lint==0.90.4\npytest\n")
    _pip_accepts_only("cfn-lint==1.59.0", monkeypatch)

    class Fixer:
        prompts = []
        def __init__(self, cwd, may_write, env):
            assert may_write("usecases/site/requirements.txt") and not may_write("usecases/site/app.py")
            self.cwd = cwd
        def run(self, prompt, *, system_append, max_turns):
            Fixer.prompts.append(prompt)
            with open(os.path.join(self.cwd, "usecases/site/requirements.txt"), "w") as fh:
                fh.write("cfn-lint==1.59.0\npytest\n")
            with open(os.path.join(self.cwd, "usecases/site/app.py"), "w") as fh:   # out of scope: reverted
                fh.write("sneaky\n")
            return RunResult(ok=True, subtype="success", text="pinned 1.59.0", turns=2)

    repairs = []
    assert worker.ensure_venv_repaired(repo, uc, [], Fixer, repairs) == "/venv"
    assert "No matching distribution found for cfn-lint==0.90.4" in Fixer.prompts[0]
    assert repairs[0]["changed"] and repairs[0]["reverted"] == ["usecases/site/app.py"]
    assert not os.path.exists(os.path.join(repo, "usecases/site/app.py"))
    assert worker._git(repo, "log", "-1", "--format=%s").startswith("Fix requirements.txt so pip can install it")


def test_repair_gives_up_when_the_model_changes_nothing(tmp_path, monkeypatch):
    repo, uc = _git_repo(tmp_path, "cfn-lint==0.90.4\n")
    _pip_accepts_only("never", monkeypatch)

    class Idle:
        def __init__(self, cwd, may_write, env):
            pass
        def run(self, prompt, *, system_append, max_turns):
            return RunResult(ok=True, subtype="success", text="nothing", turns=1)

    repairs = []
    with pytest.raises(worker.VenvError, match="No matching distribution"):
        worker.ensure_venv_repaired(repo, uc, [], Idle, repairs)
    assert len(repairs) == 1 and not repairs[0]["changed"]


def test_git_errors_carry_what_git_said(tmp_path):
    import subprocess

    import orchestrator
    with pytest.raises(subprocess.CalledProcessError) as err:       # still a CalledProcessError for callers
        orchestrator._git(str(tmp_path), "rev-parse", "--verify", "no-such-ref")
    assert "exit status 128" in str(err.value) and "fatal" in str(err.value)
