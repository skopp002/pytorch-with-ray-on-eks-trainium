"""worker.run end to end with a scripted 'Claude' and local files instead of S3."""
import io
import json
import os
import shutil
import sys
import tarfile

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
