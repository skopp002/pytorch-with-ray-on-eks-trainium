"""One run = one branch: plan the issue into sub-tasks, run independent ones in parallel, one commit each.

    planner (read-only session)  ->  BEGIN_PLAN {"subtasks": [...]} END_PLAN
    waves: sub-tasks whose depends_on are done run side by side, each in its own git worktree and its
           own Claude Code session (Ergo), allowed to write ONLY its declared files
    each finished sub-task -> one commit, cherry-picked onto the run's branch in plan order

Two sub-tasks that name the same file are never in the same wave (the later one waits for the
earlier), so cherry-picks don't conflict. If planning fails or returns nothing usable, the run falls back
to one session over the whole scope, i.e. one commit (the original behaviour).
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import shutil
import subprocess
import threading
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_SUBTASKS = int(os.environ.get("AGENT_MAX_SUBTASKS", "6"))
PARALLEL = int(os.environ.get("AGENT_PARALLEL", "3"))
PLAN_TURNS = int(os.environ.get("AGENT_PLAN_TURNS", "25"))
IDENT = ["-c", "user.name=Board Agent (Ergo)", "-c", "user.email=board-agent@noreply.invalid"]

PLAN_RULES = """You are the PLANNER for this run. Do NOT edit any file. Read the issue and the code, then split
the work into 1 to {max} sub-tasks. Each sub-task is done by a separate agent and becomes ONE commit on
the same branch, so give each a short commit-style title. List exactly the repo-relative files each
sub-task will create or edit (inside the allowed scope above; plain paths, no globs). Use depends_on when a
sub-task needs another's result. Sub-tasks without a dependency between them run IN PARALLEL, so they
must not share files. A small issue is ONE sub-task. End your reply with the plan, exactly like this:
BEGIN_PLAN
{{"subtasks": [{{"id": "t1", "title": "Add X", "files": ["usecases/<name>/a.py"], "depends_on": [],
  "instructions": "what to do and how to test it"}}]}}
END_PLAN"""


class GitError(subprocess.CalledProcessError):
    """A failed git command whose message includes what git said (CalledProcessError's own doesn't)."""

    def __str__(self) -> str:
        return f"{super().__str__()}: {(self.stderr or '').strip()[-500:]}"


# Sub-task sessions run in parallel, but the git steps that write the SHARED repository (registering a
# worktree, committing into the common object store) take one at a time: older git (2.39 on Debian
# bookworm) can fail a concurrent `worktree add` with exit 128. These steps take milliseconds.
_SHARED_REPO = threading.Lock()


def _git(repo: str, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if proc.returncode:
        raise GitError(proc.returncode, ["git", *args], proc.stdout, proc.stderr)
    return proc.stdout


def parse_plan(text: str, may_write: Callable[[str], bool]) -> List[Dict[str, Any]]:
    """Validated sub-tasks in an order where every task comes after its dependencies. Raises ValueError."""
    m = re.search(r"BEGIN_PLAN\s*(\{.*\})\s*END_PLAN", text or "", re.S)
    if not m:
        raise ValueError("no BEGIN_PLAN/END_PLAN block")
    raw = json.loads(m.group(1)).get("subtasks")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_SUBTASKS:
        raise ValueError(f"need 1..{MAX_SUBTASKS} subtasks")
    tasks, ids = [], set()
    for t in raw:
        tid = str(t.get("id", ""))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", tid) or tid in ids:
            raise ValueError(f"bad or duplicate id {tid!r}")
        ids.add(tid)
        title = str(t.get("title", "")).strip().splitlines()[0][:120] if t.get("title") else ""
        files = [posixpath.normpath(str(f)) for f in t.get("files") or []]
        if not title or not files:
            raise ValueError(f"{tid}: title and files are required")
        bad = [f for f in files if any(c in f for c in "*?[") or not may_write(f)]
        if bad:
            raise ValueError(f"{tid}: files outside the scope: {bad}")
        tasks.append({"id": tid, "title": title, "files": sorted(set(files)),
                      "depends_on": [str(d) for d in t.get("depends_on") or []],
                      "instructions": str(t.get("instructions", ""))[:4000]})
    for t in tasks:
        unknown = set(t["depends_on"]) - ids
        if unknown or t["id"] in t["depends_on"]:
            raise ValueError(f"{t['id']}: bad depends_on {sorted(unknown) or t['id']}")
    order, done, pending = [], set(), list(tasks)
    while pending:
        ready = [t for t in pending if set(t["depends_on"]) <= done]
        if not ready:
            raise ValueError("depends_on has a cycle")
        for t in ready:
            order.append(t)
            done.add(t["id"])
            pending.remove(t)
    return order


def waves(tasks: List[Dict[str, Any]], parallel: int = PARALLEL) -> List[List[Dict[str, Any]]]:
    """Groups that may run at once: dependencies done, no shared file, at most ``parallel`` per wave."""
    deps = {t["id"]: set(t["depends_on"]) for t in tasks}
    for i, a in enumerate(tasks):                       # same file -> later waits for earlier
        for b in tasks[i + 1:]:
            if set(a["files"] or []) & set(b["files"] or []):
                deps[b["id"]].add(a["id"])
    out, done, pending = [], set(), list(tasks)
    while pending:
        ready = [t for t in pending if deps[t["id"]] <= done][:parallel]
        if not ready:                                   # can't happen after parse_plan; be safe
            ready = pending[:1]
        out.append(ready)
        for t in ready:
            pending.remove(t)
        done |= {t["id"] for t in ready}
    return out


def task_prompt(base_prompt: str, task: Dict[str, Any], plan: List[Dict[str, Any]]) -> str:
    if task["files"] is None:
        return base_prompt
    others = "\n".join(f"  - {t['id']}: {t['title']} ({', '.join(t['files'])})" for t in plan if t is not task)
    return (f"{base_prompt}\n---\nYou are ONE agent in a team working on this issue on the same branch. "
            f"Your sub-task becomes one commit.\nYour sub-task {task['id']}: {task['title']}\n"
            f"{task['instructions']}\nYou may edit ONLY: {', '.join(task['files'])}\n"
            f"Other agents handle these (don't do their work):\n{others or '  (none)'}\n")


def run(repo: str, *, base_prompt: str, system_append: str, max_turns: int,
        may_write: Callable[[str], bool], make_runner: Callable[..., Any], runner_env: Dict[str, str],
        enforce: Callable[[str, Callable[[str], bool], str], List[str]],
        default_title: str) -> Dict[str, Any]:
    """Run the whole plan on branch ``work`` of ``repo`` (which starts at ``base``)."""
    out: Dict[str, Any] = {"plan_note": "", "subtasks": [], "reverted": [], "denied": [], "turns": 0}
    planner = make_runner(repo, lambda p: False, runner_env)
    plan_res = planner.run(base_prompt + "\n" + PLAN_RULES.format(max=MAX_SUBTASKS),
                           system_append=system_append, max_turns=PLAN_TURNS)
    out["turns"] += plan_res.turns
    try:
        plan = parse_plan(plan_res.text, may_write)
        out["plan_note"] = f"planned {len(plan)} sub-task(s)"
    except (ValueError, json.JSONDecodeError) as exc:
        plan = [{"id": "t1", "title": default_title, "files": None, "depends_on": [], "instructions": ""}]
        out["plan_note"] = f"no usable plan ({exc}); ran as one task"
    logger.info("plan: %s", out["plan_note"])

    wt_root = os.path.join(os.path.dirname(repo), "worktrees")
    for wave in waves(plan):
        start = _git(repo, "rev-parse", "HEAD").strip()
        results: Dict[str, Dict[str, Any]] = {}

        def work(task: Dict[str, Any]) -> None:
            path = os.path.join(wt_root, task["id"])
            rec: Dict[str, Any] = {"id": task["id"], "title": task["title"], "files": task["files"],
                                   "status": "error", "commit": None}
            results[task["id"]] = rec
            try:
                with _SHARED_REPO:
                    _git(repo, "worktree", "add", "-q", "--detach", path, start)
                allowed = may_write if task["files"] is None else \
                    (lambda p, fs=set(task["files"]): may_write(p) and p in fs)
                res = make_runner(path, allowed, runner_env).run(
                    task_prompt(base_prompt, task, plan), system_append=system_append, max_turns=max_turns)
                rec.update(summary=res.text.strip(), turns=res.turns, denied=res.denied, session_ok=res.ok)
                rec["reverted"] = enforce(path, allowed, start)
                _git(path, "add", "-A")
                if not _git(path, "diff", "--cached", "--name-only", start).strip():
                    rec["status"] = "no_changes"
                    return
                with _SHARED_REPO:
                    _git(path, *IDENT, "commit", "-q", "-m",
                         f"{task['title']}\n\nSub-task {task['id']} of the board agent's plan.")
                rec["commit"] = _git(path, "rev-parse", "HEAD").strip()
                rec["status"] = "done" if res.ok else "done_unverified"
            except Exception as exc:  # noqa: BLE001 - one sub-task failing doesn't stop the others
                logger.exception("sub-task %s failed", task["id"])
                rec["error"] = f"{type(exc).__name__}: {exc}"[:1000]

        threads = [threading.Thread(target=work, args=(t,), name=f"subtask-{t['id']}") for t in wave]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for task in wave:                                   # plan order -> stable commit order
            rec = results[task["id"]]
            if rec.get("commit"):
                try:
                    _git(repo, *IDENT, "cherry-pick", "--allow-empty", rec["commit"])
                except subprocess.CalledProcessError as exc:
                    subprocess.run(["git", "cherry-pick", "--abort"], cwd=repo, capture_output=True)
                    rec.update(status="conflict", error=(exc.stderr or "")[-500:])
            out["subtasks"].append(rec)
            out["reverted"] += rec.get("reverted") or []
            out["denied"] += rec.get("denied") or []
            out["turns"] += rec.get("turns") or 0
        for task in wave:
            subprocess.run(["git", "worktree", "remove", "--force", os.path.join(wt_root, task["id"])],
                           cwd=repo, capture_output=True)
    shutil.rmtree(wt_root, ignore_errors=True)
    out["ok"] = all(s["status"] in ("done", "no_changes") for s in out["subtasks"])
    out["summary"] = "\n\n".join(f"**{s['id']} · {s['title']}** ({s['status']})\n{s.get('summary') or s.get('error') or ''}".strip()
                                 for s in out["subtasks"])
    return out
