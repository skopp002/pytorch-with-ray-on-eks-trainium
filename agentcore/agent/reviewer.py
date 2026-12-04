"""Review one agent MR/PR with Claude Opus 5.5 (read-only), in the SEPARATE reviewer runtime.

Division of labour, enforced by IAM: the coder runtime's role can invoke only Amazon Ergo 1.0, and this
runtime's role can invoke only Claude Opus 5.5. Ergo writes every line of code. Opus only reads, runs
the tests, and returns a verdict with a quality score. It has no write tools at all (claude_runner.tools),
its result holds no code, and the bridge never applies anything from this runtime: Claude never changes
the merge request. Requested changes go back to Ergo.

Input (S3, from ci/board_poll.py):  input/repo.tar.gz = the MR head, input/job.json with the issue,
the diff against the target branch, the coder's verify results, and the use-case scope.
Output: output/result.json = {"status": "reviewed", "decision": "approve" | "request_changes",
         "summary": ..., "findings": [{"severity", "file", "line", "issue", "fix"}],
         "scores": {"correctness": 1-5, "tests": 1-5, "scope_safety": 1-5, "code_quality": 1-5, "docs": 1-5},
         "score": 0-100 (computed from the five scores), "verify": [...]}
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict

import usecase
import worker

logger = logging.getLogger(__name__)

MODEL = os.environ.get("REVIEW_MODEL_ID", "global.anthropic.claude-opus-5-5")
REVIEW_TURNS = int(os.environ.get("REVIEW_MAX_TURNS", "40"))
SEVERITIES = ("blocker", "major", "minor", "nit")
DIMENSIONS = ("correctness", "tests", "scope_safety", "code_quality", "docs")

REVIEW_RULES = """You are the REVIEWER of a merge request written by another coding agent (Amazon Ergo). You
cannot and must not edit files: you only judge and score. Any change you want goes back to the coding agent
as a finding.
Decide whether it can be merged unattended. Check, in this order:
1. Correctness: does the change do what the issue asks, including every acceptance criterion? Read the
   code, and run the use case's tests yourself (python -m pytest ...) when in doubt.
2. Tests: are they real (they would fail without the change) and do they cover the issue's claims?
3. Scope and safety: only files the issue needs; no secrets, account IDs or hard-coded regions; no calls
   to real cloud resources in tests; least-privilege IAM; nothing that disables a guard or a test.
4. Quality: clear names, no dead code, docs updated when behaviour changed.
Severity: blocker (wrong or unsafe), major (missing requirement or test), minor (should fix), nit.
Approve ONLY if there is no blocker and no major finding AND the verify results pass.
Score the merge request's quality from 1 (poor) to 5 (excellent) on each dimension:
  correctness (does what the issue asks, every acceptance criterion), tests (real, would fail without the
  change, cover the claims), scope_safety (only needed files; no secrets, hard-coded accounts or regions,
  real cloud calls, over-broad IAM), code_quality (clear, simple, no dead code), docs (README/comments
  updated where behaviour changed). Score what is there, independent of your decision.
End your reply with the verdict, exactly like this:
BEGIN_REVIEW
{"decision": "approve" | "request_changes", "summary": "2-4 sentences",
 "scores": {"correctness": 4, "tests": 3, "scope_safety": 5, "code_quality": 4, "docs": 3},
 "findings": [{"severity": "major", "file": "path", "line": 12, "issue": "...", "fix": "..."}]}
END_REVIEW"""


def parse_scores(raw: Any) -> Dict[str, Any]:
    """The five 1-5 scores (clamped) and an overall 0-100 computed HERE, so it means the same on every MR."""
    scores: Dict[str, int] = {}
    for d in DIMENSIONS:
        try:
            scores[d] = min(5, max(1, int((raw or {}).get(d))))
        except (TypeError, ValueError, AttributeError):
            continue
    overall = round(sum(scores.values()) / len(DIMENSIONS) * 20) if len(scores) == len(DIMENSIONS) else None
    return {"scores": scores, "score": overall}


def parse_verdict(text: str) -> Dict[str, Any]:
    m = re.search(r"BEGIN_REVIEW\s*(\{.*\})\s*END_REVIEW", text or "", re.S)
    if not m:
        raise ValueError("no BEGIN_REVIEW/END_REVIEW block")
    v = json.loads(m.group(1))
    findings = [f for f in v.get("findings") or [] if isinstance(f, dict)]
    for f in findings:
        f["severity"] = str(f.get("severity", "major")).lower()
        if f["severity"] not in SEVERITIES:
            f["severity"] = "major"
    decision = v.get("decision")
    if decision not in ("approve", "request_changes"):
        raise ValueError(f"bad decision {decision!r}")
    # Belt and braces: an "approve" that still lists a blocker/major is not an approval.
    if decision == "approve" and any(f["severity"] in ("blocker", "major") for f in findings):
        decision = "request_changes"
    return {"decision": decision, "summary": str(v.get("summary", ""))[:3000], "findings": findings[:30],
            **parse_scores(v.get("scores"))}


def build_prompt(job: Dict[str, Any], uc: "usecase.UseCase") -> str:
    verify = "\n".join(f"  - {'PASS' if v['rc'] == 0 else 'FAIL rc=%s' % v['rc']}: {v['cmd']}"
                       for v in job.get("coder_verify") or []) or "  (none reported)"
    return (f"Issue #{job['issue_iid']}: {job['title']}\n\n{job.get('body') or '(no description)'}\n\n"
            f"---\nMerge request: {job.get('web_url', '')}\nUse case: {uc.name} ({uc.root}); "
            f"the coder could write only: {', '.join(uc.allowed)}\n"
            f"The coder's verify results (re-run by its harness):\n{verify}\n\n"
            f"Diff against {job.get('base_branch', 'the target branch')}:\n```diff\n{job.get('diff', '')[:400000]}\n```\n")


def run(job: Dict[str, Any], *, fetch: Callable[[str, str], None], put: Callable[[str, str], None],
        make_runner: Callable[..., Any]) -> Dict[str, Any]:
    jid = job["job_id"]
    base = os.path.join(worker.WORK, jid)
    os.makedirs(base, exist_ok=True)
    result: Dict[str, Any] = {"job_id": jid, "status": "error", "model": MODEL, "verify": []}
    try:
        fetch("input/repo.tar.gz", os.path.join(base, "repo.tar.gz"))
        repo = worker.prepare_repo(os.path.join(base, "repo.tar.gz"), os.path.join(base, "repo"))
        uc = usecase.resolve(repo, job.get("labels") or [], job.get("body") or "")
        env = worker.test_env(uc, worker.ensure_venv(repo, uc, result.setdefault("setup", [])))
        for cmd in uc.setup:
            worker._sh(cmd, os.path.join(repo, uc.root), timeout=worker.SETUP_TIMEOUT, env=env)
        runner = make_runner(repo, lambda p: False,
                             {"PATH": env["PATH"], **({"VIRTUAL_ENV": env["VIRTUAL_ENV"]} if "VIRTUAL_ENV" in env else {})})
        session = runner.run(build_prompt(job, uc), system_append=REVIEW_RULES + "\n\n" + uc.agent_md,
                             max_turns=REVIEW_TURNS)
        result.update(parse_verdict(session.text), turns=session.turns, session_ok=session.ok)
        # The reviewer's own run of the verify commands is what the merge decision trusts.
        for v in usecase.verify_commands(uc):
            result["verify"].append({"cmd": v["cmd"], **worker._sh(v["cmd"], os.path.join(repo, v.get("cwd", ".")),
                                                                   timeout=worker.VERIFY_TIMEOUT, env=env)})
        if result["decision"] == "approve" and not all(v["rc"] == 0 for v in result["verify"]):
            result["decision"] = "request_changes"
            result["findings"].append({"severity": "blocker", "file": "", "line": None,
                                       "issue": "verify commands fail on the MR head", "fix": "make them pass"})
        result["status"] = "reviewed"
    except Exception as exc:  # noqa: BLE001 - reported on the MR by the runner
        logger.exception("review %s failed", jid)
        result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        path = os.path.join(base, "result.json")
        with open(path, "w") as fh:
            json.dump(result, fh, indent=1)
        put(path, "output/result.json")
    return result

