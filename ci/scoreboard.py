#!/usr/bin/env python3
"""Render the Amazon Ergo 1.0 scoreboard from the per-issue run records.

The records (``runs/<issue>.json``) and the rendered page (``SCOREBOARD.md``, ``scoreboard.csv``) live on the
``scoreboard`` branch. ci/board_poll.py writes a record when an issue run ends and re-renders the page; the
``scoreboard`` CI job re-renders it on every push to the default branch (every merged MR/PR).

Every number comes from what the harness and the Opus reviewer measured, never from the model's own claims.

    python3 ci/scoreboard.py <dir with runs/>     # writes <dir>/SCOREBOARD.md and <dir>/scoreboard.csv
"""

from __future__ import annotations

import csv
import glob
import io
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

SEVERITIES = ("blocker", "major", "minor", "nit")
OUTCOME_ICON = {"merged": "✅ merged", "approved": "👍 approved, not merged", "needs human": "🙋 needs human",
                "merge conflict": "⚠️ merge conflict", "draft": "📝 draft", "failed": "❌ failed",
                "closed": "🚫 closed", "awaiting review": "⏳ awaiting review"}


def load(root: str) -> List[Dict[str, Any]]:
    recs = []
    for path in glob.glob(os.path.join(root, "runs", "*.json")):
        with open(path) as fh:
            recs.append(json.load(fh))
    return sorted(recs, key=lambda r: r.get("issue", 0), reverse=True)


def _secs(a: Dict) -> float:
    try:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        return (datetime.strptime(a["finished"], fmt) - datetime.strptime(a["started"], fmt)).total_seconds()
    except (KeyError, TypeError, ValueError):
        return 0.0


def _coders(a: Dict) -> List[Dict]:
    return [c for c in [a.get("coder")] + list(a.get("fixes") or []) if c]


def stats(rec: Dict[str, Any]) -> Dict[str, Any]:
    """One issue's row. "First try" = the first coder run and the first Opus review of the issue's first attempt."""
    attempts = rec.get("attempts") or []
    first = attempts[0] if attempts else {}
    first_coder = first.get("coder") or {}
    first_review = (first.get("reviews") or [{}])[0]
    reviews = [r for a in attempts for r in a.get("reviews") or []]
    findings = {s: sum((r.get("findings") or {}).get(s, 0) for r in reviews) for s in SEVERITIES}
    scored = [r["score"] for r in reviews if isinstance(r.get("score"), (int, float))]
    rounds: Optional[int] = None
    for a in attempts:                          # review rounds until the first approval
        for r in a.get("reviews") or []:
            if r.get("decision") == "approve":
                rounds = r.get("round")
                break
        if rounds:
            break
    coders = [c for a in attempts for c in _coders(a)]
    return {
        "issue": rec.get("issue"), "title": rec.get("title", ""), "url": rec.get("url", ""),
        "usecase": rec.get("usecase", ""), "new_usecase": bool(first_coder.get("new_usecase")),
        "outcome": rec.get("outcome", ""), "mr_url": (rec.get("mr") or {}).get("url", ""),
        "first_tests": first_coder.get("tests_passed") if first_coder else None,
        "first_review": first_review.get("decision"),
        "first_score": scored[0] if scored else None, "final_score": scored[-1] if scored else None,
        "rounds_to_approval": rounds, "findings": findings,
        "human_fixes": sum(1 for a in attempts if a.get("kind") == "fix"),
        "retries": max(0, sum(1 for a in attempts if a.get("kind") == "issue") - 1),
        "subtasks_done": sum(c.get("subtasks_done", 0) for c in coders),
        "subtasks_planned": sum(c.get("subtasks_planned", 0) for c in coders),
        "commits": sum(c.get("commits", 0) for c in coders),
        "turns": sum(c.get("turns", 0) for c in coders),
        "refused": sum(c.get("denied", 0) for c in coders),
        "reverted": sum(c.get("reverted", 0) for c in coders),
        "minutes": round(sum(_secs(a) for a in attempts) / 60, 1),
        "model": first_coder.get("model", ""),
    }


def _score(r: Dict[str, Any]) -> str:
    if r["first_score"] is None:
        return "–"
    return str(r["first_score"]) if r["first_score"] == r["final_score"] else f"{r['first_score']} → {r['final_score']}"


def _pct(num: int, den: int) -> str:
    return f"{100 * num / den:.0f}% ({num}/{den})" if den else "–"


def _yn(v: Optional[bool], yes: str = "✅", no: str = "❌") -> str:
    return "–" if v is None else (yes if v else no)


def render(recs: List[Dict[str, Any]]) -> str:
    rows = [stats(r) for r in recs]
    tried = [r for r in rows if r["first_tests"] is not None]
    reviewed = [r for r in rows if r["first_review"]]
    approved = [r for r in rows if r["rounds_to_approval"]]
    models = sorted({r["model"] for r in rows if r["model"]}) or ["global.amazon.ergo-1.0"]
    out = io.StringIO()
    w = out.write
    w("# Amazon Ergo 1.0 scoreboard\n\n")
    w(f"How Ergo did on every issue the board agent worked on. Code by `{', '.join(models)}`; independent review "
      "by Claude Opus 5.5 (read-only). Updated automatically when an agent run ends and on every merge to the "
      "default branch. Numbers come from the harness's own test runs and the reviewer's verdicts, not from "
      "the model's claims.\n\n")
    w("## Totals\n\n| Issues | Merged | First try: tests pass | First try: Opus approves | "
      "Avg Opus quality score (first → final) | Avg review rounds to approval | "
      "Avg blocker+major findings / issue | Human `/fix` requests |\n|---|---|---|---|---|---|---|---|\n")
    avg_rounds = f"{sum(r['rounds_to_approval'] for r in approved) / len(approved):.1f}" if approved else "–"
    serious = [r["findings"]["blocker"] + r["findings"]["major"] for r in reviewed]
    avg_serious = f"{sum(serious) / len(serious):.1f}" if serious else "–"
    firsts = [r["first_score"] for r in rows if r["first_score"] is not None]
    finals = [r["final_score"] for r in rows if r["final_score"] is not None]
    avg_score = (f"{sum(firsts) / len(firsts):.0f} → {sum(finals) / len(finals):.0f}" if firsts else "–")
    w(f"| {len(rows)} | {sum(1 for r in rows if r['outcome'] == 'merged')} | "
      f"{_pct(sum(1 for r in tried if r['first_tests']), len(tried))} | "
      f"{_pct(sum(1 for r in reviewed if r['first_review'] == 'approve'), len(reviewed))} | {avg_score} | {avg_rounds} | "
      f"{avg_serious} | {sum(r['human_fixes'] for r in rows)} |\n\n")
    w("## Per issue (newest first)\n\n| Issue | Use case | Outcome | First try: tests | First try: Opus | "
      "Opus score (first → final) | Rounds to approval | Findings B / M / m / n | `/fix` | Sub-tasks | Commits | "
      "Turns | Agent time | MR |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f = r["findings"]
        uc = f"`{r['usecase']}`" + (" (new)" if r["new_usecase"] else "")
        title = r["title"].replace("|", "\\|")[:70]
        issue = f"[#{r['issue']}]({r['url']}) {title}" if r["url"] else f"#{r['issue']} {title}"
        w(f"| {issue} | {uc} | {OUTCOME_ICON.get(r['outcome'], r['outcome'])} | {_yn(r['first_tests'])} | "
          f"{_yn(None if not r['first_review'] else r['first_review'] == 'approve', 'approve', 'changes')} | "
          f"{_score(r)} | {r['rounds_to_approval'] or '–'} | {f['blocker']} / {f['major']} / {f['minor']} / {f['nit']} | "
          f"{r['human_fixes']} | {r['subtasks_done']}/{r['subtasks_planned']} | {r['commits']} | {r['turns']} | "
          f"{r['minutes']} min | {'[MR](' + r['mr_url'] + ')' if r['mr_url'] else '–'} |\n")
    if not rows:
        w("| *no agent runs yet* | | | | | | | | | | | | | |\n")
    w("\n## How to read this\n\n"
      "- **First try: tests**: the harness re-ran the use case's `verify` commands after Ergo's first session "
      "and all passed.\n"
      "- **First try: Opus**: Claude Opus 5.5's first verdict on the merge request (`approve` or `changes`).\n"
      "- **Opus score**: Claude Opus 5.5's quality score out of 100 on its first and its last review. It's the "
      "average of five 1–5 scores (correctness, tests, scope and safety, code quality, docs) × 20, computed by "
      "the harness. Opus only reviews and scores: it never changes the code.\n"
      "- **Rounds to approval**: Opus review rounds until it approved (each extra round = Ergo fixed the "
      "findings and Opus reviewed again).\n"
      "- **Findings**: all Opus findings on the issue by severity: blocker / major / minor / nit.\n"
      "- **`/fix`**: follow-up requests from people (not counting the reviewer's own fix rounds).\n"
      "- **Sub-tasks / Commits / Turns**: planned vs completed sub-tasks, commits Ergo made, and model turns, "
      "summed over every run for the issue.\n"
      "- **Outcome**: merged, approved but not merged (auto-merge off or blocked), needs human (still not "
      "approved after the fix rounds), merge conflict (left to a human), draft (tests failed), failed (no "
      "change or an error), closed (MR closed without merging).\n"
      "- Raw data: `runs/<issue>.json` on this branch; also `scoreboard.csv`.\n")
    return out.getvalue()


CSV_FIELDS = ["issue", "title", "usecase", "new_usecase", "outcome", "first_tests", "first_review",
              "first_score", "final_score",
              "rounds_to_approval", "blocker", "major", "minor", "nit", "human_fixes", "retries",
              "subtasks_done", "subtasks_planned", "commits", "turns", "refused", "reverted", "minutes", "model",
              "url", "mr_url"]


def to_csv(recs: List[Dict[str, Any]]) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=CSV_FIELDS, extrasaction="ignore")
    w.writeheader()
    for r in recs:
        s = stats(r)
        w.writerow({**s, **s["findings"]})
    return out.getvalue()


def write(root: str) -> None:
    recs = load(root)
    with open(os.path.join(root, "SCOREBOARD.md"), "w") as fh:
        fh.write(render(recs))
    with open(os.path.join(root, "scoreboard.csv"), "w") as fh:
        fh.write(to_csv(recs))


if __name__ == "__main__":
    write(sys.argv[1] if len(sys.argv) > 1 else ".")
