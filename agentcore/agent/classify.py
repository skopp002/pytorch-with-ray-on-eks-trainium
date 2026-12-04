"""Route an issue to a use case with Ergo (read-only), when the issue doesn't name one.

Runs in the CODER runtime (Ergo only). Input: the base-branch snapshot (``usecases/*``), the issue, and
the use cases still being created in open agent MRs/PRs (sent by ci/board_poll.py, which can see the
remote). Ergo reads the READMEs and picks one, or proposes a new folder name.

Output: output/result.json = {"status": "classified", "usecase": "<slug>", "new": bool, "reason": ...}
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List

import usecase
import worker

logger = logging.getLogger(__name__)

TURNS = int(os.environ.get("CLASSIFY_MAX_TURNS", "15"))

RULES = """You are ROUTING one issue to a use case of this repository. Do NOT edit any file.
Every use case is a folder usecases/<name>/ (the candidates are listed in the prompt; you may read them).
Pick an EXISTING use case when the issue extends, fixes or documents it, even if it uses other words.
Propose a NEW one only when the issue is a different solution. A new name is 2-5 lower-case words joined
by hyphens that describe the solution (e.g. cloudfront-sample-app), never an issue number.
End your reply exactly like this:
BEGIN_USECASE
{"usecase": "<name>", "new": true | false, "reason": "one sentence"}
END_USECASE"""


def parse(text: str, known: List[str]) -> Dict[str, Any]:
    m = re.search(r"BEGIN_USECASE\s*(\{.*?\})\s*END_USECASE", text or "", re.S)
    if not m:
        raise ValueError("no BEGIN_USECASE/END_USECASE block")
    v = json.loads(m.group(1))
    name = usecase.slug(str(v.get("usecase", "")))
    # Trust the folder list over the model's "new" flag.
    return {"usecase": name, "new": name not in known, "reason": str(v.get("reason", ""))[:500]}


def build_prompt(job: Dict[str, Any], candidates: List[Dict[str, str]]) -> str:
    listing = "\n\n".join(f"### {c['name']}\n{c.get('title') or ''}\n{c.get('readme') or ''}".strip()
                          for c in candidates) or "(none yet)"
    return (f"Issue #{job['issue_iid']}: {job['title']}\n\n{job.get('body') or '(no description)'}\n\n"
            f"---\nUse cases:\n\n{listing}\n")


def run(job: Dict[str, Any], *, fetch: Callable[[str, str], None], put: Callable[[str, str], None],
        make_runner: Callable[..., Any]) -> Dict[str, Any]:
    jid = job["job_id"]
    base = os.path.join(worker.WORK, jid)
    os.makedirs(base, exist_ok=True)
    result: Dict[str, Any] = {"job_id": jid, "status": "error"}
    try:
        fetch("input/repo.tar.gz", os.path.join(base, "repo.tar.gz"))
        repo = worker.prepare_repo(os.path.join(base, "repo.tar.gz"), os.path.join(base, "repo"))
        candidates = usecase.describe(repo)
        have = {c["name"] for c in candidates}
        for b in job.get("branch_usecases") or []:   # being created in an open MR, not merged yet
            if b.get("name") and b["name"] not in have:
                candidates.append({"name": b["name"], "title": b.get("title", ""),
                                   "readme": "(being created in an open merge request, not merged yet)"})
        session = make_runner(repo, lambda p: False, {}).run(
            build_prompt(job, candidates), system_append=RULES, max_turns=TURNS)
        result.update(parse(session.text, [c["name"] for c in candidates]), status="classified")
    except Exception as exc:  # noqa: BLE001 - the runner reports it on the issue
        logger.exception("classify %s failed", jid)
        result["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    finally:
        path = os.path.join(base, "result.json")
        with open(path, "w") as fh:
            json.dump(result, fh, indent=1)
        put(path, "output/result.json")
    return result
