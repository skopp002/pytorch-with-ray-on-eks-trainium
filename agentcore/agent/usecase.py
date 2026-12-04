"""Use-case awareness: which folder an issue belongs to, and which files the agent may touch.

Every use case lives in ``usecases/<name>/`` with a ``usecase.yaml`` (scope, verify commands,
budget) and an ``AGENT.md`` (rules for the agent). This module is the only place that reads
them, so adding a use case needs no backend change.

Issue -> use case:   label ``usecase:<name>``, else a ``usecase: <name>`` line in the body,
                     else the only use case in the repo.
Issue -> panel/param: label ``<param>:<value>``, else a ``<param>: <value>`` line in the body
                     (``param`` is ``usecase.yaml: issue_param``, e.g. ``panel``).
"""

from __future__ import annotations

import fnmatch
import os
import posixpath
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import yaml

USECASES_DIR = "usecases"


@dataclass
class UseCase:
    name: str
    root: str                      # repo-relative folder, e.g. usecases/pytorch-with-ray-on-eks-trainium
    manifest: Dict
    agent_md: str = ""
    param: Optional[str] = None    # value of issue_param for this issue (e.g. "07"), if any
    allowed: List[str] = field(default_factory=list)   # repo-relative globs the agent may write
    never: List[str] = field(default_factory=list)     # repo-relative globs it may never write

    @property
    def verify(self) -> List[Dict]:
        return list(self.manifest.get("verify") or [])

    @property
    def setup(self) -> List[str]:
        return list((self.manifest.get("test_env") or {}).get("setup") or [])

    @property
    def max_turns(self) -> int:
        return int(self.manifest.get("max_turns", 60))


def list_usecases(repo: str) -> List[str]:
    base = os.path.join(repo, USECASES_DIR)
    if not os.path.isdir(base):
        return []
    return sorted(d for d in os.listdir(base)
                  if os.path.isfile(os.path.join(base, d, "usecase.yaml")))


def _from_labels_or_body(key: str, labels: Sequence[str], body: str) -> Optional[str]:
    for label in labels or ():
        k, sep, v = label.partition(":")
        if sep and k.strip().lower() == key.lower() and v.strip():
            return v.strip()
    m = re.search(rf"(?im)^\s*{re.escape(key)}\s*:\s*`?([A-Za-z0-9_.\-]+)`?\s*$", body or "")
    return m.group(1) if m else None


def _norm(root: str, pattern: str) -> str:
    """Repo-relative glob for a pattern written relative to the use-case root."""
    return posixpath.normpath(posixpath.join(root, pattern))


def resolve(repo: str, labels: Sequence[str], body: str) -> UseCase:
    names = list_usecases(repo)
    name = _from_labels_or_body("usecase", labels, body)
    if name is None:
        if len(names) != 1:
            raise ValueError(f"issue names no use case (label `usecase:<name>`); repo has {names}")
        name = names[0]
    if name not in names:
        raise ValueError(f"unknown use case {name!r}; repo has {names}")
    root = f"{USECASES_DIR}/{name}"
    with open(os.path.join(repo, root, "usecase.yaml")) as fh:
        manifest = yaml.safe_load(fh) or {}
    agent_md_path = os.path.join(repo, root, "AGENT.md")
    agent_md = open(agent_md_path).read() if os.path.isfile(agent_md_path) else ""

    param_key = manifest.get("issue_param")
    param = _from_labels_or_body(param_key, labels, body) if param_key else None
    if param is not None and not re.fullmatch(r"[A-Za-z0-9_.\-]+", param):
        raise ValueError(f"bad {param_key} value {param!r}")

    scope = manifest.get("scope") or {}
    patterns = list(scope.get("shared") or [])
    if param is not None:
        patterns += [p.replace("{" + param_key + "}", param) for p in scope.get("per_panel") or []]
    else:
        # No panel given: the whole use-case folder (minus `never`).
        patterns.append("**")
    uc = UseCase(name=name, root=root, manifest=manifest, agent_md=agent_md, param=param)
    uc.allowed = [_norm(root, p) for p in patterns]
    uc.never = [_norm(root, p) for p in scope.get("never") or []] + [
        "docs/misc/**", ".git/**", ".gitlab-ci.yml", "ci/**", "agentcore/**", ".github/**"]
    return uc


def _match(path: str, globs: Sequence[str]) -> bool:
    # fnmatch's "*" already crosses "/", so "a/**" == "a/*" == everything under a/.
    return any(fnmatch.fnmatchcase(path, g.replace("**", "*")) or path == g.rstrip("/*")
               for g in globs)


def may_write(uc: UseCase, path: str) -> bool:
    """True if the repo-relative ``path`` is inside this issue's scope."""
    path = posixpath.normpath(path)
    if path.startswith("../") or path.startswith("/"):
        return False
    return _match(path, uc.allowed) and not _match(path, uc.never)


def verify_commands(uc: UseCase) -> List[Dict]:
    """verify entries that apply to this issue (``when: <param value>`` entries only for that value)."""
    out = []
    for entry in uc.verify:
        when = entry.get("when")
        if when is None or (uc.param is not None and str(when) == str(uc.param)):
            out.append(entry)
    return out
