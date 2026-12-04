"""PreToolUse guard for every Claude Code session (adapted from kaushalavardhanam .github/agentcore).

* Writes (Edit/Write/MultiEdit) only inside the issue's use-case scope (``usecase.may_write``).
* Bash only from an allowlist of read / test commands. No git commit/push, no network tools,
  no cloud CLIs, no command substitution, no output redirection.
* Use-case "human only" actions are refused by name (e.g. creating the real EKS cluster).

This is defence in depth, not a sandbox. The worker also reverts any out-of-scope change after
the session, the runtime role can only reach Ergo and one S3 prefix, and the GitLab token never
enters the runtime at all (the CI runner pushes).
"""

from __future__ import annotations

import os
import re
import shlex
from typing import Any, Callable, Dict, Optional

READ_TOOLS = ["Read", "Glob", "Grep", "Bash"]
WRITE_TOOLS = ["Edit", "Write", "MultiEdit"]
BLOCKED_TOOLS = ["WebFetch", "WebSearch", "Task", "Agent", "NotebookEdit"]

_BASH_READ = {"ls", "cat", "head", "tail", "wc", "grep", "rg", "find", "sort", "uniq",
              "pwd", "echo", "tree", "diff", "file", "stat", "true", "sed", "awk", "jq"}
_BASH_TEST = {"python", "python3", "pytest", "bash", "sh"}
_GIT_READ = {"status", "diff", "log", "show", "ls-files", "grep", "rev-parse", "blame"}
_FIND_UNSAFE = {"-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fls"}
_SEGMENT_SPLIT = re.compile(r"&&|\|\||;|\||\n")
_SUBSTITUTION = re.compile(r"`|\$\(|<\(|>\(")
# Human-only actions (billable / outward-facing). Matched anywhere in a Bash command.
HUMAN_ONLY = ("create_cluster", "teardown(", "who-really-runs-your-training-job.ipynb",
              "eksctl", "kubectl", "helm ", "aws ", "boto3.client(", "--real")


def check_bash(command: str) -> Optional[str]:
    if _SUBSTITUTION.search(command):
        return "command substitution is not allowed"
    if re.search(r"(^|[^>&0-9])>{1,2}(?!&)", command):
        return "output redirection is not allowed; edit files with the Edit/Write tools"
    for word in HUMAN_ONLY:
        if word in command:
            return f"{word.strip()!r} is human-only in this repo (billable or touches real AWS/Kubernetes)"
    for segment in _SEGMENT_SPLIT.split(command):
        segment = segment.strip()
        if not segment:
            continue
        try:
            words = shlex.split(segment)
        except ValueError:
            return f"could not parse {segment!r}"
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
            words = words[1:]
        if not words:
            continue
        head = os.path.basename(words[0])
        if head in ("cd", "timeout"):
            continue
        if head == "git":
            sub = next((w for w in words[1:] if not w.startswith("-")), "")
            if sub not in _GIT_READ:
                return f"git {sub} is not allowed (the CI runner commits and pushes)"
            continue
        if head == "find" and _FIND_UNSAFE.intersection(words):
            return "find with -exec/-delete is not allowed"
        if head == "sed" and any(w.startswith("-i") for w in words[1:]):
            return "sed -i is not allowed; edit files with the Edit tool"
        if head in ("python", "python3") and len(words) > 2 and words[1] == "-m" \
                and words[2] in ("pip", "venv", "ensurepip"):
            return "installing packages is not allowed; the image has the test dependencies"
        if head not in _BASH_READ | _BASH_TEST:
            return f"{head!r} is not on the Bash allowlist"
    return None


def check_tool(tool_name: str, tool_input: Dict[str, Any], *, cwd: str,
               may_write: Callable[[str], bool]) -> Optional[str]:
    """Deny reason for one tool call, or None to allow it."""
    if tool_name in BLOCKED_TOOLS:
        return f"{tool_name} is disabled"
    if tool_name in WRITE_TOOLS:
        target = tool_input.get("file_path") or tool_input.get("path") or ""
        rel = os.path.relpath(os.path.realpath(os.path.join(cwd, target)), os.path.realpath(cwd))
        if rel.startswith("..") or not may_write(rel):
            return (f"{rel} is outside this issue's scope; say in your summary what should change "
                    "there instead of editing it")
        return None
    if tool_name == "Bash":
        return check_bash(tool_input.get("command", ""))
    return None
