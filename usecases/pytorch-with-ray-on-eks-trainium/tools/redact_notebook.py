"""Redact a notebook so it can be committed WITH its outputs: no account ids or other identifying values.

    python3 tools/redact_notebook.py < run.ipynb > safe.ipynb     # the git clean filter (tools/setup_git_redaction.sh)
    python3 tools/redact_notebook.py --check part-*.ipynb          # exit 1 and list what would change
    python3 tools/redact_notebook.py --in-place run.ipynb

Standard library only, so git can run it with any python3. Your working copy keeps the real values; what git stores
(and therefore every remote, including the public copy) is redacted:

* the Settings cells go back to the builders' defaults: ``CREATE_CLUSTER = True``, ``TEARDOWN_AT_END = False``,
  ``PROFILE = "default"``, ``HYPERPOD_CLUSTER = ""``;
* absolute paths into this use case become ``~/pytorch-with-ray-on-eks-trainium/...`` (where a reader's clone is),
  so the published notebooks don't name the repository the copy was made from;
* everywhere (outputs, tracebacks, cell sources): AWS account ids (-> AWS's documentation id 111122223333), IAM
  user/role/session names in ARNs, AWS CLI profile names other than default, the EKS endpoint and OIDC ids, EC2/VPC resource ids, access keys, e-mail addresses,
  and your home directory.
"""

from __future__ import annotations

import json
import re
import sys

DOC_ACCOUNT = "111122223333"
PUBLIC_ACCOUNTS = {DOC_ACCOUNT, "763104351884"}        # + the AWS Deep Learning / Neuron container registry

SETTINGS = [   # (name, safe value): the value part of `NAME = value  # comment` is replaced, the comment kept
    ("CREATE_CLUSTER", "True"), ("TEARDOWN_AT_END", "False"), ("TEARDOWN_EXPLORER", "False"), ("PROFILE", '"default"'), ("HYPERPOD_CLUSTER", '""'),
]
# Only top-level assignments of a literal (`NAME = "x"  # ...`), never code like `    PROFILE = os.environ[...]`.
_SETTING = [(re.compile(rf'^({name}\s*=\s*)("[^"\n]*"|\'[^\'\n]*\'|True|False|-?\d+)(?=[ \t]*(?:#|$))', re.M), safe)
            for name, safe in SETTINGS]

_TEXT = [
    # before the home-directory rule: /Users/<anyone>/<any dirs>/pytorch-with-ray-on-eks-trainium -> ~/<that name>
    (re.compile(r"(?:/Users|/home)/[^/\s\"']+(?:/[^/\s\"']+)*?/(pytorch-with-ray-on-eks-trainium)(?=[/\s\"',:)]|$)"),
     r"~/\1"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<access-key>"),
    (re.compile(r"(?i)(aws_secret_access_key|aws_session_token)(\s*[=:]\s*)['\"]?[A-Za-z0-9/+=]{16,}['\"]?"),
     r"\1\2<redacted>"),
    (re.compile(r"(:assumed-role/)[^/\s\"']+/[^\s\"',]+"), r"\1<role>/<session>"),
    (re.compile(r"(:(?:user|role)/)[^\s\"',]+"), r"\1<name>"),
    (re.compile(r"\b[0-9A-F]{32}(\.[a-z]{2}\d+\.[a-z0-9-]+\.eks\.amazonaws\.com)"), r"<cluster-id>\1"),
    (re.compile(r"(oidc\.eks\.[a-z0-9-]+\.amazonaws\.com/id/)[0-9A-F]{32}"), r"\1<oidc-id>"),
    (re.compile(r"\b(i|vol|sg|subnet|vpc|eni|igw|nat|rtb|lt|eipalloc|acl|sir|fleet)-[0-9a-f]{8,17}\b"), r"\1-<id>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
    (re.compile(r"(/Users/|/home/)[^/\s\"']+"), r"\1<you>"),
]
_ACCOUNT = re.compile(r"(?<![\d.])\d{12}(?![\d.])")
# An AWS CLI profile name where it's printed: "profile    : x ->", "--profile x", "AWS_PROFILE=x", "profile 'x'",
# "PROFILE='x'", "created with 'x'". Prose ("the profile you set") is left alone: a name is only matched in these forms.
_PROFILE = re.compile(r"""((?:\bprofile {2,}: |--profile[ =]|AWS_PROFILE[=:] ?|\bprofile (?=['"])|PROFILE ?= ?(?=['"])|"""
                      r"""PROFILE=(?=\w)|created with (?=['"]))['"]?)([A-Za-z0-9][\w.@+-]*)""")


def redact_text(s: str) -> str:
    for rx, repl in _TEXT:
        s = rx.sub(repl, s)
    s = _PROFILE.sub(lambda m: m.group(0) if m.group(2) in ("default", "<profile>") else m.group(1) + "<profile>", s)
    return _ACCOUNT.sub(lambda m: m.group(0) if m.group(0) in PUBLIC_ACCOUNTS else DOC_ACCOUNT, s)


def safe_settings(src: str) -> str:
    """A cell's source with every setting in SETTINGS at its safe value (matching what the builders generate)."""
    for rx, safe in _SETTING:
        src = rx.sub(lambda m: m.group(1) + safe, src)
    return src


def _join(v):
    return "".join(v) if isinstance(v, list) else v


def _redact_value(v):
    if isinstance(v, str):
        return redact_text(v)
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return [redact_text(x) for x in v]
    return v


def redact(nb: dict) -> dict:
    for c in nb.get("cells", []):
        raw = c.get("source", "")
        src = _join(raw)
        if c.get("cell_type") == "code":
            src = safe_settings(src)
        src = redact_text(src)
        c["source"] = src.splitlines(keepends=True) if isinstance(raw, list) else src   # keep nbformat's shape
        for o in c.get("outputs", []):
            if "text" in o:
                o["text"] = _redact_value(o["text"])
            for key in ("ename", "evalue"):
                if key in o:
                    o[key] = redact_text(o[key])
            if "traceback" in o:
                o["traceback"] = [redact_text(t) for t in o["traceback"]]
            for mime, v in list(o.get("data", {}).items()):
                if mime.startswith("text/") or mime in ("application/json", "application/javascript"):
                    o["data"][mime] = _redact_value(v)
    return nb


def dumps(nb: dict) -> str:
    """nbformat's on-disk layout (1-space indent, sorted keys), so a redacted file diffs cleanly against an editor's."""
    return json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    if not argv:                                             # git clean filter: stdin -> stdout
        sys.stdout.write(dumps(redact(json.load(sys.stdin))))
        return 0
    mode, files = argv[0], argv[1:]
    if mode not in ("--check", "--in-place") or not files:
        print(__doc__, file=sys.stderr)
        return 2
    dirty = 0
    for f in files:
        raw = open(f, encoding="utf-8").read()
        nb = json.loads(raw)
        before = dumps(nb)
        after = dumps(redact(json.loads(raw)))
        if before != after:
            dirty += 1
            if mode == "--in-place":
                open(f, "w", encoding="utf-8").write(after)
                print(f"redacted {f}")
            else:
                old, new = before.splitlines(), after.splitlines()
                lines = [i for i, (o, n) in enumerate(zip(old, new), 1) if o != n]   # numbers only: never echo secrets
                print(f"{f}: would redact {len(lines)} line(s) of its JSON: {lines[:20]}")
    return 1 if dirty and mode == "--check" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
