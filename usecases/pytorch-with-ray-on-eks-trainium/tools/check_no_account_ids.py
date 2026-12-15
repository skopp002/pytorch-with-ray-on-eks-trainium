"""Refuse a commit that carries an AWS account id (git pre-commit hook; also runnable by hand).

    python3 tools/check_no_account_ids.py            # checks what's staged; exit 1 lists file:line, never the value

Two checks on every staged text file (standard library only, so git can run it with any python3):
* **your account ids**, from this use case's ``.state/aws/settings.json`` (written when the notebook creates a
  cluster) plus ``COMIC_FORBIDDEN_ACCOUNTS`` (comma-separated), anywhere in the repository;
* **any 12-digit number** in this use case's notebooks other than the public ones the redaction filter keeps, which
  catches a notebook staged without the filter (``tools/setup_git_redaction.sh`` not run in this clone).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tools.redact_notebook import PUBLIC_ACCOUNTS  # noqa: E402

_TWELVE = re.compile(r"(?<![\d.])\d{12}(?![\d.])")


def own_accounts() -> set[str]:
    accounts = {a.strip() for a in os.environ.get("COMIC_FORBIDDEN_ACCOUNTS", "").split(",") if a.strip()}
    saved = HERE / ".state" / "aws" / "settings.json"
    if saved.exists():
        acct = json.loads(saved.read_text()).get("account")
        if acct:
            accounts.add(str(acct))
    return accounts - PUBLIC_ACCOUNTS


def problems(path: str, text: str, accounts: set[str], usecase_prefix: str) -> list[str]:
    """``path:line: why`` for each line that leaks an account id (the id itself is never included)."""
    out = []
    strict = path.endswith(".ipynb") and path.startswith(usecase_prefix)
    for n, line in enumerate(text.splitlines(), 1):
        if any(a in line for a in accounts):
            out.append(f"{path}:{n}: your AWS account id")
        elif strict and any(m not in PUBLIC_ACCOUNTS for m in _TWELVE.findall(line)):
            out.append(f"{path}:{n}: a 12-digit number (account id?) in a notebook: is the redaction filter set up?")
    return out


def main() -> int:
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    prefix = os.path.relpath(HERE, top).replace(os.sep, "/") + "/"
    names = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], cwd=top,
                           capture_output=True, text=True, check=True).stdout.split("\0")
    accounts, found = own_accounts(), []
    for name in filter(None, names):
        blob = subprocess.run(["git", "show", f":{name}"], cwd=top, capture_output=True).stdout   # what gets committed
        if b"\0" in blob:
            continue                                                                         # binary (images)
        found += problems(name, blob.decode("utf-8", "replace"), accounts, prefix)
    if found:
        print("commit refused: AWS account ids in staged files (git add again after fixing):", *found, sep="\n  ",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
