"""Publish one use case from this monorepo to its own public Git repository.

    python ci/publish_usecase.py pytorch-with-ray-on-eks-trainium -m "Update panel 12"           # dry run
    python ci/publish_usecase.py pytorch-with-ray-on-eks-trainium -m "Update panel 12" --push

The monorepo (GitLab) stays the source of truth. This exports ``usecases/<name>/`` exactly as committed at
``--ref`` (default HEAD; uncommitted edits are never published), minus ``usecase.yaml: publish.exclude``, into a
clone of ``publish.repo`` kept in ``.publish/<name>/``, and makes one commit there. The public history is those
commits only: no monorepo history, no internal commit messages.

Before committing it scans the export and refuses on anything that shouldn't go public (internal hosts,
the board agent, account ids other than AWS's documented ones). Commits use your GitHub noreply address unless
you pass --email.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from fnmatch import fnmatch
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
# Public, documented account ids: AWS's documentation placeholders (tests use them as fake values) and the AWS
# Neuron DLC registry.
ALLOWED_ACCOUNTS = {"111122223333", "123456789012", "444455556666", "763104351884"}
DOCUMENTED_KEYS = {"AKIAIOSFODNN7EXAMPLE"}        # AWS's documented example access key id
BLOCK = [
    (re.compile(r"aws\.dev|gitlab|a2z\.com|midway|isengard|corp\.amazon|\b(?:w|code|quip-amazon|sim|t)\.amazon\.com",
                re.I), "internal host"),
    (re.compile(r"\bErgo\b|board[- ]agent|board-driven|AgentCore", re.I), "board-agent reference"),
    (re.compile(r"docs/misc"), "private docs path"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|gh[opsu]_[A-Za-z0-9]{30,}|glpat-|"
                r"secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{40}", re.I), "credential"),
]


def git(*args: str, cwd: Path = ROOT, **kw) -> subprocess.CompletedProcess:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, **kw)
    if p.returncode:
        raise SystemExit(f"git {' '.join(args)} failed in {cwd}:\n{p.stderr.strip()}")
    return p


def export(name: str, ref: str, exclude: list[str]) -> dict[str, bytes]:
    """{relative path: bytes} of usecases/<name> at ref, minus the excluded globs."""
    prefix = f"usecases/{name}/"
    tar = subprocess.run(["git", "archive", "--format=tar", ref, prefix], cwd=ROOT, capture_output=True)
    if tar.returncode:
        raise SystemExit(f"git archive {ref} {prefix} failed: {tar.stderr.decode().strip()}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            rel = m.name[len(prefix):]
            if any(fnmatch(rel, g) or rel.startswith(g.rstrip("/") + "/") for g in exclude):
                continue
            files[rel] = t.extractfile(m).read()
    return files


def scan(files: dict[str, bytes]) -> list[str]:
    problems = []
    for rel, data in files.items():
        if b"\0" in data[:4096]:          # binary (the panel art): nothing to grep
            continue
        text = data.decode("utf-8", "replace")
        for n, line in enumerate(text.splitlines(), 1):
            if rel != "README.md" and re.search(r"medium\.com", line, re.I):
                problems.append(f"{rel}:{n}: Medium link outside README.md: {line.strip()[:120]}")   # README may link the
            for rx, why in BLOCK:                                                                       # published post
                if rx.search(line if why != "credential" else
                             re.sub("|".join(DOCUMENTED_KEYS), "", line)):
                    problems.append(f"{rel}:{n}: {why}: {line.strip()[:120]}")
            for acct in re.findall(r"(?<![\d.])\d{12}(?![\d.])", line):
                if acct not in ALLOWED_ACCOUNTS:
                    problems.append(f"{rel}:{n}: 12-digit number (account id?): {acct}")
    return problems


def noreply_email() -> str:
    try:
        u = json.loads(subprocess.run(["gh", "api", "user"], capture_output=True, text=True, check=True).stdout)
        return f"{u['id']}+{u['login']}@users.noreply.github.com"
    except (OSError, subprocess.CalledProcessError, KeyError, json.JSONDecodeError):
        raise SystemExit("can't look up your GitHub noreply address (gh not logged in?): pass --email")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", help="the folder under usecases/")
    ap.add_argument("-m", "--message", required=True, help="commit message in the public repo")
    ap.add_argument("--ref", default="HEAD", help="monorepo commit to publish (default HEAD)")
    ap.add_argument("--email", help="commit email in the public repo (default: your GitHub noreply address)")
    ap.add_argument("--push", action="store_true", help="push the commit (default: dry run, show what changes)")
    a = ap.parse_args()

    manifest = yaml.safe_load((ROOT / "usecases" / a.name / "usecase.yaml").read_text())
    pub = manifest.get("publish") or {}
    if not pub.get("repo"):
        raise SystemExit(f"usecases/{a.name}/usecase.yaml has no publish.repo")
    branch = pub.get("branch", "main")
    files = export(a.name, a.ref, pub.get("exclude", []))
    if problems := scan(files):
        print("refusing to publish; fix these (or extend ALLOWED_ACCOUNTS / publish.exclude):", *problems, sep="\n  ")
        return 1

    work = ROOT / ".publish" / a.name
    if not (work / ".git").exists():
        work.parent.mkdir(exist_ok=True)
        git("clone", pub["repo"], str(work))
    git("fetch", "origin", cwd=work)
    if git("ls-remote", "--heads", "origin", branch, cwd=work).stdout.strip():
        git("checkout", "-B", branch, f"origin/{branch}", cwd=work)
    else:   # empty repository: start the branch from nothing (drops an earlier dry run's unpushed commit)
        git("symbolic-ref", "HEAD", f"refs/heads/{branch}", cwd=work)
        git("update-ref", "-d", f"refs/heads/{branch}", cwd=work)
        git("read-tree", "--empty", cwd=work)
    for p in work.iterdir():
        if p.name != ".git":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    for rel, data in files.items():
        dst = work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        mode = 0o755 if rel.endswith(".sh") or data.startswith(b"#!") else 0o644
        dst.chmod(mode)
    git("add", "-A", cwd=work)
    if not git("status", "--porcelain", cwd=work).stdout.strip():
        print(f"nothing to publish: {pub['repo']} already matches usecases/{a.name} at {a.ref}")
        return 0
    email = a.email or noreply_email()
    name = git("config", "user.name").stdout.strip()
    git("-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-q", "-m", a.message, cwd=work)
    print(git("show", "--stat", "--format=%h %an <%ae>%n%n%B", "HEAD", cwd=work).stdout)
    if not a.push:
        print(f"dry run: committed in {work.relative_to(ROOT)} only. Re-run with --push to publish to {pub['repo']}.")
        return 0
    git("push", "-u", "origin", f"HEAD:{branch}", cwd=work)
    print(f"pushed to {pub['repo']} ({branch})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
