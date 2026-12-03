"""Run a panel's script from the notebook, against the laptop stack only."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

from . import laptop

ROOT = laptop.ROOT
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Ray's own start-up chatter; the panels' lines are what the reader should see.
_NOISE = re.compile(r"(INFO (worker|packaging|dashboard_sdk|job_manager|util|usage_lib)\.py|"
                    r"Connecting to existing Ray cluster|Connected to Ray cluster|View the dashboard|"
                    r"Started a local Ray instance|FutureWarning|warnings\.warn|DeprecationWarning|"
                    r"^\s*$|Tip: In the next release|pid=\d+\) \s*$|"
                    r"\[repeated \d+x across cluster\]|Could not import transformers|"
                    r"^W\d{4} [\d:.]+ \d+ .*(redirects|run)\.py:\d+\])")


def sh(cmd: Sequence[str] | str, *, keep: Optional[Iterable[str]] = None, timeout: int = 900,
       check: bool = True, quiet: bool = False, env: Optional[dict] = None) -> str:
    """Run ``cmd`` (a panel script path, or argv) with the laptop env; stream filtered output.

    ``keep``: only print lines matching one of these regexes (everything is
    still returned). ``env``: defaults to the laptop stack's isolated env; the
    real-AWS notebook passes ``comic.realaws.env(settings)``. Raises if the command fails or never prints SUCCESS when
    ``check`` is true.
    """
    if isinstance(cmd, str):
        cmd = [cmd]
    cmd = list(cmd)
    if cmd[0].endswith(".py"):
        cmd = [str(laptop.BIN / "python"), str(ROOT / cmd[0]), *cmd[1:]]
    elif cmd[0].endswith(".sh"):
        cmd = ["bash", str(ROOT / cmd[0]), *cmd[1:]]
    pats = [re.compile(k) for k in (keep or [])]
    t0, lines, recent = time.time(), [], []
    p = subprocess.Popen(cmd, cwd=ROOT, env=env if env is not None else laptop.env(), text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    try:
        for raw in p.stdout:
            line = _ANSI.sub("", raw.rstrip("\n"))
            lines.append(line)
            if quiet or _NOISE.search(line):
                continue
            if pats and not any(x.search(line) for x in pats):
                continue
            # On a laptop every Ray node tails the same log directory, so each
            # worker line arrives once per node: print it once.
            if line in recent:
                continue
            recent = (recent + [line])[-64:]
            print(line, flush=True)
        p.wait(timeout=timeout)
    finally:
        if p.poll() is None:
            p.kill()
    out = "\n".join(lines)
    if not quiet:
        script = next((c for c in cmd if c.endswith((".py", ".sh"))), cmd[0])
        print(f"-- {Path(script).name}: exit {p.returncode}, "
              f"{time.time() - t0:.0f}s")
    if check and (p.returncode or "SUCCESS" not in out):
        tail = "\n".join(lines[-40:])
        raise RuntimeError(f"{' '.join(cmd)} failed (exit {p.returncode}). Last lines:\n{tail}")
    return out
