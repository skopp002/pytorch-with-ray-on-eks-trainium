"""Run the Ergo LiteLLM proxy inside the AgentCore container (the Ergo sample's setup, headless).

Claude Code speaks the Anthropic Messages API. LiteLLM (127.0.0.1 only) translates it to Bedrock's
OpenAI-compatible Responses API for ``global.amazon.ergo-1.0``. Auth is a short-term Bedrock API
key minted locally from the runtime execution role's credentials and renewed every 30 minutes by
``ergo_litellm_hooks.py`` (vendored from aws-samples/amazon-ai-samples/Ergo). No long-term key exists.

Source of the setup: https://github.com/aws-samples/amazon-ai-samples/tree/main/Ergo
(``scripts/claude-ergo.sh``: same config, same port, same Claude Code env).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Dict, Optional

logger = logging.getLogger(__name__)

PORT = int(os.environ.get("ERGO_PROXY_PORT", "4747"))
BASE_URL = f"http://127.0.0.1:{PORT}"
MODEL = os.environ.get("ERGO_MODEL_ID", "global.amazon.ergo-1.0")
REGION = os.environ.get("ERGO_REGION") or os.environ.get("AWS_REGION") or "us-west-2"
EFFORT = os.environ.get("ERGO_REASONING_EFFORT", "medium")
CONTEXT_WINDOW = 1_000_000      # Ergo 1.0's window; Claude Code doesn't know this model
OUTPUT_CAP = 32_000             # per response; the quota reserves the full cap on every request
STATE = os.environ.get("ERGO_STATE_DIR", "/tmp/ergo")

# TEST-ONLY fallback, off by default. The CI variable ERGO_FALLBACK_MODEL asks for it per job; the runtime
# honours it only if it equals ERGO_FALLBACK_ALLOWED, the one model deploy.sh --fallback-model allowed (and
# granted in IAM). Even then Ergo is tried first, and the fallback serves only if Bedrock refuses Ergo. The
# model that actually ran is recorded on the result, the MR and the scoreboard.
ALLOWED_FALLBACK = os.environ.get("ERGO_FALLBACK_ALLOWED", "").strip()


def fallback_for(requested: str) -> str:
    """The fallback model a job may use: what CI asked for, if the deploy allowed exactly that ('' = none)."""
    requested = (requested or "").strip()
    if requested.lower() in ("", "0", "off", "false", "no", "none"):
        return ""
    if requested != ALLOWED_FALLBACK:
        logger.warning("Ignoring fallback %r: this runtime allows only %r", requested, ALLOWED_FALLBACK or "none")
        return ""
    return requested
FALLBACK_LIMITS = (160_000, 8_192)   # DeepSeek V3.2 on Bedrock: 164K context, 8K output
HERE = os.path.dirname(os.path.abspath(__file__))

# Anything that would let Claude Code send a request around the proxy.
BYPASS_VARS = ("CLAUDE_CODE_USE_BEDROCK", "AWS_BEARER_TOKEN_BEDROCK", "ANTHROPIC_API_KEY",
               "CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_BEDROCK_BASE_URL")

# Claude Code always asks for MODEL; in fallback mode that name is routed to the fallback model.
# Not openai/: LiteLLM sends Anthropic Messages for openai/ models to the Responses API, which Bedrock serves
# for Ergo but not for DeepSeek ("does not support the '/openai/v1/responses' API"). bedrock/converse/ works
# for any Bedrock text model and takes the same short-term API key (sent as a Bearer token; the hook refreshes it).
FALLBACK_YAML = """model_list:
  - model_name: {model}
    litellm_params:
      model: bedrock/converse/{fallback}
      aws_region_name: os.environ/ERGO_REGION
      api_key: os.environ/ERGO_BEDROCK_TOKEN

litellm_settings:
  drop_params: true
  turn_off_message_logging: true
  callbacks: ergo_litellm_hooks.proxy_handler_instance

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
"""

LITELLM_YAML = """model_list:
  - model_name: {model}
    litellm_params:
      model: openai/{model}
      api_base: os.environ/ERGO_BEDROCK_BASE_URL
      api_key: os.environ/ERGO_BEDROCK_TOKEN
      extra_body:
        reasoning:
          effort: {effort}

litellm_settings:
  drop_params: true
  turn_off_message_logging: true
  callbacks: ergo_litellm_hooks.proxy_handler_instance

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
"""


def limits(active: str = MODEL) -> Dict[str, str]:
    context, output = (CONTEXT_WINDOW, OUTPUT_CAP) if active == MODEL else FALLBACK_LIMITS
    return {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(output)}


def bedrock_base_url() -> str:
    return f"https://bedrock-runtime.{REGION}.amazonaws.com/openai/v1"


def ergo_rejected(token: str, timeout: float = 60) -> str:
    """Why Bedrock refuses Ergo for this account ('' if it answers). One tiny Responses API call.

    Only a definite refusal (HTTP 400/403/404, e.g. "The provided model identifier is invalid") counts.
    Throttling, 5xx and network errors keep Ergo, so a transient error never switches models.
    """
    body = json.dumps({"model": MODEL, "input": "Reply with OK.", "max_output_tokens": 16}).encode()
    req = urllib.request.Request(f"{bedrock_base_url()}/responses", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout):
            return ""
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 403, 404):
            return f"HTTP {exc.code}: {exc.read()[:300].decode(errors='replace')}"
    except Exception as exc:  # noqa: BLE001 - not a refusal
        logger.warning("Ergo probe failed (%s); keeping Ergo", type(exc).__name__)
    return ""


def claude_env(proxy_key: str) -> Dict[str, str]:
    """Environment for the Claude Code CLI: every model slot -> Ergo via the local proxy."""
    return {
        "CLAUDE_CODE_USE_BEDROCK": "0",
        "ANTHROPIC_BASE_URL": BASE_URL,
        "ANTHROPIC_AUTH_TOKEN": proxy_key,
        "ANTHROPIC_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
        "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
        "CLAUDE_CODE_SUBAGENT_MODEL": MODEL,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        **limits(MODEL),
        "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1",
    }


def claude_settings() -> Dict:
    # Only keys the CLI validates as written: an invalid value makes it exit 1 at startup. There is no
    # fallback model to switch off (that is a --fallback-model flag we never pass), and IAM allows Ergo only.
    return {"model": MODEL, "availableModels": [MODEL]}


class ErgoProxy:
    """Starts LiteLLM once per container and restarts it if it dies."""

    def __init__(self) -> None:
        self.key = "sk-" + secrets.token_hex(24)
        self.proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self.settings_path = os.path.join(STATE, "claude-settings.json")
        self.output: deque = deque(maxlen=60)   # last lines LiteLLM printed, for error messages
        self.last_error = ""                    # why the last health probe failed
        self.fallback = ""                      # the fallback this job may use (fallback_for); '' = Ergo only
        self.active = MODEL                     # the model LiteLLM really serves (fallback only if Ergo refused)
        self.fallback_reason = ""

    def use_fallback(self, model: str) -> None:
        """Set this job's fallback ('' = off). A change restarts LiteLLM so the next ensure() decides again."""
        with self._lock:
            if model != self.fallback:
                self.fallback = model
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.terminate()
                    self.proc.wait(10)
                self.proc = None

    def _write_files(self) -> None:
        os.makedirs(STATE, mode=0o700, exist_ok=True)
        with open(os.path.join(STATE, "litellm.yaml"), "w") as fh:
            if self.active == MODEL:
                fh.write(LITELLM_YAML.format(model=MODEL, effort=EFFORT))
            else:
                fh.write(FALLBACK_YAML.format(model=MODEL, fallback=self.active))
        with open(os.path.join(STATE, "ergo_litellm_hooks.py"), "w") as fh:
            fh.write(open(os.path.join(HERE, "ergo_litellm_hooks.py")).read())
        with open(self.settings_path, "w") as fh:
            json.dump(claude_settings(), fh)

    def _start(self, token: Optional[str] = None, probe: bool = True) -> None:
        if token is None:
            from aws_bedrock_token_generator import provide_token  # local signing, no network
            token = provide_token(region=REGION)
        self.active, self.fallback_reason = MODEL, ""
        if self.fallback and probe:
            reason = ergo_rejected(token)
            if reason:
                self.active, self.fallback_reason = self.fallback, reason
                logger.warning("TEST FALLBACK: Bedrock refused %s (%s); serving %s instead", MODEL, reason, self.fallback)
        self._write_files()
        env = {k: v for k, v in os.environ.items() if k not in BYPASS_VARS}
        env.update({
            "ERGO_BEDROCK_BASE_URL": bedrock_base_url(),
            "ERGO_BEDROCK_TOKEN": token,
            "ERGO_REGION": REGION,
            "LITELLM_MASTER_KEY": self.key,
            "PYTHONPATH": STATE,
            # Smallest surface: no admin UI, no docs pages, no price-list download.
            "DISABLE_ADMIN_UI": "True", "NO_DOCS": "True", "NO_REDOC": "True",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        })
        litellm = os.path.join(os.path.dirname(sys.executable), "litellm")
        self.proc = subprocess.Popen(
            [litellm, "--config", os.path.join(STATE, "litellm.yaml"),
             "--host", "127.0.0.1", "--port", str(PORT)],
            cwd=STATE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.output.clear()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        logger.info("Started Ergo proxy (pid %s) on %s for %s in %s", self.proc.pid, BASE_URL, self.active, REGION)

    def _pump(self, proc: subprocess.Popen) -> None:
        """Copy LiteLLM's output to our log (CloudWatch) and keep the tail for error messages."""
        for line in proc.stdout:
            sys.stdout.write(line)
            self.output.append(line.rstrip())

    def _why(self) -> str:
        tail = "\n".join(list(self.output)[-25:]) or "(no output)"
        return f"last health check: {self.last_error or 'none'}\nLiteLLM output (tail):\n{tail}"

    def healthy(self) -> bool:
        req = urllib.request.Request(f"{BASE_URL}/v1/models",
                                     headers={"Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                body = resp.read().decode()
                self.last_error = "" if MODEL in body else f"{MODEL} not in /v1/models: {body[:300]}"
                return not self.last_error
        except urllib.error.HTTPError as exc:     # up, but broken: keep what it said
            self.last_error = f"HTTP {exc.code}: {exc.read()[:500].decode(errors='replace')}"
        except Exception as exc:  # noqa: BLE001 - not listening yet
            self.last_error = f"{type(exc).__name__}: {exc}"
        return False

    def ensure(self, timeout: float = 180, token: Optional[str] = None, probe: bool = True) -> None:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start(token, probe)
            deadline = time.time() + timeout
            while time.time() < deadline:
                if self.healthy():
                    return
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Ergo proxy exited with code {self.proc.returncode}\n{self._why()}")
                time.sleep(2)
            raise RuntimeError(f"Ergo proxy did not become healthy in {timeout:.0f}s\n{self._why()}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)


def selftest() -> None:
    """Image build check: LiteLLM must start and serve /v1/models (no AWS call, a dummy Bedrock key).

    Catches a broken dependency set at build time instead of on the first issue (e.g. a new
    opentelemetry release that broke FastAPI's request telemetry, and every proxy request with it).
    """
    proxy = ErgoProxy()
    try:
        proxy.ensure(timeout=150, token="selftest-not-a-real-key", probe=False)
        print(f"ergo proxy selftest ok: {MODEL} served on {BASE_URL}")
    finally:
        proxy.stop()


if __name__ == "__main__" and sys.argv[1:] == ["--selftest"]:
    selftest()
