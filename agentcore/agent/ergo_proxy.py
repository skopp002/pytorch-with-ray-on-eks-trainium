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
import urllib.request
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
HERE = os.path.dirname(os.path.abspath(__file__))

# Anything that would let Claude Code send a request around the proxy.
BYPASS_VARS = ("CLAUDE_CODE_USE_BEDROCK", "AWS_BEARER_TOKEN_BEDROCK", "ANTHROPIC_API_KEY",
               "CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_BEDROCK_BASE_URL")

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
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(CONTEXT_WINDOW),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(OUTPUT_CAP),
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

    def _write_files(self) -> None:
        os.makedirs(STATE, mode=0o700, exist_ok=True)
        with open(os.path.join(STATE, "litellm.yaml"), "w") as fh:
            fh.write(LITELLM_YAML.format(model=MODEL, effort=EFFORT))
        with open(os.path.join(STATE, "ergo_litellm_hooks.py"), "w") as fh:
            fh.write(open(os.path.join(HERE, "ergo_litellm_hooks.py")).read())
        with open(self.settings_path, "w") as fh:
            json.dump(claude_settings(), fh)

    def _start(self) -> None:
        from aws_bedrock_token_generator import provide_token  # local signing, no network

        self._write_files()
        env = {k: v for k, v in os.environ.items() if k not in BYPASS_VARS}
        env.update({
            "ERGO_BEDROCK_BASE_URL": f"https://bedrock-runtime.{REGION}.amazonaws.com/openai/v1",
            "ERGO_BEDROCK_TOKEN": provide_token(region=REGION),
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
            cwd=STATE, env=env, stdout=sys.stdout, stderr=sys.stderr)
        logger.info("Started Ergo proxy (pid %s) on %s for %s in %s", self.proc.pid, BASE_URL, MODEL, REGION)

    def healthy(self) -> bool:
        req = urllib.request.Request(f"{BASE_URL}/v1/models",
                                     headers={"Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                return MODEL in resp.read().decode()
        except Exception:  # noqa: BLE001 - not up yet
            return False

    def ensure(self, timeout: float = 180) -> None:
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            deadline = time.time() + timeout
            while time.time() < deadline:
                if self.healthy():
                    return
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Ergo proxy exited with code {self.proc.returncode}")
                time.sleep(2)
            raise RuntimeError("Ergo proxy did not become healthy")
