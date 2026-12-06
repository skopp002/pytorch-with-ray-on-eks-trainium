"""One headless Claude Code session (Claude Agent SDK) against Ergo, guarded.

Adapted from kaushalavardhanam .github/agentcore/agent/claude_runner.py. The difference is that
inference goes to Ergo through the local LiteLLM proxy (``ergo_proxy``) instead of Claude on
Bedrock, and writes are scoped by the issue's use case instead of a declared file list.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import ergo_proxy
import guard

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    ok: bool
    subtype: str
    text: str = ""
    turns: int = 0
    denied: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def bedrock_claude_env(model: str) -> Dict[str, str]:
    """The REVIEWER's backend: Claude on Bedrock directly (Opus 5.5), never Ergo, never a proxy."""
    if ".anthropic.claude-" not in model:
        raise ValueError(f"reviewer model {model!r} is not a Claude model")
    return {"CLAUDE_CODE_USE_BEDROCK": "1", "ANTHROPIC_MODEL": model, "ANTHROPIC_SMALL_FAST_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model, "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model, "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "AWS_REGION": os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION", "us-west-2"),
            "DISABLE_TELEMETRY": "1", "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


class ClaudeRunner:
    """Coder sessions go to Ergo through ``proxy``. Reviewer sessions pass ``bedrock_model`` instead."""

    def __init__(self, cwd: str, proxy: Optional["ergo_proxy.ErgoProxy"], *, may_write: Callable[[str], bool],
                 extra_env: Optional[Dict[str, str]] = None, bedrock_model: Optional[str] = None) -> None:
        if (proxy is None) == (bedrock_model is None):
            raise ValueError("exactly one backend: the Ergo proxy (coder) or a Bedrock Claude model (reviewer)")
        self.cwd = cwd
        self.proxy = proxy
        self.bedrock_model = bedrock_model
        self.may_write = may_write
        backend = bedrock_claude_env(bedrock_model) if bedrock_model else ergo_proxy.claude_env(proxy.key)
        self.env = {
            **backend,
            **(extra_env or {}),
            # The CLI's own process needs nothing from AWS (the proxy holds the Bedrock key). The
            # Bash/python it spawns runs repo code and must not inherit any credentials either.
            "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1",
        }

    def tools(self):
        """(allowed, disallowed). The REVIEWER (Claude) gets no write tool at all: Claude never changes code.

        It can read, search and run the tests (Bash, under the same allowlist); its runtime returns only a
        verdict, and the bridge never applies anything from it. Only the coder (Ergo) can edit files.
        """
        if self.bedrock_model:
            return list(guard.READ_TOOLS), guard.BLOCKED_TOOLS + guard.WRITE_TOOLS
        return guard.READ_TOOLS + guard.WRITE_TOOLS, list(guard.BLOCKED_TOOLS)

    def run(self, prompt: str, *, system_append: str, max_turns: int = 60) -> RunResult:
        if self.proxy is not None:
            self.proxy.ensure()
            self.env.update(ergo_proxy.limits(self.proxy.active))   # smaller caps if the test fallback serves
        return asyncio.run(self._run(prompt, system_append, max_turns))

    async def _run(self, prompt: str, system_append: str, max_turns: int) -> RunResult:
        from claude_agent_sdk import ClaudeAgentOptions, HookMatcher, ResultMessage, query

        denied: List[str] = []
        stderr_tail: collections.deque = collections.deque(maxlen=80)   # the CLI's own error, if it dies

        def on_stderr(line: str) -> None:
            stderr_tail.append(line.rstrip())
            logger.debug("claude: %s", line.rstrip())

        async def pre_tool(input_data, tool_use_id, context):  # noqa: ARG001 - SDK signature
            reason = guard.check_tool(input_data.get("tool_name", ""), input_data.get("tool_input") or {},
                                      cwd=self.cwd, may_write=self.may_write)
            if reason is None:
                return {}
            denied.append(f"{input_data.get('tool_name')}: {reason}")
            logger.info("Denied %s: %s", input_data.get("tool_name"), reason)
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                           "permissionDecision": "deny",
                                           "permissionDecisionReason": reason}}

        if self.proxy is not None:
            for var in ergo_proxy.BYPASS_VARS:  # the SDK merges env over os.environ
                os.environ.pop(var, None)
        options = ClaudeAgentOptions(
            cwd=self.cwd,
            env=self.env,
            model=self.bedrock_model or ergo_proxy.MODEL,
            settings=self.proxy.settings_path if self.proxy is not None else None,
            system_prompt={"type": "preset", "preset": "claude_code", "append": system_append},
            allowed_tools=self.tools()[0],
            disallowed_tools=self.tools()[1],
            permission_mode="dontAsk",
            hooks={"PreToolUse": [HookMatcher(hooks=[pre_tool])]},
            setting_sources=["project"],
            max_turns=max_turns,
            stderr=on_stderr,
        )
        final = None
        try:
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, ResultMessage):
                    final = message
        except Exception as exc:
            tail = "\n".join(stderr_tail)[-2000:] or "(no stderr)"
            logger.error("Claude Code CLI failed: %s\n%s", exc, tail)
            raise RuntimeError(f"Claude Code CLI failed: {exc}\nCLI stderr (tail):\n{tail}") from exc
        if final is None:
            return RunResult(ok=False, subtype="no_result", denied=denied,
                             errors=["session ended without a result"])
        result = RunResult(ok=not final.is_error and final.subtype == "success", subtype=final.subtype,
                           text=final.result or "", turns=final.num_turns, denied=denied,
                           errors=list(getattr(final, "errors", None) or []))
        logger.info("Claude session %s: %s, %d turn(s), %d denied tool call(s)",
                    final.session_id, result.subtype, result.turns, len(denied))
        return result
