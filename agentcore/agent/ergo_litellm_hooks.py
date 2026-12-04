# Vendored unchanged from aws-samples/amazon-ai-samples (MIT-0):
# https://github.com/aws-samples/amazon-ai-samples/blob/main/Ergo/skills/ergo-agent-setup/scripts/ergo_litellm_hooks.py
"""LiteLLM hook used by `ergo.py proxy` and `claude-ergo.sh proxy`.

It does two things to each request before it leaves this machine, and nothing else:
1. Puts a current short-term Bedrock API key on it. The key is made from the user's AWS credentials and
   replaced every ERGO_KEY_REFRESH_SECONDS (default 30 minutes), so a long-running session in Claude Code,
   Codex or OpenCode never stops on an expired key. Keys are never logged or written to disk.
2. Replaces image parts with a short text note (also inside tool results): Amazon Ergo 1.0 accepts text only,
   and one image would make that request, and every later message in the session, fail.
Prompts and responses are not logged or stored.
"""
import asyncio
import os
import threading
import time

from litellm.integrations.custom_logger import CustomLogger

IMAGE_TYPES = ("image_url", "image", "input_image")
IMAGE_NOTE = "[An image was removed here: Amazon Ergo 1.0 reads text only.]"


def _drop_images(content):
    if not isinstance(content, list):
        return
    for i, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_TYPES:
            content[i] = {"type": "text", "text": IMAGE_NOTE}
        else:
            _drop_images(part.get("content"))  # e.g. a tool_result that holds an image


# Short-term Bedrock API keys last up to 12 hours (less if the AWS credentials expire first). The proxy makes a new
# one from the AWS credentials every ERGO_KEY_REFRESH_SECONDS (default 30 minutes), so long sessions don't hit an
# expired key. Making a key is local signing; SSO and other refreshable credentials renew themselves.
REFRESH_SECONDS = int(os.environ.get("ERGO_KEY_REFRESH_SECONDS", "1800"))
_lock = threading.Lock()
_key = {"token": None, "made_at": 0.0}


def _current_key():
    region = os.environ.get("ERGO_REGION")
    if not region:
        return None
    with _lock:
        if _key["token"] is None or time.time() - _key["made_at"] >= REFRESH_SECONDS:
            try:
                from aws_bedrock_token_generator import provide_token
                _key["token"], _key["made_at"] = provide_token(region=region), time.time()
                print("[ergo] made a new short-term Bedrock API key", flush=True)
            except Exception as err:  # keep the last key; the request will say if it no longer works
                print("[ergo] could not make a new Bedrock API key (%s); are the AWS credentials expired?"
                      % type(err).__name__, flush=True)
        return _key["token"]


class ErgoRequestFixes(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if isinstance(data, dict):
            token = await asyncio.to_thread(_current_key)
            if token:
                data["api_key"] = token
            # Anthropic Messages and Chat Completions use "messages"; the Responses API (Codex) uses "input".
            items = data.get("messages") or (data.get("input") if isinstance(data.get("input"), list) else [])
            for message in items:
                if isinstance(message, dict):
                    _drop_images(message.get("content"))
        return data


proxy_handler_instance = ErgoRequestFixes()
