"""Every model slot goes to Ergo through the local proxy; nothing can route around it."""
import ergo_proxy


def test_all_model_slots_are_ergo_via_local_proxy():
    env = ergo_proxy.claude_env("sk-test")
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    slots = [k for k in env if k.endswith("_MODEL") and k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))]
    assert len(slots) >= 6 and {env[k] for k in slots} == {ergo_proxy.MODEL}
    assert ergo_proxy.MODEL.endswith("amazon.ergo-1.0")
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "0"
    assert not set(ergo_proxy.BYPASS_VARS) - {"CLAUDE_CODE_USE_BEDROCK"} & set(env)
    settings = ergo_proxy.claude_settings()
    assert settings == {"model": ergo_proxy.MODEL, "availableModels": [ergo_proxy.MODEL]}   # no other model


def test_litellm_config_targets_bedrock_responses_api():
    cfg = ergo_proxy.LITELLM_YAML.format(model=ergo_proxy.MODEL, effort="medium")
    assert "openai/global.amazon.ergo-1.0" in cfg and "turn_off_message_logging: true" in cfg
    assert "ergo_litellm_hooks.proxy_handler_instance" in cfg


def test_fallback_config_uses_converse_not_responses_api():
    """Bedrock serves DeepSeek etc. on Converse, not /openai/v1/responses, where LiteLLM sends openai/ models."""
    cfg = ergo_proxy.FALLBACK_YAML.format(model=ergo_proxy.MODEL, fallback="deepseek.v3.2")
    assert f"model_name: {ergo_proxy.MODEL}" in cfg                # Claude Code's model name still resolves
    assert "model: bedrock/converse/deepseek.v3.2" in cfg and "openai/" not in cfg
    assert "aws_region_name: os.environ/ERGO_REGION" in cfg and "api_key: os.environ/ERGO_BEDROCK_TOKEN" in cfg
    assert "ergo_litellm_hooks.proxy_handler_instance" in cfg      # the hook still refreshes the key


def test_runtime_iam_is_ergo_only():
    import json, os
    pol = json.load(open(os.path.join(os.path.dirname(ergo_proxy.HERE), "iam", "runtime-policy.json")))
    invoke = [s for s in pol["Statement"] if any(a.startswith("bedrock:InvokeModel") for a in s["Action"])]
    resources = [r for s in invoke for r in ([s["Resource"]] if isinstance(s["Resource"], str) else s["Resource"])]
    models = [r for r in resources if ":project/" not in r]
    # Every model the coder may invoke is Ergo. The Responses API also authorizes Bedrock's default project
    # (arn:...:project/default); that grants no model, the model ARN is still checked.
    assert models and all("ergo-1.0" in r for r in models)
    assert [r for r in resources if ":project/" in r] == ["arn:aws:bedrock:{{REGION}}:{{ACCOUNT}}:project/default"]


def test_unhealthy_proxy_reports_what_litellm_said(monkeypatch):
    """A proxy that is up but answers 500 must surface its error, not just "did not become healthy"."""
    import http.server
    import threading
    import ergo_proxy

    class Broken(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"TypeError: get_logger() takes 1 positional argument")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Broken)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(ergo_proxy, "BASE_URL", f"http://127.0.0.1:{srv.server_port}")
    proxy = ergo_proxy.ErgoProxy()
    proxy.output.extend(["INFO: Uvicorn running", "ERROR: Exception in ASGI application"])
    assert proxy.healthy() is False
    assert proxy.last_error.startswith("HTTP 500") and "get_logger" in proxy.last_error
    why = proxy._why()
    assert "get_logger" in why and "Exception in ASGI application" in why
    srv.shutdown()


# ---- ERGO_FALLBACK_MODEL: test-only, off by default, used only when Bedrock refuses Ergo ----

def _bedrock(monkeypatch, status, body=b"{}"):
    """A local stand-in for Bedrock's /openai/v1/responses that answers with ``status``."""
    import http.server
    import threading

    class Fake(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(ergo_proxy, "bedrock_base_url", lambda: f"http://127.0.0.1:{srv.server_port}")
    return srv


def test_fallback_is_off_by_default():
    import os
    assert not os.environ.get("ERGO_FALLBACK_ALLOWED") and ergo_proxy.ALLOWED_FALLBACK == ""
    proxy = ergo_proxy.ErgoProxy()
    assert proxy.fallback == "" and proxy.active == ergo_proxy.MODEL
    assert ergo_proxy.fallback_for("deepseek.v3.2") == ""        # CI asked, but this deploy allowed nothing


def test_runtime_honours_only_the_fallback_the_deploy_allowed(monkeypatch):
    monkeypatch.setattr(ergo_proxy, "ALLOWED_FALLBACK", "deepseek.v3.2")
    assert ergo_proxy.fallback_for("deepseek.v3.2") == "deepseek.v3.2"
    for other in ("", "off", "0", "us.anthropic.claude-opus-5-5", "deepseek.r1-v1:0"):
        assert ergo_proxy.fallback_for(other) == "", other


def test_changing_the_fallback_restarts_the_proxy():
    proxy = ergo_proxy.ErgoProxy()

    class Running:
        stopped = False

        def poll(self):
            return None

        def terminate(self):
            Running.stopped = True

        def wait(self, t):
            return 0
    proxy.proc = Running()
    proxy.use_fallback("")                       # unchanged: keep it running
    assert proxy.proc is not None and not Running.stopped
    proxy.use_fallback("deepseek.v3.2")          # changed: restart, so the next ensure() probes Ergo again
    assert proxy.proc is None and Running.stopped and proxy.fallback == "deepseek.v3.2"


def test_only_a_definite_refusal_of_ergo_counts(monkeypatch):
    refused = _bedrock(monkeypatch, 400, b'{"message":"The provided model identifier is invalid."}')
    assert "model identifier is invalid" in ergo_proxy.ergo_rejected("k", timeout=5)
    refused.shutdown()
    for status in (200, 429, 500, 503):       # works, or a transient error: keep Ergo
        srv = _bedrock(monkeypatch, status)
        assert ergo_proxy.ergo_rejected("k", timeout=5) == "", status
        srv.shutdown()


def _start_with(monkeypatch, tmp_path, fallback, reason):
    import os
    import subprocess

    class P:
        pid, stdout = 1, iter(())

        def poll(self):
            return None
    monkeypatch.setattr(ergo_proxy, "STATE", str(tmp_path))
    monkeypatch.setattr(ergo_proxy, "ergo_rejected", lambda token: reason)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: P())
    proxy = ergo_proxy.ErgoProxy()
    proxy.fallback = fallback
    proxy.settings_path = os.path.join(str(tmp_path), "claude-settings.json")
    proxy._start(token="k")
    return proxy, open(os.path.join(str(tmp_path), "litellm.yaml")).read()


def test_fallback_serves_only_when_ergo_is_refused(monkeypatch, tmp_path):
    proxy, cfg = _start_with(monkeypatch, tmp_path, "deepseek.v3.2", "")           # Ergo answers
    assert proxy.active == ergo_proxy.MODEL and "openai/global.amazon.ergo-1.0" in cfg
    proxy, cfg = _start_with(monkeypatch, tmp_path, "deepseek.v3.2", "HTTP 400: invalid")
    assert proxy.active == "deepseek.v3.2" and proxy.fallback_reason == "HTTP 400: invalid"
    assert "bedrock/converse/deepseek.v3.2" in cfg and f"model_name: {ergo_proxy.MODEL}" in cfg
    assert ergo_proxy.limits(proxy.active)["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"
    proxy, cfg = _start_with(monkeypatch, tmp_path, "", "HTTP 400: invalid")       # off: never switches
    assert proxy.active == ergo_proxy.MODEL


def test_the_model_that_really_wrote_the_code_is_recorded(monkeypatch):
    import agent

    class Fell:
        active, fallback_reason = "deepseek.v3.2", "HTTP 400: invalid"
    monkeypatch.setattr(agent, "_proxy", Fell())
    out = agent.note_model({"model": "global.amazon.ergo-1.0"})
    assert out["model"] == "deepseek.v3.2" and out["fallback_reason"]
    Fell.fallback_reason = ""
    assert agent.note_model({"model": "global.amazon.ergo-1.0"})["model"] == "global.amazon.ergo-1.0"


def test_the_uploaded_result_names_the_fallback_model(monkeypatch, tmp_path):
    """The bridge reads output/result.json from S3, which run() uploads before it returns."""
    import json
    import agent

    class Fell:
        active, fallback_reason = "deepseek.v3.2", "HTTP 400: invalid"
    monkeypatch.setattr(agent, "_proxy", Fell())
    uploaded = {}
    put = agent.noting_model(lambda local, key: uploaded.__setitem__(key, open(local).read()))
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"status": "error", "model": "global.amazon.ergo-1.0"}))
    put(str(path), "output/result.json")
    sent = json.loads(uploaded["output/result.json"])
    assert sent["model"] == "deepseek.v3.2" and sent["fallback_reason"] == "HTTP 400: invalid"
    other = tmp_path / "result.patch"
    other.write_text("diff")
    put(str(other), "output/result.patch")
    assert uploaded["output/result.patch"] == "diff"            # other files untouched
