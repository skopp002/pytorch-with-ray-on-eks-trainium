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


def test_runtime_iam_is_ergo_only():
    import json, os
    pol = json.load(open(os.path.join(os.path.dirname(ergo_proxy.HERE), "iam", "runtime-policy.json")))
    invoke = [s for s in pol["Statement"] if any(a.startswith("bedrock:InvokeModel") for a in s["Action"])]
    assert len(invoke) == 1 and all("ergo-1.0" in r for r in invoke[0]["Resource"])
