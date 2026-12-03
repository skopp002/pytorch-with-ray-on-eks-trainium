"""Panel 10 -- The engine inside the replica.

Ray Serve still owns the front door (HTTP proxy, routing, replicas,
autoscaling). Token generation is handed to a dedicated inference engine that
runs *inside* each replica Actor, via ``ray.serve.llm``:

  * vLLM   -- PagedAttention (paged KV-cache), continuous batching, prefix caching
  * SGLang -- RadixAttention (reuses the KV of a shared prompt prefix)

    # GPU node / Ray Train-Serve DLC with vLLM installed (1 GPU per replica):
    python serve_llm_engine.py --engine vllm
    python serve_llm_engine.py --engine sglang          # needs `pip install sglang`

    # Laptop / no GPU: build + validate the Serve config only, no engine start
    python serve_llm_engine.py --engine vllm --check

    curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d \
      '{"model": "support-assistant", "messages": [{"role": "user", "content": "How do I reset my password?"}]}'

MODEL_SOURCE can be a Hugging Face id or the s3:// prefix holding your
fine-tuned weights (HF format). Default is a small ungated model so the
sample starts on one 24 GB GPU; set it to your ~8B fine-tune in production.
"""

import argparse
import os
import time

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_ID = "support-assistant"

# Every support chat starts with the same system prompt -> a shared prefix.
# vLLM's prefix caching and SGLang's RadixAttention both reuse its KV-cache.
SYSTEM_PROMPT = "You are the support assistant for Example Corp. Answer in one sentence."


def llm_config_dict(engine: str) -> dict:
    """The LLMConfig as plain data -- the same shape rayservice.yaml's serveConfigV2 carries."""
    cfg = {
        "model_loading_config": {"model_id": MODEL_ID, "model_source": MODEL_SOURCE},
        # Ray Serve's autoscaler -- the same knob as panel 9.
        "deployment_config": {"autoscaling_config": {"min_replicas": 1, "max_replicas": 4,
                                                     "target_ongoing_requests": 32}},
    }
    if engine == "vllm":
        cfg["engine_kwargs"] = {
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,   # reuse KV of the shared system prompt
            "tensor_parallel_size": 1,       # raise to shard an 8B+ model across GPUs
        }
    else:
        cfg["engine_kwargs"] = {"model_path": MODEL_SOURCE, "tp_size": 1,
                                "mem_fraction_static": 0.8, "context_length": 4096}
    return cfg


def build_llm_config(engine: str):
    from ray.serve.llm import LLMConfig  # Ray >= 2.60 needs vLLM or SGLang installed to import this

    cfg = llm_config_dict(engine)
    if engine == "sglang":
        # SGLang plugs in as a custom server class (community support in Ray 2.60;
        # see ray/llm/examples/sglang/serve_sglang_example.py).
        from ray.llm._internal.serve.engines.sglang import SGLangServer
        cfg["server_cls"] = SGLangServer
    return LLMConfig(**cfg)


def check(engine: str) -> None:
    """No GPU needed: validate the config, and that rayservice.yaml deploys the same one."""
    import yaml

    here = os.path.dirname(os.path.abspath(__file__))
    svc = yaml.safe_load(open(os.path.join(here, "rayservice.yaml")))
    app = yaml.safe_load(svc["spec"]["serveConfigV2"])["applications"][0]
    assert app["import_path"] == "ray.serve.llm:build_openai_app", app["import_path"]
    manifest = app["args"]["llm_configs"][0]
    mine = llm_config_dict("vllm")
    for key in ("model_loading_config", "engine_kwargs", "deployment_config"):
        assert manifest[key] == mine[key], f"rayservice.yaml {key} != this script's: {manifest[key]} vs {mine[key]}"
    print(f"[check] rayservice.yaml deploys the same LLMConfig as this script "
          f"(model_id={MODEL_ID}, prefix caching={mine['engine_kwargs']['enable_prefix_caching']})")
    try:
        cfg = build_llm_config(engine)
        print(f"[check] LLMConfig OK model_id={cfg.model_id} engine_kwargs={cfg.engine_kwargs}")
    except ImportError as e:
        print(f"[check] ray.serve.llm not importable here ({str(e).split('.')[0]}); "
              "that needs a GPU node with vLLM or SGLang -- config checked as data instead")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    p.add_argument("--check", action="store_true",
                   help="validate the LLMConfig only (no GPU / engine needed)")
    p.add_argument("--keep-running", action="store_true")
    args = p.parse_args()

    if args.check:
        check(args.engine)
        print("SUCCESS (config only; run without --check on a GPU node to start the engine)")
        return

    import requests
    from ray import serve
    from ray.serve.llm import build_openai_app

    # build_openai_app = OpenAI-compatible router + one LLMServer deployment per
    # model. For just the engine deployment (no router) use
    # ray.serve.llm.build_llm_deployment(llm_config).
    app = build_openai_app({"llm_configs": [build_llm_config(args.engine)]})
    serve.run(app, blocking=False)

    url = "http://127.0.0.1:8000/v1/chat/completions"
    for q in ["How do I reset my password?", "Where is my invoice?"]:
        t0 = time.time()
        r = requests.post(url, timeout=300, json={
            "model": MODEL_ID, "max_tokens": 64,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": q}]}).json()
        print(f"[{args.engine}] {q!r} -> {r['choices'][0]['message']['content']!r} "
              f"({time.time() - t0:.2f}s)")
    print("SUCCESS")
    if args.keep_running:
        while True:
            time.sleep(3600)
    serve.shutdown()


if __name__ == "__main__":
    main()
