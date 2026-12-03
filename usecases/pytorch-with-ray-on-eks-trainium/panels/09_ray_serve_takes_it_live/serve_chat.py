"""Panel 9 -- Ray Serve takes it live.

Same Ray, different job: a Serve *Deployment* runs long-lived *replicas*
(each replica is a stateful Ray Actor holding the loaded model), behind an
HTTP proxy, and the autoscaler adds replicas as chat traffic climbs.

The model is loaded ONCE per replica, in __init__, from the checkpoint panel 7
wrote (local path or s3://...). No redeploy to scale.

    python serve_chat.py                      # serve, send test chats, shut down
    python serve_chat.py --keep-running       # leave it up on :8000
    curl -s localhost:8000/chat -H 'content-type: application/json' \
         -d '{"message": "Q: How do I reset my password? A:"}'

    # declaratively, e.g. on the cluster with the checkpoint in S3:
    MODEL_URI=s3://<bucket>/ray-results/support-assistant-ft-.../checkpoint_... \
        serve run serve_chat:app --runtime-env-json '{"py_modules": ["../../comic"]}'
"""

import argparse
import concurrent.futures
import os
import sys
import time

import requests
import torch
from fastapi import FastAPI
from pydantic import BaseModel

import ray
from ray import serve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from comic.tiny_decoder import TinyDecoder, decode, encode  # noqa: E402

STATE_DIR = os.environ.get("COMIC_STATE_DIR", "/tmp/comic-snippets")


def resolve_model_uri() -> str:
    uri = os.environ.get("MODEL_URI")
    if not uri:
        with open(os.path.join(STATE_DIR, "latest_checkpoint")) as f:  # from panel 7
            uri = f.read().strip()
    return uri


class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 40


api = FastAPI()


@serve.deployment(
    # The autoscaler adds/removes replicas based on in-flight requests.
    autoscaling_config={
        "min_replicas": 1,
        "max_replicas": 3,
        "target_ongoing_requests": 2,
        "upscale_delay_s": 1,
        "downscale_delay_s": 30,
    },
    ray_actor_options={"num_cpus": 1},  # {"num_gpus": 1} on the GPU cluster
)
@serve.ingress(api)
class SupportAssistant:
    def __init__(self, model_uri: str):
        # Runs once per replica: "load once" from S3 / local disk.
        from ray.train import Checkpoint

        from comic import storage
        fs, path = storage.split(model_uri)  # s3:// -> emulator on the laptop, real S3 on EKS
        with Checkpoint(path, filesystem=fs).as_directory() as d:
            state = torch.load(os.path.join(d, "state.pt"), weights_only=False)
        self.model = TinyDecoder()
        self.model.load_state_dict(state["model"])
        self.trained_steps = state["step"] + 1
        self.replica = serve.get_replica_context().replica_tag

    @api.post("/chat")
    def chat(self, req: ChatRequest) -> dict:
        time.sleep(0.2)  # make each request take a moment, so load builds up
        out = self.model.generate(encode(req.message), max_new_tokens=req.max_new_tokens, temperature=0.3)
        return {"reply": decode(out), "replica": self.replica, "trained_steps": self.trained_steps}


app = SupportAssistant.bind(resolve_model_uri())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keep-running", action="store_true")
    args = p.parse_args()

    # py_modules ships the comic package to every replica process.
    ray.init(runtime_env={"py_modules": [os.path.join(ROOT, "comic")]})
    serve.run(app, route_prefix="/")
    try:
        url = "http://127.0.0.1:8000/chat"
        msg = {"message": "Q: How do I reset my password? A:"}
        r = requests.post(url, json=msg, timeout=60).json()
        print(f"[serve] one chat -> replica {r['replica']}: {r['reply']!r}")

        # Push traffic and watch the autoscaler add replicas. A new replica has to start a
        # process and pull the checkpoint from S3 before it answers, so give it up to 90s.
        replicas = set()
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            deadline = time.time() + 90
            while time.time() < deadline and len(replicas) < 2:
                futs = [pool.submit(requests.post, url, json=msg, timeout=60) for _ in range(32)]
                replicas |= {f.result().json()["replica"] for f in futs}
        print(f"[serve] under load, answered by {len(replicas)} replica(s): {sorted(replicas)}")
        assert len(replicas) >= 2, "autoscaler did not add a replica"
        print("SUCCESS")

        if args.keep_running:
            print("[serve] serving on :8000 -- Ctrl-C to stop")
            while True:
                time.sleep(3600)
    finally:
        serve.shutdown()  # never leave replicas holding CPUs for the next panel

if __name__ == "__main__":
    main()
