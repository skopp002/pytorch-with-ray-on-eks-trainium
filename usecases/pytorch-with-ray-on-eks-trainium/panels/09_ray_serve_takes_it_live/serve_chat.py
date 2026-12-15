"""Panel 9 -- Ray Serve takes it live.

Same Ray, different job: a Serve *Deployment* runs long-lived *replicas*
(each replica is a stateful Ray Actor holding the loaded model), behind an
HTTP proxy, and the autoscaler adds replicas as chat traffic climbs.

The model is loaded ONCE per replica, in __init__, from the checkpoint panel 7
(GPUs) or panel 12 (Trainium) wrote (local path or s3://...). No redeploy to scale.

    python serve_chat.py                      # serve, send test chats, shut down
    python serve_chat.py --device neuron      # on the Trainium RayCluster: one NeuronCore per replica
    python serve_chat.py --keep-running       # leave it up on :8000

On Trainium (``--device neuron``) each replica asks Ray for ``neuron_cores: 1``, the same resource Ray Train asked
for in panel 12, so the trn2 node that trained the model now serves it. The replica pins the core Ray gave it
(``NEURON_RT_VISIBLE_CORES``: the training pods tell Ray not to set it), and generation pads every step to one fixed
length so Neuron compiles one graph, during the replica's warm-up, not per request. Not yet run on hardware.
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
    ray_actor_options={"num_cpus": 1},  # build_app(device) swaps in ACTOR_OPTIONS[device]
)
@serve.ingress(api)
class SupportAssistant:
    def __init__(self, model_uri: str, device: str = "cpu"):
        # Runs once per replica: "load once" from S3 / local disk.
        from ray.train import Checkpoint

        from comic import storage
        fs, path = storage.split(model_uri)  # s3:// -> real S3 (the pod's IAM role on EKS)
        with Checkpoint(path, filesystem=fs).as_directory() as d:
            state = torch.load(os.path.join(d, "state.pt"), weights_only=False)
        self.model = TinyDecoder()
        self.model.load_state_dict(state["model"])
        self.trained_steps = state["step"] + 1
        self.replica = serve.get_replica_context().replica_tag
        self.device, self.fixed_len = None, False
        if device == "neuron":
            from comic.neuron_device import pin_replica_core   # pins the core, picks Neuron-safe attention
            cores = ray.get_runtime_context().get_accelerator_ids()["neuron_cores"]   # the core Ray reserved for us
            self.device, self.fixed_len = pin_replica_core(cores), True
            self.model.to(self.device)
            t0 = time.time()
            self.model.generate(encode("Q:"), max_new_tokens=1, device=self.device, fixed_len=True)   # compile now
            print(f"[serve] replica {self.replica}: NeuronCore {','.join(cores)}, graph ready in "
                  f"{time.time() - t0:.0f}s", flush=True)
        elif device == "cuda":
            self.device = torch.device("cuda")
            self.model.to(self.device)

    @api.post("/chat")
    def chat(self, req: ChatRequest) -> dict:
        time.sleep(0.2)  # make each request take a moment, so load builds up
        out = self.model.generate(encode(req.message), max_new_tokens=req.max_new_tokens, temperature=0.3,
                                  device=self.device, fixed_len=self.fixed_len)
        return {"reply": decode(out), "replica": self.replica, "trained_steps": self.trained_steps,
                "device": str(self.device or "cpu"), "cores": os.environ.get("NEURON_RT_VISIBLE_CORES", "")}


# What each replica reserves. Trainium: one NeuronCore (a trn2.3xlarge has 4 at LNC=2, so max_replicas=3 fits).
ACTOR_OPTIONS = {"cpu": {"num_cpus": 1}, "cuda": {"num_cpus": 1, "num_gpus": 1},
                 "neuron": {"num_cpus": 1, "resources": {"neuron_cores": 1}}}


def build_app(device: str = "cpu"):
    return SupportAssistant.options(ray_actor_options=ACTOR_OPTIONS[device]).bind(resolve_model_uri(), device)


app = SupportAssistant.bind(resolve_model_uri())   # `serve run serve_chat:app` (CPU)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--keep-running", action="store_true")
    p.add_argument("--device", choices=sorted(ACTOR_OPTIONS), default="cpu",
                   help="where replicas run the model: neuron = one NeuronCore each (the Trainium RayCluster)")
    args = p.parse_args()

    # py_modules ships the comic package to every replica process.
    ray.init(runtime_env={"py_modules": [os.path.join(ROOT, "comic")]})
    if args.device == "neuron":
        print(f"[serve] cluster has neuron_cores={ray.cluster_resources().get('neuron_cores', 0):.0f}; "
              "each replica takes 1", flush=True)
    serve.run(build_app(args.device), route_prefix="/")
    try:
        url = "http://127.0.0.1:8000/chat"
        msg = {"message": "Q: How do I reset my password? A:"}
        r = requests.post(url, json=msg, timeout=60).json()
        print(f"[serve] one chat -> replica {r['replica']} on {r['device']} {r['cores']}: {r['reply']!r}")

        # Push traffic and watch the autoscaler add replicas. A new replica has to start a
        # process and pull the checkpoint from S3 before it answers (on Trainium also load its
        # graph, from the pod's NEFF cache after the first replica), so give it up to 90s (300s).
        replicas = set()
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            deadline = time.time() + (300 if args.device == "neuron" else 90)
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
