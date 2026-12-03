"""Panel 8 -- Ray's two tools: Tasks (stateless) and Actors (stateful).

Ask one question: does the step need to REMEMBER anything between calls?
  * no  -> @ray.remote def   (a Task)  e.g. tokenizing support tickets
  * yes -> @ray.remote class (an Actor) e.g. a training worker holding its
           model shard + optimizer state, or a Serve replica holding a model

    python tasks_and_actors.py
"""

import os
import sys

import ray

COMIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "comic")
sys.path.insert(0, os.path.dirname(COMIC))
from comic.tiny_decoder import SUPPORT_CORPUS, encode  # noqa: E402


# ---------------- TASKS: stateless, fire-and-forget ----------------
@ray.remote
def tokenize(shard_id: int, lines: list[str]) -> dict:
    """Each shard stands alone -- no shared state, safe to retry anywhere."""
    return {"shard": shard_id, "pid": os.getpid(), "tokens": [encode(t) for t in lines]}


# ---------------- ACTORS: stateful workers ----------------
@ray.remote
class TrainWorker:
    """What a Ray Train worker is under the hood: an Actor that keeps its state."""

    def __init__(self, rank: int):
        import torch
        self.rank = rank
        self.shard = torch.zeros(4)  # stand-in for this rank's model shard
        self.steps = 0               # ...and its optimizer state

    def step(self, grad: float) -> dict:
        self.shard -= 0.1 * grad
        self.steps += 1
        return {"rank": self.rank, "pid": os.getpid(), "steps": self.steps,
                "shard_sum": round(float(self.shard.sum()), 3)}


def main():
    # py_modules ships the comic package to every Ray worker process.
    ray.init(runtime_env={"py_modules": [COMIC]})

    # 4 tokenize tasks run in parallel on whatever workers are free.
    refs = [tokenize.remote(i, SUPPORT_CORPUS[i::4]) for i in range(4)]
    for r in ray.get(refs):
        print(f"[task]  tokenize {r['shard']}: {sum(map(len, r['tokens']))} tokens "
              f"(pid {r['pid']}; pool process, no memory of earlier calls)")

    # 3 actors: each call lands on the SAME process, which remembers.
    workers = [TrainWorker.remote(rank) for rank in range(3)]
    for _ in range(3):
        out = ray.get([w.step.remote(grad=1.0) for w in workers])
    for o in out:
        print(f"[actor] train wk {o['rank']}: steps={o['steps']} shard_sum={o['shard_sum']} "
              f"(pid {o['pid']}; state survives between calls)")
    assert all(o["steps"] == 3 for o in out)

    # Kill one: its state is gone. That is why a dead worker reloads a checkpoint.
    ray.kill(workers[1])
    replacement = TrainWorker.remote(1)
    print(f"[actor] after kill + restart, wk 1 starts over: {ray.get(replacement.step.remote(1.0))}")
    print("SUCCESS")


if __name__ == "__main__":
    main()
