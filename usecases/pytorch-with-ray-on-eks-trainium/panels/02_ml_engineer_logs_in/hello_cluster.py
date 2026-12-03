"""Panel 2 -- the ML engineer logs in (and never SSHes into a machine).

Submitted with ./submit.sh. Ray, not the engineer, decides where each piece
runs: this job asks Ray what hardware it was handed and runs one task per node.
"""

import os

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray.init(address="auto")  # attach to the cluster `ray job submit` targeted

res = ray.cluster_resources()
nodes = [n for n in ray.nodes() if n["Alive"]]
print(f"Ray sees {len(nodes)} node(s): CPU={res.get('CPU', 0):.0f} GPU={res.get('GPU', 0):.0f} "
      f"neuron_cores={res.get('neuron_cores', 0):.0f}")


@ray.remote(num_cpus=0)
def where_am_i():
    ctx = ray.get_runtime_context()
    return ctx.get_node_id()[:8], os.getpid()


# One task pinned to each node -- placement by Ray, not by hand.
for n in nodes:
    node_id, pid = ray.get(where_am_i.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote())
    accel = {k: v for k, v in n["Resources"].items() if k in ("GPU", "neuron_cores") and v}
    print(f"  ran on node {n.get('NodeName') or n['NodeManagerAddress']:<14} (id {node_id}, pid {pid}) "
          f"accelerators={accel or 'none'} -- no SSH")
print("SUCCESS")
