#!/usr/bin/env bash
# Panel 2 -- "I am not SSH-ing into them one at a time."
#
# One command from your machine; the cluster places every process.
#   ./submit.sh                                   # a local Ray, started here if none is running
#   RAY_ADDRESS=http://127.0.0.1:8265 ./submit.sh # any Ray job server, e.g. after
#     kubectl port-forward svc/<raycluster>-head-svc 8265:8265
set -euo pipefail
cd "$(dirname "$0")"
export RAY_AUTH_MODE=${RAY_AUTH_MODE:-token}   # local `ray start` enables token auth (Ray >= 2.5x)
if [[ "${RAY_ADDRESS:-}" != http* ]]; then
  # The job server is the dashboard port (8265), not the GCS port (6379).
  if ! ray status >/dev/null 2>&1; then
    ray start --head --num-cpus 4 --disable-usage-stats >/dev/null; STARTED=1
  fi
  export RAY_ADDRESS=http://127.0.0.1:8265
fi
ray job submit --working-dir . -- python hello_cluster.py
[[ "${STARTED:-0}" == 1 ]] && ray stop >/dev/null || true
