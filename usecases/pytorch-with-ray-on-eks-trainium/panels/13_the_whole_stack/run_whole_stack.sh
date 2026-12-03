#!/usr/bin/env bash
# Panel 13 -- the whole stack, bottom to top, with the dashboards watching.
#
# Each layer is the real snippet from its panel, run against the laptop stack
# (python -m comic.laptop up) or a real cluster:
#   Infrastructure         -> what accelerators torch / EC2 report (panel 12); S3 for checkpoints
#   Resource orchestration -> EKS node groups (panel 5) or kubectl nodes (panel 1)
#   Distributed framework  -> Ray Train (panel 7) then Ray Serve (panel 9)
#   ML software stack      -> the PyTorch decoder inside both (panel 6)
#   Observability          -> scrape Ray's Prometheus endpoint (what Grafana / HyperPod dashboards read)
#
#   ./run_whole_stack.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
METRICS_URL=${METRICS_URL:-http://127.0.0.1:8080/metrics}
ray status >/dev/null 2>&1 || { echo "no Ray cluster: run 'python -m comic.laptop up' first"; exit 1; }

echo "=== Infrastructure"
python -c "import torch; a=torch.accelerator.current_accelerator() if torch.accelerator.is_available() else 'cpu'; print(f'   torch {torch.__version__}, local accelerator: {a} (training uses CPU/gloo here)')"
BUCKET=${COMIC_BUCKET:-}
[[ -n "$BUCKET" ]] && echo "   S3 bucket for checkpoints: s3://$BUCKET (${AWS_ENDPOINT_URL:-real S3})"

echo "=== Resource orchestration"
if kubectl get --raw=/readyz --request-timeout=10s >/dev/null 2>&1; then
  ./panels/01_racks_go_in/check_handoff.sh | tail -1 | sed 's/^/   /'
elif [[ -n "${COMIC_CLUSTER:-}" ]]; then
  echo "   EKS cluster $COMIC_CLUSTER: $(aws eks describe-cluster --name "$COMIC_CLUSTER" --query cluster.status --output text), node groups: $(aws eks list-nodegroups --cluster-name "$COMIC_CLUSTER" --query 'nodegroups' --output text | tr '\t' ' ')"
  echo "   (Ray nodes stand in for the pods: $(ray list nodes --format yaml 2>/dev/null | grep -c node_id) on this laptop)"
fi

echo "=== Distributed framework: Ray Train fine-tunes the PyTorch model (one worker crash injected)"
python panels/07_ray_steps_in/ray_train_fsdp.py --steps 100 --kill-worker 1 --kill-at-step 40 2>&1 \
  | sed -E 's/\x1b\[[0-9;]*m//g' | grep -E "\[ray-train\] (worker .* died|RESUMED|DONE|checkpoint URI)" \
  | sed -E 's/^\([^)]*\) //; s/^/   /' | awk '!seen[$0]++'
[[ -n "$BUCKET" ]] && echo "   checkpoints in S3: $(aws s3 ls "s3://$BUCKET/ray-results/" --recursive | grep -c state.pt) state.pt objects"

echo "=== Distributed framework: Ray Serve serves the checkpoint"
python panels/09_ray_serve_takes_it_live/serve_chat.py 2>&1 | grep -E '^\[serve\]|^SUCCESS' | sed 's/^/   /'

echo "=== Observability: Prometheus metrics exported by the Ray head"
metrics=$(curl -sf "$METRICS_URL")
for fam in ray_node_cpu_utilization ray_tasks ray_actors ray_serve_deployment_request_counter_total ray_serve_deployment_replica_healthy; do
  n=$(grep -c "^${fam}" <<<"$metrics" || true)
  printf '   %-42s %s series\n' "$fam" "$n"
done
grep -q '^ray_serve_deployment_request_counter_total' <<<"$metrics" || { echo "missing Serve metrics"; exit 1; }
echo "   dashboard: http://127.0.0.1:8265  (on EKS: kubectl port-forward; on HyperPod: IAM-auth URL)"
echo "SUCCESS"
