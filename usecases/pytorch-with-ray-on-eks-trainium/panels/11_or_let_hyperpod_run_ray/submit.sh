#!/usr/bin/env bash
# Panel 11 -- same job, three ways to reach the Ray dashboard / job server.
#
#   TARGET=local    ./submit.sh   # local `ray start --head` (laptop test)
#   TARGET=diy      ./submit.sh   # KubeRay on EKS: you own the port-forward
#   TARGET=hyperpod ./submit.sh   # Ray on SageMaker HyperPod: IAM-auth endpoint
#
# The job, its runtime_env and the `ray job submit` command are identical;
# only --address changes. Dependencies come in via runtime_env -> no image rebuild.
set -euo pipefail
cd "$(dirname "$0")/../.."  # working_dir = the use-case root (job + comic/), .gitignore'd paths excluded

TARGET=${TARGET:-local}
RAY_CLUSTER=${RAY_CLUSTER:-ray-train}     # RayCluster name
NAMESPACE=${NAMESPACE:-default}
# Dependencies arrive per job via runtime_env -- no image rebuild. (PIP_IN_RUNTIME_ENV=0 skips the
# pip step when the package is already in the image / venv, e.g. for fast laptop test runs.)
if [[ "${PIP_IN_RUNTIME_ENV:-1}" == 1 ]]; then PIP='"pip": ["toolkit-for-ray-on-sagemaker-ai"], '; else PIP=''; fi
RUNTIME_ENV="{${PIP}\"excludes\": [\".venv\", \".state\", \".local-tools\"], \"env_vars\": {\"STEPS\": \"5\", \"NUM_WORKERS\": \"2\"}}"

case "$TARGET" in
  local)
    # Ray >= 2.5x enables token auth on `ray start`; the token lives in
    # ~/.ray/auth_token and clients only send it when told to.
    export RAY_AUTH_MODE=token
    if [[ "${COMIC_LAPTOP:-0}" == 1 ]]; then
      echo ">> the managed path, as the (emulated) SageMaker API shows it:"
      aws sagemaker describe-cluster --cluster-name hp-ray --output text \
        --query '[ClusterName, ClusterStatus, InstanceGroups[0].InstanceGroupName, InstanceGroups[0].InstanceType, InstanceGroups[0].TargetCount]' \
        | awk '{printf "   cluster %s: %s, instance group %s = %s x %s\n", $1, $2, $3, $5, $4}'
      echo "   (the real API also returns Orchestrator.Eks and NodeRecovery=Automatic; the emulator omits them)"
    fi
    if ! ray status >/dev/null 2>&1; then
      ray start --head --num-cpus 8 --dashboard-port 8265 --disable-usage-stats >/dev/null
      STARTED_RAY=1
    fi
    ADDRESS=http://127.0.0.1:8265 ;;
  diy)
    # DIY: hand-written RayCluster (panels/07_ray_steps_in/raycluster.yaml) and a
    # port-forward to see your own dashboard.
    if [[ "${RAY_ADDRESS:-}" == http* ]] && curl -sf "$RAY_ADDRESS/api/version" >/dev/null; then
      ADDRESS=$RAY_ADDRESS     # already forwarded (the real-AWS notebook keeps one open)
    else
      kubectl -n "$NAMESPACE" port-forward "svc/${RAY_CLUSTER}-head-svc" 8265:8265 >/dev/null &
      PF=$!; trap 'kill $PF' EXIT; sleep 3
      ADDRESS=http://127.0.0.1:8265
    fi ;;
  hyperpod)
    # Managed: the toolkit resolves the cluster's authenticated endpoint and
    # signs with your IAM identity. Needs kubeconfig for the HyperPod EKS cluster:
    #   aws eks update-kubeconfig --name <eks-cluster-name> --region <region>
    pip install -q toolkit-for-ray-on-sagemaker-ai
    ADDRESS="sagemaker_ray://${RAY_CLUSTER}/${NAMESPACE}" ;;
  *) echo "TARGET must be local|diy|hyperpod" >&2; exit 1 ;;
esac

echo ">> ray job submit --address $ADDRESS"
ray job submit --address "$ADDRESS" \
  --working-dir . \
  --runtime-env-json "$RUNTIME_ENV" \
  -- python panels/11_or_let_hyperpod_run_ray/hyperpod_train_job.py

ray job list --address "$ADDRESS" >/dev/null && echo ">> job listed via $ADDRESS"
if [[ "${STARTED_RAY:-0}" == 1 && "${KEEP_RAY:-0}" != 1 ]]; then ray stop >/dev/null; fi
