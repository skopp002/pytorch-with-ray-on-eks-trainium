#!/usr/bin/env bash
# OPT-IN: a fake Kubernetes API on this laptop (KWOK), so panels 1 and 4 have something to read.
#
#   brew install kwok          # provides kwok + kwokctl (you install it; nothing here downloads tools for you)
#   ./laptop/k8s_up.sh         # first run: kwokctl downloads kube-apiserver + etcd binaries (~100 MB)
#   ./laptop/k8s_up.sh down
#
# What you get: a real kube-apiserver + etcd + KWOK controller, and fake nodes shaped like the comic's
# cluster -- 1 system node (m7i.xlarge), 2 x p5.48xlarge (nvidia.com/gpu: 8, EFA: 32) and
# 2 x trn2.48xlarge (aws.amazon.com/neuron: 16, EFA: 16). Pods scheduled there never run (no kubelet);
# the API, the scheduler's view and server-side dry-runs are real.
#
# Isolation: the kubeconfig is written to .state/kwok/kubeconfig ONLY. Your ~/.kube/config is never
# read or modified. comic.laptop.env() picks this kubeconfig up automatically when it exists.
#
# Status: written for this repo but NOT yet executed here (the tool download needs your approval).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=comic
STATE=${COMIC_STATE_DIR:-$PWD/.state}
KCFG=$STATE/kwok/kubeconfig
export KUBECONFIG=$KCFG          # every kubectl/kwokctl call below uses ONLY this file

if [[ "${1:-up}" == down ]]; then
  kwokctl --name "$NAME" delete cluster --kubeconfig "$KCFG" || true
  rm -f "$KCFG"; echo "KWOK cluster '$NAME' deleted"; exit 0
fi

for t in kwokctl kubectl; do
  command -v "$t" >/dev/null || { echo "missing $t -- install it yourself (e.g. 'brew install kwok kubectl') and rerun"; exit 1; }
done
mkdir -p "$(dirname "$KCFG")"
if ! kubectl get --raw=/readyz --request-timeout=5s >/dev/null 2>&1; then
  kwokctl --name "$NAME" create cluster --runtime binary --kubeconfig "$KCFG" --wait 3m
fi

node() {  # node <name> <instance-type> <role> <cpu> <memory> [extra allocatable yaml]
  cat <<YAML
apiVersion: v1
kind: Node
metadata:
  name: $1
  annotations: { kwok.x-k8s.io/node: fake, node.alpha.kubernetes.io/ttl: "0" }
  labels:
    kubernetes.io/hostname: $1
    kubernetes.io/os: linux
    kubernetes.io/arch: amd64
    node.kubernetes.io/instance-type: $2
    topology.kubernetes.io/zone: us-east-2a
    role: $3
    type: kwok
spec:
  taints: [{ key: kwok.x-k8s.io/node, value: fake, effect: NoSchedule }]
status:
  allocatable: { cpu: "$4", memory: $5, pods: "110"$6 }
  capacity:    { cpu: "$4", memory: $5, pods: "110"$6 }
  nodeInfo:
    architecture: amd64
    operatingSystem: linux
    osImage: Amazon Linux 2023 (fake, KWOK)
    kernelVersion: 6.12.0-fake
    containerRuntimeVersion: containerd://2.1.0-fake
    kubeletVersion: v1.36.0-kwok
---
YAML
}
{
  node system-0 m7i.xlarge system 4 16Gi ""
  for i in 0 1; do node "gpu-worker-$i" p5.48xlarge gpu-worker 192 2048Gi ', nvidia.com/gpu: "8", vpc.amazonaws.com/efa: "32"'; done
  for i in 0 1; do node "trn-worker-$i" trn2.48xlarge trn-worker 192 2048Gi ', aws.amazon.com/neuron: "16", vpc.amazonaws.com/efa: "16"'; done
} | kubectl apply -f -

kubectl wait --for=condition=Ready node --all --timeout=120s
kubectl get nodes -L role,node.kubernetes.io/instance-type
echo "KWOK cluster ready. kubeconfig: $KCFG  (picked up by comic.laptop.env(); panels 1 and 4 now run)"
