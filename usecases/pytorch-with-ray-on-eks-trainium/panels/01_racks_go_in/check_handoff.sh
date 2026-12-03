#!/usr/bin/env bash
# Panel 1 -- Racks go in: the last human job.
#
# DevOps racks the servers, installs the OS and Kubernetes, and hands over a
# kubeconfig. Everything after this is software. This script is the handoff
# check: can we reach the API server, and is every machine a Ready node with
# an OS, a kernel, a container runtime and a kubelet?
#
#   ./check_handoff.sh                 # uses your current kubeconfig context
#   KUBECONFIG=~/.kube/other ./check_handoff.sh
#
# On bare metal the install itself is `kubeadm init --config kubeadm-init.yaml`
# on the first control-plane host (see kubeadm-init.yaml); on AWS it is EKS
# (panel 5).
set -euo pipefail

echo ">> context: $(kubectl config current-context)"
echo ">> API server:"
echo "   readyz: $(kubectl get --raw='/readyz' --request-timeout=20s)"
kubectl version -o yaml --request-timeout=20s | grep -E 'gitVersion' | sed 's/^/   /'

echo ">> machines handed over:"
kubectl get nodes --request-timeout=20s -o custom-columns='NODE:.metadata.name,READY:.status.conditions[?(@.type=="Ready")].status,OS:.status.nodeInfo.osImage,KERNEL:.status.nodeInfo.kernelVersion,RUNTIME:.status.nodeInfo.containerRuntimeVersion,KUBELET:.status.nodeInfo.kubeletVersion'

total=$(kubectl get nodes --no-headers --request-timeout=20s | wc -l | tr -d ' ')
ready=$(kubectl get nodes --no-headers --request-timeout=20s | awk '$2 ~ /^Ready/' | wc -l | tr -d ' ')
echo ">> $ready/$total nodes Ready"
[[ "$ready" -eq "$total" && "$total" -gt 0 ]] && echo "SUCCESS: handoff complete -- badge out." || { echo "NOT READY"; exit 1; }
