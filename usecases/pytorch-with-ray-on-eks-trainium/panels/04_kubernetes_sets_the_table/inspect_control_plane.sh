#!/usr/bin/env bash
# Panel 4 -- Kubernetes sets the table: control plane + worker nodes.
#
# Read-only. Shows the control-plane components and the default ports from the
# comic, then proves "your pods land on the workers, never on my brain".
#   ./inspect_control_plane.sh
#
# Default ports (kubernetes.io "Ports and Protocols"):
#   kube-apiserver 6443 | etcd 2379-2380 | kube-scheduler 10259
#   kube-controller-manager 10257 | kubelet 10250
set -euo pipefail
T=--request-timeout=20s

echo ">> API server health, component by component (/readyz?verbose):"
kubectl get --raw='/readyz?verbose' $T | grep -E 'etcd|informer-sync|ping|log|readyz check' | sed 's/^/   /'

echo ">> API server endpoint (6443 self-managed; EKS fronts it on 443):"
kubectl get endpointslices -n default -l kubernetes.io/service-name=kubernetes $T \
  -o jsonpath='   API server IPs: {.items[*].endpoints[*].addresses[*]}   ports: {.items[*].ports[*].port}{"\n"}'

echo ">> control-plane pods visible in kube-system (kubeadm: apiserver/etcd/scheduler/controller-manager):"
cp=$(kubectl get pods -n kube-system $T -l tier=control-plane -o name 2>/dev/null || true)
if [[ -n "$cp" ]]; then
  kubectl get pods -n kube-system $T -l tier=control-plane -o wide
else
  echo "   none -- the control plane is not running on any node you can see (managed, e.g. EKS: panel 5)"
fi

echo ">> nodes and taints (control-plane nodes carry node-role.kubernetes.io/control-plane:NoSchedule):"
kubectl get nodes $T -o custom-columns='NODE:.metadata.name,TAINTS:.spec.taints[*].key,KUBELET_PORT:.status.daemonEndpoints.kubeletEndpoint.Port'

echo ">> where would a plain pod go? (server-side dry run, nothing is created)"
kubectl apply --dry-run=server -f "$(dirname "$0")/worker_pod.yaml" $T
echo "SUCCESS"
