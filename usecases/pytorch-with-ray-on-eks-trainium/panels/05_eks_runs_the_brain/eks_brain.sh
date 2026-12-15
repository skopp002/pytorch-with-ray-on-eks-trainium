#!/usr/bin/env bash
# Panel 5 -- "And who patches etcd at 3am?"  Not you.
#
# Read-only look at an EKS cluster, then the eksctl config that declares one.
#   CLUSTER=<name> REGION=<region> ./eks_brain.sh     (read-only calls + eksctl --dry-run)
set -euo pipefail
cd "$(dirname "$0")"
CLUSTER=${CLUSTER:-$(kubectl config view --minify -o jsonpath='{.contexts[0].context.cluster}' | cut -d. -f1)}
REGION=${REGION:-$(kubectl config view --minify -o jsonpath='{.contexts[0].context.cluster}' | cut -d. -f2)}
echo ">> cluster=$CLUSTER region=$REGION"

echo ">> the brain, as AWS shows it -- just an endpoint:"
aws eks describe-cluster --name "$CLUSTER" --region "$REGION" \
  --query 'cluster.{status:status,version:version,endpoint:endpoint}' --output table

echo ">> EC2 instances in YOUR account tagged for this cluster (workers only -- no apiserver/etcd hosts):"
aws ec2 describe-instances --region "$REGION" \
  --filters "Name=tag:eks:cluster-name,Values=$CLUSTER" "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[].{type:InstanceType,nodegroup:Tags[?Key==`eks:nodegroup-name`]|[0].Value}' \
  --output table

echo ">> your data plane (node groups you own):"
for ng in $(aws eks list-nodegroups --cluster-name "$CLUSTER" --region "$REGION" --query 'nodegroups[]' --output text); do
  aws eks describe-nodegroup --cluster-name "$CLUSTER" --nodegroup-name "$ng" --region "$REGION" \
    --query 'nodegroup.[nodegroupName,instanceTypes[0],scalingConfig.desiredSize,labels.role]' --output text \
    | awk '{printf "   %-12s %-15s x%-2s role=%s\n", $1, $2, $3, $4}'
done

# CLUSTER_CONFIG: the eksctl config this cluster was created from (the notebook passes .state/aws/cluster.yaml).
# Without it, render the full-size example (2 x p5.48xlarge + EFA) with eksctl --dry-run.
if [[ -n "${CLUSTER_CONFIG:-}" ]]; then
  echo ">> the config that declared this cluster: node groups only, no control-plane hosts"
  RENDERED=$CLUSTER_CONFIG
else
  echo ">> declaring a new cluster (the full-size example): node groups only, no control-plane hosts"
  RENDERED=/tmp/eks_cluster.rendered.yaml
  eksctl create cluster -f eks_cluster.yaml --dry-run > "$RENDERED"
fi
grep -E '^\s+(name|instanceType|efaEnabled|desiredCapacity):' "$RENDERED" | sed 's/^/   /'
echo "SUCCESS (config: $RENDERED)"
