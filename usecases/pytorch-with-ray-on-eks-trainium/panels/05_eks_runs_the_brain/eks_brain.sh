#!/usr/bin/env bash
# Panel 5 -- "And who patches etcd at 3am?"  Not you.
#
# Read-only look at an EKS cluster, then the eksctl config that declares one.
#   laptop:   python -m comic.laptop up && ./eks_brain.sh       (AWS emulator, cluster comic-ray)
#   real AWS: CLUSTER=<name> REGION=<region> ./eks_brain.sh     (read-only calls + eksctl --dry-run)
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${COMIC_LAPTOP:-0}" == 1 ]]; then
  CLUSTER=${CLUSTER:-$COMIC_CLUSTER}; REGION=${REGION:-$AWS_REGION}
  echo ">> laptop: AWS emulator at $AWS_ENDPOINT_URL (account $(aws sts get-caller-identity --query Account --output text))"
else
  CLUSTER=${CLUSTER:-$(kubectl config view --minify -o jsonpath='{.contexts[0].context.cluster}' | cut -d. -f1)}
  REGION=${REGION:-$(kubectl config view --minify -o jsonpath='{.contexts[0].context.cluster}' | cut -d. -f2)}
fi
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

echo ">> declaring a new cluster: data plane only"
if [[ "${COMIC_LAPTOP:-0}" == 1 ]]; then
  # The emulator has no eksctl version catalog (DescribeClusterVersions), so check the file offline.
  python - <<'EOF'
import yaml
c = yaml.safe_load(open("eks_cluster.yaml"))
assert c["kind"] == "ClusterConfig" and "controlPlane" not in c, "you never declare the control plane"
for ng in c["managedNodeGroups"]:
    print(f"   nodegroup {ng['name']:12s} {ng['instanceType']:15s} x{ng['desiredCapacity']}"
          f"{'  efaEnabled' if ng.get('efaEnabled') else ''}")
print("   (no API server / etcd section: EKS runs them)")
EOF
  echo "SUCCESS (laptop: eksctl dry-run needs real AWS -- run without COMIC_LAPTOP to render it)"
else
  eksctl create cluster -f eks_cluster.yaml --dry-run > /tmp/eks_cluster.rendered.yaml
  grep -E '^\s+(name|instanceType|efaEnabled|desiredCapacity):' /tmp/eks_cluster.rendered.yaml | sed 's/^/   /'
  echo "SUCCESS (rendered config: /tmp/eks_cluster.rendered.yaml)"
fi
