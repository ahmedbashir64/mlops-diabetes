#!/usr/bin/env bash
# Stop all billable resources after the demo.   ./aws/teardown_aws.sh <region> [--all]
#   default : scale ECS service to 0 (no Fargate cost; everything else kept for re-demo)
#   --all   : delete service, cluster, ECR images/repo, log group, SG, roles, S3 bucket, budget
set -euo pipefail
REGION="${1:?usage: $0 <region> [--all]}"; MODE="${2:-}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

echo "Scaling ECS service to 0..."
aws ecs update-service --cluster diabetes-mlops --service diabetes-api --desired-count 0 >/dev/null 2>&1 || true
[ "$MODE" = "--all" ] || { echo "Done (service at 0 tasks, no compute cost). Use --all to delete everything."; exit 0; }

echo "Deleting everything..."
aws ecs delete-service --cluster diabetes-mlops --service diabetes-api --force >/dev/null 2>&1 || true
sleep 20
aws ecs delete-cluster --cluster diabetes-mlops >/dev/null 2>&1 || true
aws ecr delete-repository --repository-name diabetes-recommendation-api --force >/dev/null 2>&1 || true
aws logs delete-log-group --log-group-name /ecs/diabetes-recommendation-api 2>/dev/null || true
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=diabetes-api-sg --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || echo None)
[ "$SG" = "None" ] || aws ec2 delete-security-group --group-id "$SG" 2>/dev/null || true
aws iam delete-role-policy --role-name diabetes-github-deploy-role --policy-name deploy-least-privilege 2>/dev/null || true
aws iam delete-role --role-name diabetes-github-deploy-role 2>/dev/null || true
aws iam detach-role-policy --role-name diabetes-ecs-execution-role --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy 2>/dev/null || true
aws iam delete-role --role-name diabetes-ecs-execution-role 2>/dev/null || true
BUCKET="diabetes-mlops-artifacts-${ACCOUNT}-${REGION}"
aws s3 rm "s3://$BUCKET" --recursive >/dev/null 2>&1 || true
aws s3api delete-objects --bucket "$BUCKET" --delete "$(aws s3api list-object-versions --bucket "$BUCKET" --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json 2>/dev/null)" >/dev/null 2>&1 || true
aws s3api delete-bucket --bucket "$BUCKET" 2>/dev/null || true
aws budgets delete-budget --account-id "$ACCOUNT" --budget-name diabetes-mlops-monthly 2>/dev/null || true
echo "All project resources deleted (GitHub OIDC provider kept; delete manually if unused)."
