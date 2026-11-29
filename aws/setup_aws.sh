#!/usr/bin/env bash
# One-time AWS setup for the diabetes recommendation API (idempotent: safe to re-run).
#
#   ./aws/setup_aws.sh <aws-region> <budget-alert-email> [allowed-cidr]
#   e.g. ./aws/setup_aws.sh ap-south-1 you@example.com
#
# Creates: monthly budget alert, ECR repo (scan on push + lifecycle), S3 artifact bucket
# (private, versioned, encrypted), CloudWatch log group (14-day retention), ECS task
# execution role, GitHub OIDC provider + least-privilege deploy role, ECS Fargate cluster,
# security group (port 8080 only) and an ECS service (desired 0 until CI deploys an image).
set -euo pipefail

REGION="${1:?usage: $0 <region> <budget-email> [allowed-cidr]}"
BUDGET_EMAIL="${2:?usage: $0 <region> <budget-email> [allowed-cidr]}"
ALLOWED_CIDR="${3:-0.0.0.0/0}"       # pass "<your-ip>/32" to restrict the demo endpoint further
GITHUB_REPO="${GITHUB_REPO:-ahmedbashir64/mlops-diabetes}"
PROJECT="diabetes"
ECR_REPO="diabetes-recommendation-api"
CLUSTER="diabetes-mlops"
SERVICE="diabetes-api"
LOG_GROUP="/ecs/diabetes-recommendation-api"
EXEC_ROLE="diabetes-ecs-execution-role"
DEPLOY_ROLE="diabetes-github-deploy-role"
BUDGET_USD="${BUDGET_USD:-10}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

HERE="$(cd "$(dirname "$0")" && pwd)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="${PROJECT}-mlops-artifacts-${ACCOUNT}-${REGION}"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

say "Account $ACCOUNT, region $REGION, repo $GITHUB_REPO"

# 1. Budget alert (Budgets API is global; created before anything billable)
say "Budget alert: \$$BUDGET_USD/month, email at 50% and 80% actual, 100% forecast"
if ! aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "${PROJECT}-mlops-monthly" >/dev/null 2>&1; then
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"${PROJECT}-mlops-monthly\",\"BudgetLimit\":{\"Amount\":\"$BUDGET_USD\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
    --notifications-with-subscribers \
      "[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":50},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]},
        {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]},
        {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]"
fi

# 2. ECR repository
say "ECR repository $ECR_REPO (scan on push, keep last 10 images)"
aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1 || \
  aws ecr create-repository --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true --encryption-configuration encryptionType=AES256 >/dev/null
aws ecr put-lifecycle-policy --repository-name "$ECR_REPO" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep last 10","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}' >/dev/null

# 3. S3 artifact bucket
say "S3 bucket $BUCKET (private, versioned, encrypted)"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [ "$REGION" = "us-east-1" ]; then aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null; fi
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'

# 4. CloudWatch logs
say "CloudWatch log group $LOG_GROUP (14-day retention)"
aws logs create-log-group --log-group-name "$LOG_GROUP" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 14

# 5. ECS task execution role (pull from ECR, write logs)
say "IAM role $EXEC_ROLE"
if ! aws iam get-role --role-name "$EXEC_ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$EXEC_ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
fi
aws iam attach-role-policy --role-name "$EXEC_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy

# 6. GitHub OIDC provider + deploy role (no long-lived keys)
say "GitHub OIDC provider + least-privilege deploy role $DEPLOY_ROLE"
OIDC_ARN="arn:aws:iam::${ACCOUNT}:oidc-provider/token.actions.githubusercontent.com"
aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1 || \
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null
# GitHub may issue "repo:OWNER@OWNER_ID/REPO@REPO_ID:..." (immutable IDs); accept both formats
OWNER="${GITHUB_REPO%%/*}"; NAME="${GITHUB_REPO##*/}"
REPO_JSON=$(curl -fsSL "https://api.github.com/repos/$GITHUB_REPO" || echo '{}')
OWNER_ID=$(printf '%s' "$REPO_JSON" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("owner",{}).get("id",""))')
REPO_ID=$(printf '%s' "$REPO_JSON" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("id",""))')
SUB_IDS="${OWNER}@${OWNER_ID}/${NAME}@${REPO_ID}"
TRUST=$(sed -e "s#ACCOUNT_ID#$ACCOUNT#g" -e "s#GITHUB_SUB_WITH_IDS#$SUB_IDS#g" -e "s#GITHUB_REPO#$GITHUB_REPO#g" "$HERE/iam/github-oidc-trust.json")
if aws iam get-role --role-name "$DEPLOY_ROLE" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$DEPLOY_ROLE" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$DEPLOY_ROLE" --assume-role-policy-document "$TRUST" >/dev/null
fi
POLICY=$(sed -e "s#ACCOUNT_ID#$ACCOUNT#g" -e "s#AWS_REGION#$REGION#g" "$HERE/iam/github-deploy-policy.json")
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy-least-privilege --policy-document "$POLICY"

# 7. ECS cluster (brand-new accounts must create the ECS service-linked role first)
say "ECS Fargate cluster $CLUSTER"
if ! aws iam get-role --role-name AWSServiceRoleForECS >/dev/null 2>&1; then
  aws iam create-service-linked-role --aws-service-name ecs.amazonaws.com >/dev/null
  echo "   created ECS service-linked role, waiting for IAM propagation..."; sleep 15
fi
STATUS=$(aws ecs describe-clusters --clusters "$CLUSTER" --query 'clusters[0].status' --output text 2>/dev/null || echo NONE)
[ "$STATUS" = "ACTIVE" ] || aws ecs create-cluster --cluster-name "$CLUSTER" \
  --capacity-providers FARGATE --settings name=containerInsights,value=disabled >/dev/null

# 8. Networking: default VPC public subnets + SG allowing only 8080
say "Security group (TCP 8080 from $ALLOWED_CIDR only)"
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
[ "$VPC" != "None" ] || { echo "No default VPC in $REGION - create one: aws ec2 create-default-vpc"; exit 1; }
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=default-for-az,Values=true \
          --query 'Subnets[].SubnetId' --output text | tr '\t' ',')
SG=$(aws ec2 describe-security-groups --filters Name=vpc-id,Values="$VPC" Name=group-name,Values=diabetes-api-sg \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name diabetes-api-sg --vpc-id "$VPC" \
       --description "diabetes API: inbound 8080 only" --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8080 --cidr "$ALLOWED_CIDR" >/dev/null
fi

# 9. Task definition (fill account/region into the repo file) + service at desired=0
say "Task definition + ECS service $SERVICE (desired 0 until the first CI deploy)"
sed -i.bak -e "s#ACCOUNT_ID#$ACCOUNT#g" -e "s#\"AWS_REGION\"#\"$REGION\"#g" "$HERE/ecs-task-definition.json" && rm -f "$HERE/ecs-task-definition.json.bak"
TD_JSON=$(sed "s#PLACEHOLDER_REPLACED_BY_CI#${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${ECR_REPO}:bootstrap#" "$HERE/ecs-task-definition.json")
TD_ARN=$(aws ecs register-task-definition --cli-input-json "$TD_JSON" --query taskDefinition.taskDefinitionArn --output text)
SVC=$(aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" --query 'services[0].status' --output text 2>/dev/null || echo NONE)
if [ "$SVC" != "ACTIVE" ]; then
  aws ecs create-service --cluster "$CLUSTER" --service-name "$SERVICE" --task-definition "$TD_ARN" \
    --desired-count 0 --launch-type FARGATE \
    --deployment-configuration "maximumPercent=200,minimumHealthyPercent=100,deploymentCircuitBreaker={enable=true,rollback=true}" \
    --network-configuration "awsvpcConfiguration={subnets=[$SUBNETS],securityGroups=[$SG],assignPublicIp=ENABLED}" >/dev/null
fi

cat <<EOF

=====================================================================
 AWS setup complete. Add these to GitHub -> Settings -> Secrets and variables -> Actions
---------------------------------------------------------------------
 Secret    AWS_ROLE_ARN    = arn:aws:iam::${ACCOUNT}:role/${DEPLOY_ROLE}
 Variable  AWS_REGION      = ${REGION}
 Variable  ECR_REPOSITORY  = ${ECR_REPO}
 Variable  ECS_CLUSTER     = ${CLUSTER}
 Variable  ECS_SERVICE     = ${SERVICE}
---------------------------------------------------------------------
 Then commit the filled-in task definition:
   git add aws/ecs-task-definition.json && git commit -m "Fill ECS task definition for ${REGION}" && git push
 Artifacts bucket: s3://${BUCKET}
 Confirm the AWS Budgets subscription email sent to ${BUDGET_EMAIL}.
 Teardown after the demo:  ./aws/teardown_aws.sh ${REGION}
=====================================================================
EOF
