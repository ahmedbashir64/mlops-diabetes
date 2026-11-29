#!/usr/bin/env bash
# Find the public IP of the running ECS task and hit /health + /model-info.
set -euo pipefail
CLUSTER="$1"; SERVICE="$2"; PORT="${3:-8080}"
TASK=$(aws ecs list-tasks --cluster "$CLUSTER" --service-name "$SERVICE" --desired-status RUNNING \
       --query 'taskArns[0]' --output text)
ENI=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK" \
      --query "tasks[0].attachments[0].details[?name=='networkInterfaceId'].value" --output text)
IP=$(aws ec2 describe-network-interfaces --network-interface-ids "$ENI" \
     --query 'NetworkInterfaces[0].Association.PublicIp' --output text)
echo "Endpoint: http://$IP:$PORT"
for i in $(seq 1 20); do curl -sf "http://$IP:$PORT/health" && break; sleep 3; done
echo; curl -sf "http://$IP:$PORT/model-info" | head -c 400; echo
