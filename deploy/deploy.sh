#!/bin/bash
# deploy/deploy.sh
# Automates building, pushing, and deploying the ML inference Docker image.

set -e  # Exit immediately if any command fails

# --- Configuration ---
DOCKER_USERNAME="sarahussain"
IMAGE_NAME="mlops-inference"
TAG="${1:-latest}"   # Use first argument as tag, default to "latest"

EC2_HOST="${EC2_HOST:-52.207.67.180}"
EC2_USER="${EC2_USER:-ubuntu}"
SSH_KEY="${EC2_SSH_KEY_PATH:-mlops-key.pem}"

echo "=== Step 1: Building Docker image ==="
docker build -t ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG} -f serving/Dockerfile .

echo "=== Step 2: Pushing image to Docker Hub ==="
docker push ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}

echo "=== Step 3: Deploying to EC2 (${EC2_HOST}) ==="
ssh -i "${SSH_KEY}" -o StrictHostKeyChecking=no ${EC2_USER}@${EC2_HOST} << EOF
  echo "Pulling latest image..."
  docker pull ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}

  echo "Stopping old container (if running)..."
  docker stop mlops-api || true
  docker rm mlops-api || true

  echo "Starting new container..."
  docker run -d --name mlops-api --restart always -p 8000:8000 ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}

  echo "Cleaning up old images..."
  docker image prune -f
EOF

echo "=== Step 4: Verifying health endpoint ==="
sleep 5
curl -f http://${EC2_HOST}:8000/health && echo "" && echo "Deployment successful!"