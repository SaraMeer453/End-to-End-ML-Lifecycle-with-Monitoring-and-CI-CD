[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/NZbV6Puz)

# MLOps Pipeline Project - End-to-End ML Lifecycle with Monitoring and CI/CD


# Sara Meer Hussain - i210644 - Section B

## Project Description

This project implements an end-to-end MLOps pipeline that ingests data from a live API, trains and automatically retrains a binary classifier based on accuracy, drift, and schema changes, deploys the model as a REST API on AWS EC2, exposes Prometheus metrics, and routes alerts to Slack through Alertmanager. The whole observability stack (Prometheus, Grafana, Alertmanager) runs locally through Docker Compose, while the inference API and the ingestion/retraining loop run inside a Docker container on EC2. A GitHub Actions workflow lints and tests the code, builds and pushes the Docker image, and deploys the updated container to EC2 on every push to main.

## Architecture

The data ingestion script polls a live HTTP endpoint every 30 seconds, stores incoming records, checks for schema changes (features added or removed), and checks for distribution drift by comparing batch statistics to a baseline. If drift is detected, a feature is added or removed, accuracy drops below 0.80, or 100 new records accumulate, the training script is triggered automatically. The training script trains a Random Forest classifier, aims for validation accuracy of at least 0.80, and saves a versioned model file (model_v1.pkl, model_v2.pkl, and so on).

The FastAPI server in serving/app.py loads the latest model on startup, exposes /predict, /health, and /metrics endpoints, and also runs the ingestion/retraining loop in a background thread so that all Prometheus metrics update live from the same process that Prometheus scrapes.

Prometheus scrapes the EC2 instance's /metrics endpoint every 15 seconds, evaluates 7 alert rules, and forwards firing/resolved alerts to Alertmanager, which posts them to a Slack channel via an incoming webhook. Grafana visualizes the scraped metrics in a dashboard with 6 panels.

## Project Structure

mlops-project/

├── .github/workflows/mlops-ci.yml      GitHub Actions CI/CD pipeline

├── ingestion/

│   ├── ingestion.py                    Data fetching, schema monitoring, retraining triggers

│   └── drift_detector.py               Distribution drift detection logic

├── model/

│   ├── train.py                        Training script

│   ├── retrain_trigger.py              Auto-retraining orchestration and Slack notification

│   └── model_v1.pkl                    Example serialized model

├── serving/

│   ├── app.py                          FastAPI inference API

│   └── Dockerfile                      Container definition for the inference service

├── exporter/

│   └── metrics.py                      Prometheus metric definitions

├── prometheus/

│   ├── prometheus.yml                  Prometheus scrape configuration

│   └── alert_rules.yml                 7 alert rules

├── alertmanager/

│   ├── alertmanager.yml.template       Alertmanager config template (no real secrets)

│   └── entrypoint.sh                   Substitutes the Slack webhook URL at container start

├── grafana/dashboards/mlops_dashboard.json   Exported Grafana dashboard

├── deploy/deploy.sh                    Build, push, and deploy script

├── tests/

│   ├── test_schema.py                  Schema change detection tests

│   ├── test_drift.py                   Drift detection tests

│   └── test_predict.py                 /predict endpoint tests

├── docker-compose.yml                  Prometheus + Grafana + Alertmanager stack

├── requirements.txt                    Python dependencies

├── .env.example                        Example environment variables (no real secrets)

└── README.md

## Local Setup and Run Instructions

### Prerequisites

- Python 3.12
- Docker Desktop
- Git

### Initial Setup

# Clone the repository and navigate into it, then create and activate a virtual environment:
python -m venv venv
venv\Scripts\activate

# Install dependencies:
pip install -r requirements.txt

# Copy the example environment file and fill in your own values:
cp .env.example .env

# The .env file should contain:
SLACK_WEBHOOK_URL=your-slack-webhook-url
EC2_HOST=your-ec2-public-ip
EC2_USER=ubuntu
MODEL_PATH=model/model_v1.pkl
ACCURACY_THRESHOLD=0.80
DRIFT_THRESHOLD=0.15
POLL_INTERVAL_SECONDS=30

### Running Ingestion and Training Locally

# To run the ingestion loop (which polls the data API, detects schema changes and drift, saves data to data/records.csv, and triggers retraining when needed):

python ingestion/ingestion.py

# To run training manually:
python model/train.py

### Running the Inference API Locally
cd serving
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Once running, the API exposes:

- GET /health - returns {"status": "ok", "model_version": N}
- POST /predict - accepts {"features": [x1, x2]} and returns prediction, confidence, and model_version
- GET /metrics - returns Prometheus-format metrics

### Running Unit Tests
pytest tests/ -v

### Running Lint Checks
flake8 --max-line-length=120 ingestion model serving exporter tests

## AWS Deployment

EDIT THIS WHILE READING: Confirm this IP is still correct before submitting, since EC2 public IPs can change if the instance is stopped and restarted

The inference API is deployed on an AWS EC2 t3.micro instance running Ubuntu.

EC2 Public IP: 52.207.67.180

# The Docker image is built from serving/Dockerfile, pushed to Docker Hub under sarahussain/mlops-inference, and run on the EC2 instance with:
docker run -d --name mlops-api --restart always -p 8000:8000 sarahussain/mlops-inference:latest

### Testing the Deployed API

# From any machine with internet access:
curl http://52.207.67.180:8000/health
curl -X POST http://52.207.67.180:8000/predict -H "Content-Type: application/json" -d "{"features": [1.5, 0.8]}"
curl http://52.207.67.180:8000/metrics

The FastAPI app also runs the ingestion/retraining loop in a background thread, so the metrics exposed at /metrics update continuously as new data is ingested and the model is retrained.

### Manual Deployment Script

deploy/deploy.sh automates building the image, pushing it to Docker Hub, and redeploying it on EC2 via SSH. It expects EC2_HOST, EC2_USER, and the path to the SSH key to be available as environment variables (or it falls back to the defaults set inside the script).

## Docker Compose Observability Stack

The Prometheus, Grafana, and Alertmanager stack runs locally and connects to the EC2 instance's /metrics endpoint.

# To start the stack:
docker compose up -d

# To check status:
docker compose ps

### Prometheus

Prometheus is available at http://localhost:9090. The target list at http://localhost:9090/targets should show the mlops-inference job pointing at 52.207.67.180:8000 with state UP. Alert status can be viewed at http://localhost:9090/alerts.

### Grafana

Grafana is available at http://localhost:3000.

Default login: username admin, password admin (Grafana will prompt to change this on first login).

A Prometheus data source is configured with URL http://prometheus:9090 (this works because both containers share the same Docker Compose network).

The dashboard (exported as grafana/dashboards/mlops_dashboard.json) contains 6 panels:

- Model Accuracy Over Time (line chart of model_accuracy)
- Records Processed Rate (rate of records_processed_total)
- Total Retrains (stat panel showing retrain_count_total)
- Distribution Drift Status (stat panel showing distribution_drift_detected, 0 = green, 1 = red)
- Datalake Unavailable Count (stat panel showing datalake_unavailable_total)
- Response Latency P95 (95th percentile of response_delay_seconds)

To import the dashboard manually: in Grafana, go to Dashboards, New, Import, and upload grafana/dashboards/mlops_dashboard.json.

### Alertmanager

Alertmanager is available at http://localhost:9093.

The alertmanager.yml file is generated at container startup from alertmanager/alertmanager.yml.template by alertmanager/entrypoint.sh, which substitutes the SLACK_WEBHOOK_URL environment variable into the template. This keeps the real webhook URL out of the repository. The generated alertmanager.yml is gitignored.

## Slack Alerts

### Setting Up the Webhook

1. Create a Slack app at api.slack.com/apps, choose "From scratch", and select your workspace.
2. Under Incoming Webhooks, activate webhooks and add a new webhook to your workspace, selecting the channel that will receive alerts (this project uses #mlops-alerts).
3. Copy the generated webhook URL and set it as SLACK_WEBHOOK_URL in your .env file.
4. Add the same value as the SLACK_WEBHOOK_URL secret in the GitHub repository settings if it is needed by the CI/CD pipeline.

### Alert Rules

All 7 alert rules are defined in prometheus/alert_rules.yml:

1. DataLakeUnavailable - fires when increase(datalake_unavailable_total[1m]) > 0, meaning the data source returned a 503 in the last minute.
2. FeatureAdded - fires when increase(feature_added_total[1m]) > 0, meaning a new feature appeared in the incoming schema.
3. FeatureRemoved - fires when increase(feature_removed_total[1m]) > 0, meaning a feature disappeared from the incoming schema.
4. DistributionDrift - fires when distribution_drift_detected == 1, meaning the ingestion script detected a distribution shift in the current batch.
5. FeatureDriftDetected - fires when distribution_drift_detected > 0, a feature-level companion alert to DistributionDrift.
6. HighResponseLatency - fires when the 95th percentile of response_delay_seconds over a 5 minute window exceeds 1 second.
7. LowModelAccuracy - fires when model_accuracy drops below 0.80.

### How Each Alert Was Triggered for Testing

DistributionDrift and FeatureDriftDetected fire naturally during normal operation because the live data source's distribution shifts frequently relative to the baseline, which also triggers automatic retraining.

LowModelAccuracy fires when a retrained model's validation accuracy happens to fall below 0.80, which also happens naturally during the retraining cycles.

FeatureAdded, FeatureRemoved, HighResponseLatency, and DataLakeUnavailable were triggered using a temporary debug endpoint added to serving/app.py during testing (POST /debug/trigger-alert?alert_type=...), which manually increments or sets the relevant Prometheus metric so the alert condition becomes true.


## CI/CD Pipeline

The workflow is defined in .github/workflows/mlops-ci.yml and runs on every push to the main branch. It consists of three jobs:

### Job 1: Lint and Test

Checks out the repository, sets up Python 3.12, installs dependencies from requirements.txt, runs flake8 with a max line length of 120, and runs pytest on the tests directory.

### Job 2: Build and Push Docker Image

Runs only if Job 1 passes. Builds the Docker image from serving/Dockerfile, logs into Docker Hub using the DOCKER_USERNAME and DOCKER_PASSWORD secrets, and pushes the image tagged as both latest and the commit SHA.

### Job 3: Deploy to AWS EC2

Runs only if Job 2 passes. Connects to the EC2 instance over SSH using the EC2_HOST, EC2_USER, and EC2_SSH_KEY secrets, pulls the latest image, stops and removes the old container, starts the new one, prunes old images, and verifies the /health endpoint returns a successful response.

### Required Repository Secrets

The following secrets must be configured under Settings, Secrets and variables, Actions:

- DOCKER_USERNAME - Docker Hub username
- DOCKER_PASSWORD - Docker Hub access token
- EC2_SSH_KEY - private SSH key for the EC2 instance, PEM format
- EC2_HOST - public IP address of the EC2 instance
- EC2_USER - SSH username for the EC2 instance (ubuntu)
- SLACK_WEBHOOK_URL - Slack incoming webhook URL

## Video Demo

# Video link: 
https://drive.google.com/file/d/1TDctdtRcl06Jjvykk8sG0GSPSkrEQeey/view?usp=drive_link
# it got a lil long, sorry for that, watchable on 2x as well. also, by the end of the video, my aws logged out, but you can see the instance running and the status check 3/3 behind the sign in pop-up. 
i have also added a photo of the ec2 instance thingy in my screenshots folder in my project folder that i submitted.. and yeah there was a gcr comment about link of the github repo is also to be submitted, idk where to do that, ima just put it below. thanks and bye.
https://github.com/NUCES-ISB/course-project-SaraMeer453


The video demonstrates: live data ingestion and schema/drift logging in the terminal, a Slack alert firing, the Grafana dashboard showing live metrics, and a passing GitHub Actions workflow run.

## Notes and Known Behavior

The drift detector compares the mean of each feature in the current batch to a baseline using a threshold of 0.15 standard deviations. Because the live data source's distribution varies considerably between batches, drift is detected frequently, which causes the model to retrain often during normal operation. This is expected behavior given the live data source and demonstrates the auto-retraining pipeline working as intended.

Model files (model_v*.pkl) other than model_v1.pkl are excluded from version control since they are generated artifacts. Running the ingestion or training scripts will regenerate new versioned model files locally.

Data files (data/records.csv and data/schema.json) are also excluded from version control and will be created automatically when the ingestion script runs.