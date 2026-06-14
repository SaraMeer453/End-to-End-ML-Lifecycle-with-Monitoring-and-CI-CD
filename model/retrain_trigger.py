# model/retrain_trigger.py
# Orchestrates auto-retraining: calls train.py, updates Prometheus,
# and sends a Slack notification with the result.

import os
import sys
import logging
import requests
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
from exporter.metrics import retrain_count_total  # noqa: E402
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL", "")


def send_slack_notification(message: str):
    """
    Send a message to Slack via the incoming webhook URL.
    If SLACK_WEBHOOK_URL is not set, just log and skip.
    """
    if not SLACK_WEBHOOK_URL or SLACK_WEBHOOK_URL.startswith("https://hooks.slack.com/services/YOUR"):
        logger.info(f"[Slack not configured] Would have sent: {message}")
        return

    try:
        payload = {"text": message}
        response = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=5)
        if response.status_code == 200:
            logger.info("Slack notification sent successfully.")
        else:
            logger.warning(
                f"Slack notification failed: {response.status_code} {response.text}"
            )
    except Exception as e:
        logger.error(f"Error sending Slack notification: {e}")


def run_retraining(reason: str = "unknown"):
    """
    Main retraining entry point called by ingestion.py.
    1. Runs training
    2. Increments Prometheus counter
    3. Sends Slack notification
    """
    logger.info(f"run_retraining() called. Reason: {reason}")

    try:
        # Import here to avoid circular imports
        from model.train import train_model

        result = train_model(reason=reason)

        # Increment how many times we've retrained
        retrain_count_total.inc()

        accuracy = result["accuracy"]
        version = result["version"]
        model_path = result["model_path"]

        logger.info(
            f"Retraining complete. "
            f"Version: {version}, Accuracy: {accuracy:.4f}"
        )

        # Notify Slack that retraining happened
        send_slack_notification(
            f":arrows_counterclockwise: *Model Retrained*\n"
            f"• Reason: {reason}\n"
            f"• New version: v{version}\n"
            f"• Accuracy: {accuracy:.4f}\n"
            f"• Model path: {model_path}"
        )

        return result

    except Exception as e:
        logger.error(f"Retraining failed inside run_retraining: {e}")
        send_slack_notification(
            f":x: *Retraining Failed*\n"
            f"• Reason: {reason}\n"
            f"• Error: {str(e)}"
        )
        raise
