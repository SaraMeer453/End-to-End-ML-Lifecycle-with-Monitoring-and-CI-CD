# ingestion/ingestion.py
# Polls the live API endpoint, stores records, detects schema changes,
# detects distribution drift, and triggers retraining when needed.

import os
import time
import logging
import json
import pandas as pd
import requests
from dotenv import load_dotenv
from pathlib import Path

# Import our Prometheus metrics
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from exporter.metrics import (  # noqa: E402
    records_processed_total,
    distribution_drift_detected,
    feature_added,
    feature_removed,
    datalake_unavailable,
)
from ingestion.drift_detector import DriftDetector  # noqa: E402

# Load environment variables from .env file
load_dotenv()

# --- Configuration (read from .env, with sensible defaults) ---
API_URL = "http://149.40.228.124:6500/records"
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", 30))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.15))
DATA_FILE = "data/records.csv"      # Where we save all ingested records
SCHEMA_FILE = "data/schema.json"    # Where we persist the last-known schema

# Minimum number of new records before retraining is triggered by volume alone
RETRAIN_RECORD_THRESHOLD = 100

# Set up logging so we can see what's happening in the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_known_schema() -> list:
    """Load the previously saved schema from disk, or return empty list."""
    if Path(SCHEMA_FILE).exists():
        with open(SCHEMA_FILE, "r") as f:
            return json.load(f)
    return []


def save_schema(schema: list):
    """Persist the current schema to disk so we survive restarts."""
    Path("data").mkdir(exist_ok=True)
    with open(SCHEMA_FILE, "w") as f:
        json.dump(schema, f)


def detect_schema_changes(old_schema: list, new_schema: list) -> tuple:
    """
    Compare old and new schema lists.
    Returns (added_features, removed_features) as lists.
    """
    old_set = set(old_schema)
    new_set = set(new_schema)
    added = list(new_set - old_set)
    removed = list(old_set - new_set)
    return added, removed


def parse_records(raw_records: list, schema: list) -> pd.DataFrame:
    """
    Convert the raw JSON records list into a pandas DataFrame.
    The API returns records as {"features": [...], "label": N}
    We expand the features list into columns named by the schema.
    """
    rows = []
    for rec in raw_records:
        features = rec.get("features", [])
        label = rec.get("label", None)
        # Build a dict: {feature_name: value, ..., "label": value}
        row = {schema[i]: features[i] for i in range(len(features))}
        row["label"] = label
        rows.append(row)
    return pd.DataFrame(rows)


def append_to_csv(df: pd.DataFrame):
    """Append new records to our local CSV file."""
    Path("data").mkdir(exist_ok=True)
    file_exists = Path(DATA_FILE).exists()
    # Write header only the first time
    df.to_csv(DATA_FILE, mode="a", header=not file_exists, index=False)
    logger.info(f"Saved {len(df)} records to {DATA_FILE}")


def count_stored_records() -> int:
    """Count how many records we have stored so far."""
    if not Path(DATA_FILE).exists():
        return 0
    try:
        df = pd.read_csv(DATA_FILE)
        return len(df)
    except Exception:
        return 0


def trigger_retraining(reason: str):
    """
    Called whenever retraining should happen.
    Imports and runs the retraining logic from model/retrain_trigger.py
    """
    logger.info(f"=== RETRAINING TRIGGERED: {reason} ===")
    try:
        from model.retrain_trigger import run_retraining
        run_retraining(reason=reason)
    except Exception as e:
        logger.error(f"Retraining failed: {e}")


def run_ingestion_loop():
    """
    Main loop: polls the API, processes data, detects issues,
    and triggers retraining when needed.
    """
    logger.info("Starting ingestion loop...")

    # Load the schema we saw last time (empty on first run)
    known_schema = load_known_schema()

    # Initialise the drift detector
    drift_detector = DriftDetector(threshold=DRIFT_THRESHOLD)

    # Track how many records existed at the last retrain
    records_at_last_retrain = count_stored_records()

    while True:
        logger.info(f"Polling {API_URL} ...")

        try:
            response = requests.get(API_URL, timeout=10)

            # --- Handle 503: data source unavailable ---
            if response.status_code == 503:
                logger.warning("API returned 503 — data source unavailable.")
                datalake_unavailable.inc()      # Increment Prometheus counter
                # (Slack alert fires automatically via Alertmanager rule)
                time.sleep(POLL_INTERVAL)
                continue

            # --- Handle unexpected errors ---
            if response.status_code != 200:
                logger.error(f"Unexpected status code: {response.status_code}")
                time.sleep(POLL_INTERVAL)
                continue

            # --- Parse the response ---
            raw_data = response.json()

            # The API returns a flat list of records (no separate schema key)
            # We infer the schema from how many features each record has
            if not raw_data:
                logger.warning("Received empty batch — skipping.")
                time.sleep(POLL_INTERVAL)
                continue

            # Infer feature count from first record
            num_features = len(raw_data[0].get("features", []))
            # Build schema names: feature_0, feature_1, ...
            current_schema = [f"feature_{i}" for i in range(num_features)]

            # --- Schema Change Detection ---
            if known_schema:
                added, removed = detect_schema_changes(
                    known_schema, current_schema
                )
                if added:
                    logger.warning(f"New features detected: {added}")
                    for _ in added:
                        feature_added.inc()
                    # Retraining needed because feature pipeline must change
                    trigger_retraining(
                        f"Schema change — features added: {added}"
                    )

                if removed:
                    logger.warning(f"Features removed: {removed}")
                    for _ in removed:
                        feature_removed.inc()
                    trigger_retraining(
                        f"Schema change — features removed: {removed}"
                    )
            else:
                logger.info(f"First run — schema established: {current_schema}")

            # Save the updated schema
            known_schema = current_schema
            save_schema(known_schema)

            # --- Parse records into a DataFrame ---
            df = parse_records(raw_data, current_schema)
            feature_cols = [c for c in df.columns if c != "label"]
            features_array = df[feature_cols].values

            # Update Prometheus counter for ingested records
            records_processed_total.inc(len(df))
            logger.info(f"Ingested {len(df)} records. "
                        f"Total stored: {count_stored_records() + len(df)}")

            # --- Distribution Drift Detection ---
            drift = drift_detector.detect(features_array)
            if drift:
                distribution_drift_detected.set(1)
                logger.warning("Distribution drift detected!")
                trigger_retraining("Distribution drift detected in incoming data")
            else:
                distribution_drift_detected.set(0)
                logger.info("No drift detected.")

            # --- Save records to CSV ---
            append_to_csv(df)

            # --- Volume-based retraining trigger ---
            total_records = count_stored_records()
            if total_records - records_at_last_retrain >= RETRAIN_RECORD_THRESHOLD:
                trigger_retraining(
                    f"Accumulated {RETRAIN_RECORD_THRESHOLD} new records"
                )
                records_at_last_retrain = total_records

        except requests.exceptions.ConnectionError:
            logger.error("Connection error — cannot reach API.")
            datalake_unavailable.inc()
        except requests.exceptions.Timeout:
            logger.error("Request timed out.")
            datalake_unavailable.inc()
        except Exception as e:
            logger.error(f"Unexpected error during ingestion: {e}")

        # Wait before polling again
        logger.info(f"Sleeping {POLL_INTERVAL} seconds until next poll...")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    run_ingestion_loop()
