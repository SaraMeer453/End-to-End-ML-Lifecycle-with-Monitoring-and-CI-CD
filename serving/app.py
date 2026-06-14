# serving/app.py
# FastAPI inference server exposing /predict, /metrics, and /health endpoints.

import os
import sys
import time
import logging
import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from dotenv import load_dotenv

# Add project root to path so we can import exporter/metrics.py
sys.path.insert(0, str(Path(__file__).parent.parent))
from exporter.metrics import (  # noqa: E402
    model_accuracy,
    model_version,
    response_delay_seconds,
    distribution_drift_detected,
    feature_added,
    feature_removed,
    datalake_unavailable,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="MLOps Inference API", version="1.0.0")

# --- Model loading ---
# We'll load the latest model version at startup

MODEL_DIR = os.getenv("MODEL_DIR", "model")


def find_latest_model() -> Path:
    """Find the highest-versioned model_vN.pkl file in MODEL_DIR."""
    model_files = list(Path(MODEL_DIR).glob("model_v*.pkl"))
    if not model_files:
        return None

    # Sort by version number
    def get_version(p):
        try:
            return int(p.stem.replace("model_v", ""))
        except ValueError:
            return 0
    return max(model_files, key=get_version)


# Global model state
current_model = None
current_scaler = None
current_features = None
current_version = 0


def load_model():
    """Load the latest model from disk into memory."""
    global current_model, current_scaler, current_features, current_version

    model_path = find_latest_model()
    if model_path is None:
        logger.warning("No model file found. /predict will be unavailable.")
        return

    artifact = joblib.load(model_path)
    current_model = artifact["model"]
    current_scaler = artifact["scaler"]
    current_features = artifact["features"]

    # Extract version number from filename
    current_version = int(model_path.stem.replace("model_v", ""))

    # Update Prometheus gauges
    model_version.set(current_version)
    # We don't know accuracy here without running validation,
    # so we set a placeholder — the ingestion loop keeps this updated
    logger.info(f"Loaded model version {current_version} from {model_path}")


# Load model when the app starts
# Load model when the app starts, and launch background ingestion loop


@app.on_event("startup")
async def startup_event():
    load_model()

    import threading
    from ingestion.ingestion import run_ingestion_loop

    def ingestion_background():
        try:
            run_ingestion_loop()
        except Exception as e:
            logger.error(f"Ingestion loop crashed: {e}")

    thread = threading.Thread(target=ingestion_background, daemon=True)
    thread.start()
    logger.info("Background ingestion loop started.")


# --- Request/Response schemas ---

class PredictRequest(BaseModel):
    features: list[float]   # e.g. [1.23, 0.45]


class PredictResponse(BaseModel):
    prediction: int          # 0 or 1
    confidence: float        # probability of predicted class
    model_version: int


# --- Endpoints ---

@app.get("/health")
def health():
    """Health check — always returns 200 if the server is up."""
    return {"status": "ok", "model_version": current_version}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Run inference on the provided features.
    Times the response and records it in Prometheus.
    """
    if current_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded yet. Try again shortly."
        )

    start_time = time.time()

    try:
        features_array = np.array(request.features).reshape(1, -1)

        # Scale using the same scaler used during training
        features_scaled = current_scaler.transform(features_array)

        prediction = int(current_model.predict(features_scaled)[0])
        probabilities = current_model.predict_proba(features_scaled)[0]
        confidence = float(probabilities[prediction])

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Always record latency, even on error
        elapsed = time.time() - start_time
        response_delay_seconds.observe(elapsed)

    logger.info(
        f"Prediction: {prediction}, confidence: {confidence:.4f}, "
        f"latency: {elapsed:.4f}s"
    )

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        model_version=current_version
    )


@app.get("/metrics")
def metrics():
    """
    Expose Prometheus metrics in text format.
    Prometheus scrapes this endpoint every 15 seconds.
    """
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.post("/reload-model")
def reload_model():
    """
    Hot-reload the latest model without restarting the server.
    Called automatically after retraining.
    """
    load_model()
    return {
        "status": "reloaded",
        "model_version": current_version
    }


# Debug endpoint used to manually trigger Prometheus metric changes
# so that Alertmanager/Slack alerts can be tested end-to-end.
@app.post("/debug/trigger-alert")
def trigger_alert(alert_type: str):
    """
    DEBUG ENDPOINT: Manually trigger metric changes to test alerting.
    alert_type options: feature_added, feature_removed, drift, low_accuracy,
                         high_latency, datalake_unavailable
    """
    if alert_type == "feature_added":
        feature_added.inc()
    elif alert_type == "feature_removed":
        feature_removed.inc()
    elif alert_type == "drift":
        distribution_drift_detected.set(1)
    elif alert_type == "no_drift":
        distribution_drift_detected.set(0)
    elif alert_type == "low_accuracy":
        model_accuracy.set(0.5)
    elif alert_type == "restore_accuracy":
        model_accuracy.set(0.9)
    elif alert_type == "datalake_unavailable":
        datalake_unavailable.inc()
    elif alert_type == "high_latency":
        # Simulate a slow request by observing a large latency value
        response_delay_seconds.observe(2.5)
    else:
        raise HTTPException(status_code=400, detail="Unknown alert_type")

    return {"status": "triggered", "alert_type": alert_type}
