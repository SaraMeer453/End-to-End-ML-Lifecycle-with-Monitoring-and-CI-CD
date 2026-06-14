# exporter/metrics.py
# Defines all Prometheus metrics used across the MLOps pipeline.
# Import this module wherever you need to record or expose metrics.

from prometheus_client import Counter, Gauge, Histogram

# --- Model Metrics ---

# Current validation accuracy of the deployed model (between 0.0 and 1.0)
model_accuracy = Gauge(
    "model_accuracy",
    "Current validation accuracy of the deployed model"
)

# Which version of the model is currently loaded (e.g. 1, 2, 3...)
model_version = Gauge(
    "model_version",
    "Current model version number"
)

# --- Data Pipeline Metrics ---

# Total number of individual records ingested from the API since startup
records_processed_total = Counter(
    "records_processed_total",
    "Total number of records ingested from the API since startup"
)

# How many times the model has been retrained since startup
retrain_count_total = Counter(
    "retrain_count_total",
    "Total number of times the model has been retrained"
)

# Set to 1 when distribution drift is detected in the current batch, 0 otherwise
distribution_drift_detected = Gauge(
    "distribution_drift_detected",
    "1 if distribution drift detected in current batch, 0 otherwise"
)

# How many new features have appeared in the schema since startup
feature_added = Counter(
    "feature_added",
    "Number of features added to the schema since startup"
)

# How many features have disappeared from the schema since startup
feature_removed = Counter(
    "feature_removed",
    "Number of features removed from the schema since startup"
)

# How many times the /records endpoint returned a 503 error
datalake_unavailable = Counter(
    "datalake_unavailable",
    "Number of times the /records endpoint returned 503"
)

# Histogram of /predict endpoint response times in seconds
response_delay_seconds = Histogram(
    "response_delay_seconds",
    "Latency of each /predict API call in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)
