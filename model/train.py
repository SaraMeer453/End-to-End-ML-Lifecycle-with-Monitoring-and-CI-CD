# model/train.py
# Trains a binary classifier on the ingested data.
# Keeps retraining until validation accuracy >= 0.80 (or max iterations reached).

import os
import sys
import logging
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv

# Make sure we can import from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from exporter.metrics import model_accuracy, model_version  # noqa: E402
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# --- Configuration ---
DATA_FILE = "data/records.csv"
MODEL_DIR = "model"
ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD", 0.80))
MAX_ITERATIONS = 10  # Maximum retraining attempts before giving up


def get_next_version() -> int:
    """
    Scan the model directory for existing model_vN.pkl files
    and return the next version number.
    """
    existing = list(Path(MODEL_DIR).glob("model_v*.pkl"))
    if not existing:
        return 1
    versions = []
    for f in existing:
        try:
            # Extract the number from model_v1.pkl -> 1
            v = int(f.stem.replace("model_v", ""))
            versions.append(v)
        except ValueError:
            pass
    return max(versions) + 1


def load_data() -> tuple:
    """
    Load records from CSV and return (X, y) arrays.
    Drops rows with missing values.
    """
    if not Path(DATA_FILE).exists():
        raise FileNotFoundError(
            f"No data file found at {DATA_FILE}. "
            "Run ingestion first."
        )

    df = pd.read_csv(DATA_FILE)
    df = df.dropna()

    if len(df) < 10:
        raise ValueError(
            f"Not enough data to train: only {len(df)} rows found."
        )

    # All columns except 'label' are features
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    logger.info(f"Loaded {len(df)} records with {len(feature_cols)} features.")
    return X, y, feature_cols


def train_model(reason: str = "manual") -> dict:
    """
    Main training function.
    Tries up to MAX_ITERATIONS times to reach ACCURACY_THRESHOLD.
    Returns a dict with model path, version, and accuracy.
    """
    logger.info(f"Starting training (reason: {reason})")

    X, y, feature_cols = load_data()

    # Split into training (80%) and validation (20%) sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features — RandomForest doesn't strictly need this but
    # it's good practice and needed if we swap to other models later
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    best_model = None
    best_accuracy = 0.0
    best_scaler = None

    for iteration in range(1, MAX_ITERATIONS + 1):
        logger.info(f"Training iteration {iteration}/{MAX_ITERATIONS}...")

        # Use a different random state each iteration so we get variety
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=iteration * 7,
            n_jobs=-1
        )
        clf.fit(X_train_scaled, y_train)

        preds = clf.predict(X_val_scaled)
        acc = accuracy_score(y_val, preds)
        logger.info(f"Iteration {iteration} — validation accuracy: {acc:.4f}")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = clf
            best_scaler = scaler

        # Stop early if we hit the threshold
        if acc >= ACCURACY_THRESHOLD:
            logger.info(
                f"Target accuracy {ACCURACY_THRESHOLD} reached "
                f"at iteration {iteration}!"
            )
            break
    else:
        # Loop finished without hitting target
        logger.warning(
            f"Could not reach target accuracy {ACCURACY_THRESHOLD} "
            f"after {MAX_ITERATIONS} iterations. "
            f"Best accuracy was {best_accuracy:.4f}. "
            "Saving best model anyway."
        )

    # --- Save the model ---
    version = get_next_version()
    model_filename = f"model_v{version}.pkl"
    model_path = Path(MODEL_DIR) / model_filename

    # Save both the classifier and the scaler together
    joblib.dump({"model": best_model, "scaler": best_scaler,
                 "features": feature_cols}, model_path)
    logger.info(f"Model saved to {model_path} (version {version})")

    # --- Update Prometheus metrics ---
    model_accuracy.set(best_accuracy)
    model_version.set(version)

    logger.info(
        f"Training complete — version: {version}, "
        f"accuracy: {best_accuracy:.4f}"
    )

    return {
        "model_path": str(model_path),
        "version": version,
        "accuracy": best_accuracy,
        "feature_cols": feature_cols
    }


if __name__ == "__main__":
    result = train_model(reason="manual run")
    print(f"\nModel saved: {result['model_path']}")
    print(f"Version: {result['version']}")
    print(f"Accuracy: {result['accuracy']:.4f}")
