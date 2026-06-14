# ingestion/drift_detector.py
# Detects distribution drift by comparing the mean and std of each feature
# in the current batch against a stored baseline.

import numpy as np
import logging

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Compares incoming feature statistics against a baseline.
    Drift is flagged when the mean of any feature shifts by more than
    `threshold` standard deviations from the baseline mean.
    """

    def __init__(self, threshold: float = 0.15):
        # How sensitive drift detection is — lower = more sensitive
        self.threshold = threshold

        # Baseline stats are set the first time we see data
        self.baseline_means = None
        self.baseline_stds = None

    def set_baseline(self, features: np.ndarray):
        """
        Record the baseline statistics from the first batch of data.
        `features` should be a 2D numpy array: (num_records, num_features)
        """
        self.baseline_means = np.mean(features, axis=0)
        self.baseline_stds = np.std(features, axis=0)
        logger.info(f"Baseline set — means: {self.baseline_means}, "
                    f"stds: {self.baseline_stds}")

    def detect(self, features: np.ndarray) -> bool:
        """
        Compare current batch statistics against the baseline.
        Returns True if drift is detected, False otherwise.
        If no baseline exists yet, sets the baseline and returns False.
        """
        # First call — establish baseline, no drift yet
        if self.baseline_means is None:
            self.set_baseline(features)
            return False

        current_means = np.mean(features, axis=0)

        # Only compare features that exist in both baseline and current batch
        num_features = min(len(self.baseline_means), len(current_means))

        drift_detected = False
        for i in range(num_features):
            baseline_std = self.baseline_stds[i]

            # Avoid division by zero if std is near 0
            if baseline_std < 1e-6:
                baseline_std = 1e-6

            # How many std-deviations has the mean shifted?
            shift = abs(current_means[i] - self.baseline_means[i]) / baseline_std

            if shift > self.threshold:
                logger.warning(
                    f"Drift detected on feature {i}: "
                    f"baseline mean={self.baseline_means[i]:.4f}, "
                    f"current mean={current_means[i]:.4f}, "
                    f"shift={shift:.4f} (threshold={self.threshold})"
                )
                drift_detected = True

        return drift_detected

    def reset(self, features: np.ndarray):
        """Reset the baseline to the current batch (called after retraining)."""
        self.set_baseline(features)
        logger.info("Drift detector baseline has been reset after retraining.")
