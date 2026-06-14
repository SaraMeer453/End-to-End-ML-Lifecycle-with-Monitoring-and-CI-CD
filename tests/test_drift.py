# tests/test_drift.py
# Unit test for distribution drift detection logic.

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.drift_detector import DriftDetector  # noqa: E402


def test_no_drift_on_first_batch():
    """The first batch should establish the baseline and report no drift."""
    detector = DriftDetector(threshold=0.15)

    # Reference distribution: mean ~0, std ~1
    reference_data = np.random.normal(loc=0, scale=1, size=(100, 2))

    drift = detector.detect(reference_data)

    assert drift is False
    assert detector.baseline_means is not None


def test_drift_detected_on_shifted_distribution():
    """A batch with a significantly shifted mean should be flagged as drift."""
    detector = DriftDetector(threshold=0.15)

    # Set baseline: mean ~0, std ~1
    reference_data = np.random.normal(loc=0, scale=1, size=(200, 2))
    detector.detect(reference_data)  # establishes baseline

    # New batch: mean shifted far away (mean ~5)
    shifted_data = np.random.normal(loc=5, scale=1, size=(100, 2))

    drift = detector.detect(shifted_data)

    assert drift is True


def test_no_drift_on_similar_distribution():
    """A batch with a similar distribution to baseline should NOT be flagged as drift."""
    detector = DriftDetector(threshold=0.15)

    # Set baseline: mean ~0, std ~1
    reference_data = np.random.normal(loc=0, scale=1, size=(500, 2))
    detector.detect(reference_data)  # establishes baseline

    # New batch: very similar distribution (same mean/std, large sample for stability)
    similar_data = np.random.normal(loc=0, scale=1, size=(500, 2))

    drift = detector.detect(similar_data)

    assert drift is False


def test_reset_updates_baseline():
    """Calling reset() should update the baseline to the new data."""
    detector = DriftDetector(threshold=0.15)

    reference_data = np.random.normal(loc=0, scale=1, size=(100, 2))
    detector.detect(reference_data)

    new_baseline_data = np.random.normal(loc=10, scale=1, size=(100, 2))
    detector.reset(new_baseline_data)

    assert np.allclose(detector.baseline_means, np.mean(new_baseline_data, axis=0), atol=0.5)
