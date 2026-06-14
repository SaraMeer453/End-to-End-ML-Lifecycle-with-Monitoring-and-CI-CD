# tests/test_predict.py
# Unit test for the /predict endpoint, using a mocked model.

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient  # noqa: E402


def test_predict_endpoint_returns_expected_structure():
    """
    /predict should return a JSON object with 'prediction', 'confidence',
    and 'model_version' keys when the model is loaded.
    """
    import serving.app as app_module

    # Create mock model and scaler
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([1])
    mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])

    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.array([[1.5, 0.8]])

    # Patch the global model/scaler/version used by the app
    with patch.object(app_module, "current_model", mock_model), \
         patch.object(app_module, "current_scaler", mock_scaler), \
         patch.object(app_module, "current_features", ["feature_0", "feature_1"]), \
         patch.object(app_module, "current_version", 1):

        client = TestClient(app_module.app)
        response = client.post("/predict", json={"features": [1.5, 0.8]})

        assert response.status_code == 200
        data = response.json()

        assert "prediction" in data
        assert "confidence" in data
        assert "model_version" in data
        assert data["prediction"] == 1
        assert data["model_version"] == 1


def test_predict_endpoint_unavailable_when_no_model():
    """
    /predict should return 503 when no model is loaded.
    """
    import serving.app as app_module

    with patch.object(app_module, "current_model", None):
        client = TestClient(app_module.app)
        response = client.post("/predict", json={"features": [1.5, 0.8]})

        assert response.status_code == 503


def test_health_endpoint():
    """/health should always return status ok."""
    import serving.app as app_module

    client = TestClient(app_module.app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
