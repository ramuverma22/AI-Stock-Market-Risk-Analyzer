import sys
from pathlib import Path

import numpy as np

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_csv
from src.model import load_model, predict_latest


MODEL_PATH = Path("models/risk_model.joblib")
DATA_PATH = Path("data/sample_market_data.csv")


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_can_be_loaded():
    model = load_model(MODEL_PATH)

    assert model is not None


def test_model_prediction_returns_result():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    assert prediction is not None
    assert isinstance(prediction, dict)


def test_prediction_contains_risk_class():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    assert "risk_class" in prediction


def test_risk_class_is_valid():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    valid_classes = {
        "LOW",
        "MEDIUM",
        "HIGH"
    }

    assert prediction["risk_class"] in valid_classes


def test_prediction_contains_probabilities():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    assert "probabilities" in prediction
    assert isinstance(prediction["probabilities"], dict)


def test_prediction_probabilities_are_valid():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    probabilities = prediction["probabilities"]

    assert len(probabilities) > 0

    for value in probabilities.values():
        assert 0 <= value <= 1

        assert np.isfinite(value)


def test_prediction_contains_features():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    assert "features" in prediction
    assert isinstance(prediction["features"], dict)


def test_prediction_features_are_numeric():
    df = load_csv(DATA_PATH)
    model = load_model(MODEL_PATH)

    prediction = predict_latest(df, model)

    features = prediction["features"]

    assert len(features) > 0

    for value in features.values():
        assert np.isfinite(value)