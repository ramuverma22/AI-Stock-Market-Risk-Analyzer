import sys
from pathlib import Path

import pandas as pd

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_csv
from src.features import build_features


def test_features_are_created():
    df = load_csv("data/sample_market_data.csv")

    features = build_features(df)

    assert len(features) > 0


def test_required_ml_features_exist():
    df = load_csv("data/sample_market_data.csv")

    features = build_features(df)

    required_features = {
        "return_1d",
        "return_5d",
        "return_20d",
        "vol_5d",
        "vol_20d",
        "vol_60d",
        "volume_change_5d",
        "ma_ratio_20",
        "ma_ratio_60",
        "drawdown",
    }

    assert required_features.issubset(features.columns)


def test_ml_features_are_numeric():
    df = load_csv("data/sample_market_data.csv")

    features = build_features(df)

    required_features = [
        "return_1d",
        "return_5d",
        "return_20d",
        "vol_5d",
        "vol_20d",
        "vol_60d",
        "volume_change_5d",
        "ma_ratio_20",
        "ma_ratio_60",
        "drawdown",
    ]

    for column in required_features:
        assert pd.api.types.is_numeric_dtype(features[column])


def test_feature_dataframe_not_empty():
    df = load_csv("data/sample_market_data.csv")

    features = build_features(df)

    assert not features.empty


def test_no_infinite_feature_values():
    df = load_csv("data/sample_market_data.csv")

    features = build_features(df)

    numeric_features = features.select_dtypes(include="number")

    assert not numeric_features.isin(
        [float("inf"), float("-inf")]
    ).any().any()