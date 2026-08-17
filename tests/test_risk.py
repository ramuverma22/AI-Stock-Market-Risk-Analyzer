import sys
from pathlib import Path

import numpy as np

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_csv
from src.risk import risk_metrics


def test_risk_metrics_returns_dictionary():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    assert isinstance(metrics, dict)


def test_required_risk_metrics_exist():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    required_metrics = {
        "observations",
        "annualized_volatility",
        "annualized_return",
        "max_drawdown",
        "historical_var_95",
        "sharpe_ratio",
        "beta",
        "mean_daily_return",
    }

    assert required_metrics.issubset(metrics.keys())


def test_observations_are_positive():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    assert metrics["observations"] > 0


def test_volatility_is_non_negative():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    assert metrics["annualized_volatility"] >= 0


def test_drawdown_is_non_positive():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    assert metrics["max_drawdown"] <= 0


def test_var_is_non_positive():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    assert metrics["historical_var_95"] <= 0


def test_metrics_are_finite():
    df = load_csv("data/sample_market_data.csv")

    metrics = risk_metrics(df)

    numeric_metrics = [
        "annualized_volatility",
        "annualized_return",
        "max_drawdown",
        "historical_var_95",
        "sharpe_ratio",
        "mean_daily_return",
    ]

    for metric in numeric_metrics:
        assert np.isfinite(metrics[metric])