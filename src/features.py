import numpy as np
import pandas as pd


FEATURES = [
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


def build_features(df):
    """
    Create machine-learning features from historical OHLCV data.
    """

    x = df.copy()

    x = (
        x.sort_values("Date")
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------
    # Returns / momentum
    # ---------------------------------------------------------

    x["return_1d"] = x["Close"].pct_change()

    x["return_5d"] = (
        x["Close"].pct_change(5)
    )

    x["return_20d"] = (
        x["Close"].pct_change(20)
    )

    # ---------------------------------------------------------
    # Historical volatility
    # ---------------------------------------------------------

    x["vol_5d"] = (
        x["return_1d"]
        .rolling(5)
        .std()
        * np.sqrt(252)
    )

    x["vol_20d"] = (
        x["return_1d"]
        .rolling(20)
        .std()
        * np.sqrt(252)
    )

    x["vol_60d"] = (
        x["return_1d"]
        .rolling(60)
        .std()
        * np.sqrt(252)
    )

    # ---------------------------------------------------------
    # Volume
    # ---------------------------------------------------------

    x["volume_change_5d"] = (
        x["Volume"].pct_change(5)
    )

    # ---------------------------------------------------------
    # Moving-average relationships
    # ---------------------------------------------------------

    ma20 = (
        x["Close"]
        .rolling(20)
        .mean()
    )

    ma60 = (
        x["Close"]
        .rolling(60)
        .mean()
    )

    x["ma_ratio_20"] = (
        x["Close"] / ma20 - 1
    )

    x["ma_ratio_60"] = (
        x["Close"] / ma60 - 1
    )

    # ---------------------------------------------------------
    # Drawdown
    # ---------------------------------------------------------

    running_max = x["Close"].cummax()

    x["drawdown"] = (
        x["Close"] / running_max - 1
    )

    return x


def add_future_risk_target(df, horizon=20):
    """
    Calculate future realized volatility.

    IMPORTANT:
    This function creates the continuous future-volatility target.
    Risk-class thresholds are intentionally NOT calculated here.

    Thresholds must be calculated using training data only to avoid
    data leakage.
    """

    x = df.copy()

    future_return = (
        x["Close"]
        .pct_change()
        .shift(-1)
    )

    future_volatility = (
        future_return
        .rolling(horizon)
        .std()
        .shift(-(horizon - 1))
        * np.sqrt(252)
    )

    x["future_volatility"] = future_volatility

    return x


def make_training_frame(df, horizon=20):
    """
    Build the complete training dataframe.

    The dataframe contains:
    - ML features
    - future realized volatility

    Risk classes are assigned later inside model.py using
    training-set-only thresholds.
    """

    x = build_features(df)

    x = add_future_risk_target(
        x,
        horizon=horizon
    )

    return (
        x
        .dropna(
            subset=FEATURES + ["future_volatility"]
        )
        .reset_index(drop=True)
    )