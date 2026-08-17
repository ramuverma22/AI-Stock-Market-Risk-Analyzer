from pathlib import Path

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder

from .features import FEATURES, make_training_frame


def _create_risk_classes(values, q1, q2):
    """Convert future volatility values into risk classes."""

    return values.apply(
        lambda value: (
            "LOW"
            if value <= q1
            else "MEDIUM"
            if value <= q2
            else "HIGH"
        )
    )


def train_model(
    df,
    model_path,
    test_fraction=0.2,
    horizon=20,
):
    """
    Train the ML risk classification model.

    Uses a chronological train/test split and calculates
    risk thresholds using training data only.
    """

    frame = make_training_frame(
        df,
        horizon=horizon,
    )

    if len(frame) < 100:
        raise ValueError(
            "Need at least about 100 usable observations."
        )

    # ---------------------------------------------------------
    # Chronological train/test split
    # ---------------------------------------------------------

    split = int(
        len(frame) * (1 - test_fraction)
    )

    train = frame.iloc[:split].copy()
    test = frame.iloc[split:].copy()

    # ---------------------------------------------------------
    # Calculate thresholds using training data ONLY
    # ---------------------------------------------------------

    q1 = train["future_volatility"].quantile(1 / 3)
    q2 = train["future_volatility"].quantile(2 / 3)

    train["risk_class"] = _create_risk_classes(
        train["future_volatility"],
        q1,
        q2,
    )

    test["risk_class"] = _create_risk_classes(
        test["future_volatility"],
        q1,
        q2,
    )

    # ---------------------------------------------------------
    # Prepare X and y
    # ---------------------------------------------------------

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    y_train = train["risk_class"]
    y_test = test["risk_class"]

    # ---------------------------------------------------------
    # Train XGBoost
    # ---------------------------------------------------------

    try:

        from xgboost import XGBClassifier

        label_encoder = LabelEncoder()

        y_train_encoded = label_encoder.fit_transform(
            y_train
        )

        model = XGBClassifier(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_alpha=0.05,
            reg_lambda=1.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
        )

        model.fit(
            X_train,
            y_train_encoded,
        )

        encoded_predictions = model.predict(
            X_test
        ).astype(int)

        predictions = (
            label_encoder.inverse_transform(
                encoded_predictions
            )
        )

        labels = list(
            label_encoder.classes_
        )

        model_name = "XGBoost"

        artifact = {
            "model": model,
            "label_encoder": label_encoder,
            "features": FEATURES,
            "model_name": model_name,
            "horizon": horizon,
            "q1": float(q1),
            "q2": float(q2),
        }

    # ---------------------------------------------------------
    # Random Forest fallback
    # ---------------------------------------------------------

    except Exception:

        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(
            X_test
        )

        labels = sorted(
            y_test.unique()
        )

        model_name = "RandomForest"

        artifact = {
            "model": model,
            "label_encoder": None,
            "features": FEATURES,
            "model_name": model_name,
            "horizon": horizon,
            "q1": float(q1),
            "q2": float(q2),
        }

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    accuracy = float(
        accuracy_score(
            y_test,
            predictions,
        )
    )

    weighted_f1 = float(
        f1_score(
            y_test,
            predictions,
            average="weighted",
        )
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    ).tolist()

    # ---------------------------------------------------------
    # Save evaluation metrics inside model artifact
    # ---------------------------------------------------------

    artifact.update(
        {
            "accuracy": accuracy,
            "f1_weighted": weighted_f1,
            "classification_report": report,
            "confusion_matrix": matrix,
            "labels": labels,
            "train_rows": len(train),
            "test_rows": len(test),
        }
    )

    # ---------------------------------------------------------
    # Metrics returned to training script
    # ---------------------------------------------------------

    metrics = {
        "model": model_name,
        "accuracy": accuracy,
        "f1_weighted": weighted_f1,
        "classification_report": report,
        "confusion_matrix": matrix,
        "labels": labels,
        "train_rows": len(train),
        "test_rows": len(test),
        "features": FEATURES,
        "risk_threshold_q1": float(q1),
        "risk_threshold_q2": float(q2),
        "horizon_days": horizon,
    }

    # ---------------------------------------------------------
    # Save model
    # ---------------------------------------------------------

    model_path = Path(model_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        artifact,
        model_path,
    )

    return artifact, metrics


def load_model(path):
    """Load a trained model artifact."""

    return joblib.load(path)


def predict_latest(df, artifact):
    """Predict the latest market risk class."""

    from .features import build_features

    frame = (
        build_features(df)
        .dropna(
            subset=artifact["features"]
        )
    )

    if frame.empty:
        raise ValueError(
            "Not enough history for ML features."
        )

    row = frame.iloc[[-1]]

    model = artifact["model"]

    X = row[
        artifact["features"]
    ]

    encoded_prediction = model.predict(X)[0]

    # ---------------------------------------------------------
    # XGBoost
    # ---------------------------------------------------------

    if artifact.get("label_encoder") is not None:

        label_encoder = artifact[
            "label_encoder"
        ]

        label = (
            label_encoder
            .inverse_transform(
                [int(encoded_prediction)]
            )[0]
        )

        probabilities = model.predict_proba(
            X
        )[0]

        classes = label_encoder.classes_

    # ---------------------------------------------------------
    # Random Forest
    # ---------------------------------------------------------

    else:

        label = str(
            encoded_prediction
        )

        probabilities = model.predict_proba(
            X
        )[0]

        classes = model.classes_

    return {
        "risk_class": str(label),

        "probabilities": {
            str(c): float(p)
            for c, p in zip(
                classes,
                probabilities,
            )
        },

        "features": (
            row[
                artifact["features"]
            ]
            .iloc[0]
            .to_dict()
        ),
    }