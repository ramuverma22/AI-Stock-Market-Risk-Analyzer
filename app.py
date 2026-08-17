from pathlib import Path
import sys
import joblib

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv


# ---------------------------------------------------------
# Project setup
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

load_dotenv()


# ---------------------------------------------------------
# Project modules
# ---------------------------------------------------------
from src.data import load_data
from src.risk import risk_metrics, add_returns
from src.features import build_features
from src.model import load_model, predict_latest, train_model
from src.explain import ai_explanation


# ---------------------------------------------------------
# Streamlit configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Stock Market Risk Analyzer",
    page_icon="📈",
    layout="wide",
)


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("📈 AI Stock Market Risk Analyzer")

st.caption(
    "Educational historical/model-based risk analysis — "
    "not financial advice."
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:

    st.header("Analysis Settings")

    source = st.radio(
        "Data source",
        ["Sample CSV", "Yahoo Finance"]
    )

    if source == "Yahoo Finance":
        default_ticker = "AAPL"
    else:
        default_ticker = "SAMPLE"

    ticker = st.text_input(
        "Ticker",
        default_ticker
    ).upper()

    period = st.selectbox(
        "Period",
        ["1y", "2y", "5y", "10y"],
        index=1
    )

    rf = st.number_input(
        "Annual risk-free rate",
        min_value=0.0,
        max_value=0.25,
        value=0.04,
        step=0.005
    )

    bench = st.text_input(
        "Benchmark",
        "^GSPC"
    ).upper()


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------
try:

    csv_path = str(
        ROOT / "data" / "sample_market_data.csv"
    )

    # -----------------------------------------------------
    # Load market data
    # -----------------------------------------------------
    df = load_data(
        "Yahoo Finance"
        if source == "Yahoo Finance"
        else "CSV",
        ticker,
        period,
        csv_path
    )

    # -----------------------------------------------------
    # Load benchmark
    # -----------------------------------------------------
    benchmark_data = None

    if source == "Yahoo Finance":

        try:

            benchmark_data = load_data(
                "Yahoo Finance",
                bench,
                period,
                csv_path
            )

        except Exception:

            benchmark_data = None

    # -----------------------------------------------------
    # Calculate financial risk metrics
    # -----------------------------------------------------
    metrics = risk_metrics(
        df,
        benchmark_data,
        rf
    )

    # -----------------------------------------------------
    # Load trained ML model
    # -----------------------------------------------------
    model_path = (
        ROOT
        / "models"
        / "risk_model.joblib"
    )

    if not model_path.exists():

        st.warning(
            "Trained model not found. "
            "Training a model using the selected data..."
        )

        try:

            train_model(
                df,
                model_path
            )

        except Exception as e:

            st.error(
                f"Model training failed: {e}"
            )

    # -----------------------------------------------------
    # ML prediction
    # -----------------------------------------------------
    prediction = None

    if model_path.exists():

        try:

            model = load_model(
                model_path
            )

            prediction = predict_latest(
                df,
                model
            )

        except Exception as e:

            st.warning(
                f"ML prediction unavailable: {e}"
            )

    # -----------------------------------------------------
    # Top-level risk metrics
    # -----------------------------------------------------
    st.subheader("Risk Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Annual Volatility",
        f"{metrics['annualized_volatility'] * 100:.2f}%"
    )

    col2.metric(
        "Maximum Drawdown",
        f"{metrics['max_drawdown'] * 100:.2f}%"
    )

    col3.metric(
        "VaR 95%",
        f"{metrics['historical_var_95'] * 100:.2f}%"
    )

    col4.metric(
        "Sharpe Ratio",
        f"{metrics['sharpe_ratio']:.2f}"
    )

    # -----------------------------------------------------
    # ML Risk Classification
    # -----------------------------------------------------
    if prediction:

        st.subheader("🤖 ML Risk Classification")

        risk_col, probability_col = st.columns(2)

        risk_col.metric(
            "Current Risk Class",
            prediction["risk_class"]
        )

        with probability_col:

            st.write("Risk Probabilities")

            probability_data = {
                key: f"{value * 100:.2f}%"
                for key, value
                in prediction["probabilities"].items()
            }

            st.json(
                probability_data
            )

    # -----------------------------------------------------
    # ML Model Evaluation
    # -----------------------------------------------------
    st.subheader("📊 ML Model Evaluation")

    if model_path.exists():

        try:

            model_artifact = joblib.load(
                model_path
            )

            model_name = model_artifact.get(
                "model_name",
                "Unknown"
            )

            training_rows = model_artifact.get(
                "train_rows",
                None
            )

            testing_rows = model_artifact.get(
                "test_rows",
                None
            )

            accuracy = model_artifact.get(
                "accuracy",
                None
            )

            weighted_f1 = model_artifact.get(
                "f1_weighted",
                None
            )

            labels = model_artifact.get(
                "labels",
                []
            )

            classification_report_data = (
                model_artifact.get(
                    "classification_report",
                    {}
                )
            )

            confusion_matrix_data = (
                model_artifact.get(
                    "confusion_matrix",
                    []
                )
            )

            # -------------------------------------------------
            # Evaluation summary
            # -------------------------------------------------

            eval_col1, eval_col2, eval_col3, eval_col4 = (
                st.columns(4)
            )

            eval_col1.metric(
                "Model",
                model_name
            )

            if accuracy is not None:

                eval_col2.metric(
                    "Accuracy",
                    f"{accuracy * 100:.2f}%"
                )

            else:

                eval_col2.metric(
                    "Accuracy",
                    "N/A"
                )

            if weighted_f1 is not None:

                eval_col3.metric(
                    "Weighted F1",
                    f"{weighted_f1 * 100:.2f}%"
                )

            else:

                eval_col3.metric(
                    "Weighted F1",
                    "N/A"
                )

            eval_col4.metric(
                "Risk Classes",
                len(labels)
                if labels
                else 3
            )

            if training_rows is not None:

                st.write(
                    f"Training samples: **{training_rows}**"
                )

            if testing_rows is not None:

                st.write(
                    f"Testing samples: **{testing_rows}**"
                )

            st.caption(
                "Evaluation uses a chronological train/test split. "
                "Risk thresholds are calculated using training data "
                "only to reduce future-data leakage."
            )

            # -------------------------------------------------
            # Detailed evaluation
            # -------------------------------------------------

            if classification_report_data:

                st.markdown(
                    "### Classification Report"
                )

                report_rows = []

                for label in labels:

                    if label in classification_report_data:

                        row = classification_report_data[label]

                        report_rows.append(
                            {
                                "Risk Class": label,
                                "Precision": round(
                                    row.get(
                                        "precision",
                                        0
                                    ),
                                    4
                                ),
                                "Recall": round(
                                    row.get(
                                        "recall",
                                        0
                                    ),
                                    4
                                ),
                                "F1 Score": round(
                                    row.get(
                                        "f1-score",
                                        0
                                    ),
                                    4
                                ),
                                "Support": int(
                                    row.get(
                                        "support",
                                        0
                                    )
                                ),
                            }
                        )

                if report_rows:

                    report_df = pd.DataFrame(
                        report_rows
                    )

                    st.dataframe(
                        report_df,
                        width="stretch",
                        hide_index=True
                    )

            # -------------------------------------------------
            # Confusion Matrix
            # -------------------------------------------------

            if (
                confusion_matrix_data
                and labels
            ):

                st.markdown(
                    "### Confusion Matrix"
                )

                cm_df = pd.DataFrame(
                    confusion_matrix_data,
                    index=labels,
                    columns=labels
                )

                cm_df.index.name = "Actual"
                cm_df.columns.name = "Predicted"

                cm_col1, cm_col2 = st.columns(
                    [1, 1]
                )

                with cm_col1:

                    st.dataframe(
                        cm_df,
                        width="stretch"
                    )

                with cm_col2:

                    heatmap = go.Figure(
                        data=go.Heatmap(
                            z=confusion_matrix_data,
                            x=labels,
                            y=labels,
                            text=confusion_matrix_data,
                            texttemplate="%{text}",
                            textfont={
                                "size": 16
                            },
                            hovertemplate=(
                                "Actual: %{y}<br>"
                                "Predicted: %{x}<br>"
                                "Count: %{z}"
                                "<extra></extra>"
                            )
                        )
                    )

                    heatmap.update_layout(
                        height=350,
                        xaxis_title="Predicted",
                        yaxis_title="Actual"
                    )

                    st.plotly_chart(
                        heatmap,
                        width="stretch"
                    )

        except Exception as e:

            st.warning(
                f"Could not load model evaluation information: {e}"
            )

    # -----------------------------------------------------
    # Price chart
    # -----------------------------------------------------
    st.subheader("📈 Price History")

    price_fig = go.Figure()

    price_fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Close"],
            mode="lines",
            name="Close Price"
        )
    )

    price_fig.update_layout(
        height=420,
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified"
    )

    st.plotly_chart(
        price_fig,
        width="stretch"
    )

    # -----------------------------------------------------
    # Analysis tabs
    # -----------------------------------------------------
    tab_returns, tab_risk, tab_features, tab_ai = st.tabs(
        [
            "📊 Returns",
            "⚠️ Risk Metrics",
            "🧠 ML Features",
            "🤖 AI Explanation"
        ]
    )

    # -----------------------------------------------------
    # Returns tab
    # -----------------------------------------------------
    with tab_returns:

        returns_df = add_returns(
            df
        )

        returns_fig = go.Figure()

        returns_fig.add_trace(
            go.Scatter(
                x=returns_df["Date"],
                y=returns_df["Return"] * 100,
                mode="lines",
                name="Daily Return"
            )
        )

        returns_fig.update_layout(
            height=350,
            xaxis_title="Date",
            yaxis_title="Daily Return (%)",
            hovermode="x unified"
        )

        st.plotly_chart(
            returns_fig,
            width="stretch"
        )

    # -----------------------------------------------------
    # Risk Metrics tab
    # -----------------------------------------------------
    with tab_risk:

        st.subheader("Financial Risk Metrics")

        metric_display = {
            "Observations": metrics.get(
                "observations"
            ),

            "Annualized Volatility": (
                f"{metrics['annualized_volatility'] * 100:.2f}%"
            ),

            "Annualized Return": (
                f"{metrics['annualized_return'] * 100:.2f}%"
            ),

            "Maximum Drawdown": (
                f"{metrics['max_drawdown'] * 100:.2f}%"
            ),

            "Historical VaR 95%": (
                f"{metrics['historical_var_95'] * 100:.2f}%"
            ),

            "Sharpe Ratio": (
                f"{metrics['sharpe_ratio']:.4f}"
            ),

            "Mean Daily Return": (
                f"{metrics['mean_daily_return']:.6f}"
            ),

            "Beta": (
                "N/A"
                if metrics.get("beta") is None
                else f"{metrics['beta']:.4f}"
            )
        }

        st.table(
            metric_display
        )

    # -----------------------------------------------------
    # ML Features tab
    # -----------------------------------------------------
    with tab_features:

        st.subheader(
            "Machine Learning Features"
        )

        features_df = build_features(
            df
        )

        st.dataframe(
            features_df.tail(25),
            width="stretch"
        )

    # -----------------------------------------------------
    # AI Explanation tab
    # -----------------------------------------------------
    with tab_ai:

        st.subheader(
            "AI Risk Explanation"
        )

        explanation = ai_explanation(
            ticker,
            metrics,
            prediction
        )

        st.write(
            explanation
        )

    # -----------------------------------------------------
    # Data information
    # -----------------------------------------------------
    with st.expander("Dataset Information"):

        info_col1, info_col2, info_col3 = st.columns(3)

        info_col1.metric(
            "Rows",
            len(df)
        )

        info_col2.metric(
            "Start Date",
            str(df["Date"].min().date())
        )

        info_col3.metric(
            "End Date",
            str(df["Date"].max().date())
        )

        st.dataframe(
            df.tail(10),
            width="stretch"
        )

    # -----------------------------------------------------
    # Disclaimer
    # -----------------------------------------------------
    st.info(
        "Historical and machine-learning estimates can be wrong "
        "and do not guarantee future performance. This application "
        "is for educational and portfolio purposes only and is not "
        "financial advice."
    )


# ---------------------------------------------------------
# Error handling
# ---------------------------------------------------------
except Exception as e:

    st.error(
        f"Could not analyze data: {e}"
    )

    st.write(
        "Try the included Sample CSV first."
    )