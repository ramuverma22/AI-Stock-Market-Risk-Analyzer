# 📈 AI Stock Market Risk Analyzer

![Python](https://img.shields.io/badge/Python-3.x-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Tests](https://img.shields.io/badge/tests-34%20passed-brightgreen)

A machine learning project that analyzes historical stock-market data and classifies risk as **LOW, MEDIUM, or HIGH**.

I built this project to practice Python, data analysis, machine learning, financial risk calculations, REST APIs, dashboards, and automated testing.

> **Note:** This is an educational/portfolio project. It is not financial advice and does not predict future stock prices.

---

## 🚀 What the Project Does

The application can use either:

- **Sample CSV data**
- **Yahoo Finance data**

The workflow is:

```text
Stock Data
    │
    ▼
Data Cleaning & Validation
    │
    ▼
Feature Engineering
    │
    ├───────────────┐
    ▼               ▼
Risk Metrics      ML Model
    │               │
    │               ▼
    │        LOW / MEDIUM / HIGH
    │               │
    └───────┬───────┘
            ▼
    Streamlit Dashboard
            │
            ▼
       FastAPI API
```

---

## ✨ Main Features

- 📊 Historical stock-price analysis
- 📈 Interactive Plotly charts
- 🧮 Annualized volatility
- 📉 Maximum drawdown
- ⚠️ Historical VaR 95%
- 📐 Sharpe ratio
- 📊 Beta against a benchmark
- 🤖 XGBoost risk classification
- 🔮 LOW / MEDIUM / HIGH probabilities
- 🧠 10 engineered ML features
- 📋 Classification report
- 🔲 Confusion matrix
- 🌐 FastAPI REST API
- 📚 Swagger/OpenAPI documentation
- 🧪 Pytest test suite
- 💾 Saved ML model using Joblib

---

## 🤖 Machine Learning

The current model is **XGBoost**.

The model uses:

| Feature | Meaning |
|---|---|
| `return_1d` | 1-day price return |
| `return_5d` | 5-day price return |
| `return_20d` | 20-day price return |
| `vol_5d` | 5-day annualized volatility |
| `vol_20d` | 20-day annualized volatility |
| `vol_60d` | 60-day annualized volatility |
| `volume_change_5d` | 5-day volume change |
| `ma_ratio_20` | Price relative to 20-day moving average |
| `ma_ratio_60` | Price relative to 60-day moving average |
| `drawdown` | Current drawdown from historical peak |

The model predicts:

```text
LOW
MEDIUM
HIGH
```

The target is based on future volatility over a 20-day horizon. A chronological train/test split is used because market data is time-dependent.

---

## 📊 Model Performance

Latest evaluation:

| Metric | Result |
|---|---:|
| Model | XGBoost |
| Accuracy | **53.88%** |
| Weighted F1 | **54.64%** |
| Training samples | **979** |
| Testing samples | **245** |
| Classes | **3** |

### Classification Report

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| HIGH | 0.7538 | 0.6203 | 0.6806 |
| LOW | 0.3882 | 0.4853 | 0.4314 |
| MEDIUM | 0.5263 | 0.5102 | 0.5181 |

I kept these results transparent instead of presenting the model as a perfect predictor.

---

# 🖥️ Dashboard

## Risk Overview

![Risk Overview](screenshots/01-dashboard-risk-overview.png)

## Risk Classification

![Risk Classification](screenshots/02-medium-risk-classification.png)

## NVDA Analysis

![NVDA Analysis](screenshots/03-high-risk-nvda.png)

## ML Model Evaluation

![ML Model Evaluation](screenshots/04-ml-model-evaluation.png)

## Confusion Matrix

![Confusion Matrix](screenshots/05-confusion-matrix.png)

## Price History

![Price History](screenshots/06-price-history.png)

## ML Features

![ML Features](screenshots/07-ml-features.png)

## Financial Risk Metrics

![Risk Metrics](screenshots/08-risk-metrics.png)

## Final Dashboard

![Final Dashboard](screenshots/09-dashboard-final.png)

---

## 🧮 Financial Risk Metrics

The application calculates:

- Annualized volatility
- Annualized return
- Maximum drawdown
- Historical VaR 95%
- Sharpe ratio
- Beta
- Mean daily return

---

## 🛠️ Tech Stack

**Language:** Python

**Data:** Pandas, NumPy, yfinance

**Machine Learning:** XGBoost, Scikit-learn, Joblib

**Dashboard:** Streamlit, Plotly

**Backend:** FastAPI, Uvicorn, Swagger/OpenAPI

**Testing:** Pytest

---

## 📁 Project Structure

```text
AI-Stock-Market-Risk-Analyzer/
│
├── api/
├── data/
├── models/
├── scripts/
├── src/
├── tests/
├── screenshots/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── run_api.bat
└── run_dashboard.bat
```

---

## ⚙️ Installation

### 1. Clone

```bash
git clone https://github.com/ramuverma22/AI-Stock-Market-Risk-Analyzer.git
cd AI-Stock-Market-Risk-Analyzer
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate on Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

---

## ▶️ Run the Dashboard

```powershell
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

The dashboard supports both Sample CSV and Yahoo Finance data.

> **Live demo:** Not deployed yet. Run the dashboard locally using the command above.

---

## 🌐 Run the FastAPI Backend

```powershell
uvicorn api.main:app --reload
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 🧠 Train the Model

```powershell
python scripts\train_model.py
```

The trained model is saved to:

```text
models/risk_model.joblib
```

---

## 🧪 Testing

The project contains tests for data loading, feature engineering, model prediction, and risk calculations.

Run:

```powershell
pytest -q
```

Current result:

```text
34 passed, 3 skipped
```

The 3 skipped tests are intentionally network-dependent Yahoo Finance tests.

---

## 💡 What I Learned

This project helped me practice:

- Python project structure
- Pandas and NumPy
- Financial time-series data
- Feature engineering
- Rolling volatility
- Drawdown and VaR
- Sharpe ratio and beta
- XGBoost classification
- Model evaluation
- Streamlit dashboards
- FastAPI
- Pytest
- Git and GitHub

One important lesson was that a machine learning project is not only about training a model. Data preparation, feature engineering, correct time-series splitting, testing, and explaining the results are equally important.

---

## ⚠️ Limitations

- The model does not predict stock prices.
- Risk classes are based on future-volatility labels.
- Financial markets are noisy and can change over time.
- Current test accuracy is around 54%.
- Historical data does not guarantee future performance.
- Yahoo Finance data availability can change.
- The application should not be used as an investment recommendation.

---

## 🔮 Possible Improvements

- Add RSI and MACD
- Add more technical indicators
- Add more historical data
- Compare XGBoost with Random Forest
- Add time-series cross-validation
- Improve feature selection
- Add portfolio-level risk analysis
- Add automated model retraining
- Deploy the Streamlit application
- Add GitHub Actions CI

---

## 👨‍💻 Author

**Ramu Verma**

Built as a personal project to practice **Python, Machine Learning, Data Analysis, and Software Engineering**.

---

## ⚠️ Disclaimer

This project is for educational and portfolio purposes only. It is not financial advice and should not be used as the sole basis for investment decisions.
