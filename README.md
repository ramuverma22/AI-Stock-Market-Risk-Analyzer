# 📈 AI Stock Market Risk Analyzer

A machine learning project that analyzes historical stock data and classifies the current market risk as **LOW, MEDIUM, or HIGH**.

I built this project to understand how financial data can be processed using Python, how risk metrics are calculated, and how a machine learning model can be used on time-series market data.

> **Note:** This project is for educational and portfolio purposes only. It is not financial advice and does not predict future stock prices.

---

## 🚀 What this project does

The application takes historical stock market data and calculates different risk indicators.

It then uses these indicators as features for an **XGBoost classification model** to estimate the current risk level.

The dashboard allows me to:

- Select a stock ticker
- Download historical data from Yahoo Finance
- Analyze price history
- Calculate financial risk metrics
- Generate machine learning features
- Predict LOW / MEDIUM / HIGH risk
- View prediction probabilities
- View model evaluation results
- View the confusion matrix
- Compare different stocks

---

## 🛠️ Technologies Used

- **Python**
- **Pandas** – data processing
- **NumPy** – numerical calculations
- **Scikit-learn** – ML utilities and evaluation
- **XGBoost** – risk classification model
- **yfinance** – Yahoo Finance market data
- **Streamlit** – interactive dashboard
- **Plotly** – charts and visualizations
- **Joblib** – saving and loading the trained model
- **Pytest** – testing

---

## 📊 Risk Metrics

The dashboard calculates:

### Annualized Volatility
Measures how much the stock price fluctuates over time.

### Maximum Drawdown
Shows the largest fall from a previous peak.

### Historical VaR 95%
Estimates a loss threshold based on the historical return distribution.

### Sharpe Ratio
Measures return relative to volatility and the selected risk-free rate.

### Beta
Measures how strongly the stock has moved relative to the selected benchmark.

### Annualized Return
Estimates the return based on historical daily returns.

---

## 🤖 Machine Learning

The ML model uses the following features:

```text
return_1d
return_5d
return_20d
vol_5d
vol_20d
vol_60d
volume_change_5d
ma_ratio_20
ma_ratio_60
drawdown
```

### Risk classes

```text
LOW
MEDIUM
HIGH
```

The target is created from future volatility over a 20-day horizon.

The dataset is split chronologically into training and testing data instead of randomly shuffling the observations.

This is important because stock market data is time-dependent.

---

# 📈 Model Results

The current trained model is:

**XGBoost**

| Metric | Result |
|---|---:|
| Accuracy | 53.88% |
| Weighted F1 | 54.64% |
| Training samples | 979 |
| Testing samples | 245 |
| Risk classes | 3 |

### Classification Report

| Risk Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| HIGH | 0.7538 | 0.6203 | 0.6806 |
| LOW | 0.3882 | 0.4853 | 0.4314 |
| MEDIUM | 0.5263 | 0.5102 | 0.5181 |

The model performs better at identifying the **HIGH-risk class** than the LOW-risk class.

I kept the results visible in the dashboard instead of hiding the model limitations.

---

# 🖥️ Dashboard

## Risk Overview

![Risk Overview](screenshots/01-dashboard-risk-overview.png)

The dashboard shows the main risk metrics and the current ML risk classification.

---

## Risk Classification

![Risk Classification](screenshots/02-medium-risk-classification.png)

The model gives a current risk class along with probabilities for LOW, MEDIUM and HIGH.

---

## Multi-Stock Analysis

![NVDA Analysis](screenshots/03-high-risk-nvda.png)

The same dashboard can be used with different stock tickers such as MSFT, GOOGL, NVDA and TSLA.

---

## ML Model Evaluation

![ML Model Evaluation](screenshots/04-ml-model-evaluation.png)

The dashboard displays the model name, accuracy, weighted F1 score, training samples and testing samples.

---

## Confusion Matrix

![Confusion Matrix](screenshots/05-confusion-matrix.png)

The confusion matrix shows where the model predictions are correct and where different risk classes are being confused.

---

## Price History

![Price History](screenshots/06-price-history.png)

Historical closing prices are displayed using an interactive Plotly chart.

---

## ML Features

![ML Features](screenshots/07-ml-features.png)

The dashboard also displays the calculated machine learning features used by the model.

---

## Financial Risk Metrics

![Risk Metrics](screenshots/08-risk-metrics.png)

The application displays the calculated financial risk statistics in a separate section.

---

## Final Dashboard

![Final Dashboard](screenshots/09-dashboard-final.png)

This is the final version of the dashboard combining the main parts of the project.

---

# 📁 Project Structure

```text
AI-Stock-Market-Risk-Analyzer/
│
├── screenshots/
│   ├── 01-dashboard-risk-overview.png
│   ├── 02-medium-risk-classification.png
│   ├── 03-high-risk-nvda.png
│   ├── 04-ml-model-evaluation.png
│   ├── 05-confusion-matrix.png
│   ├── 06-price-history.png
│   ├── 07-ml-features.png
│   ├── 08-risk-metrics.png
│   └── 09-dashboard-final.png
│
├── models/
├── scripts/
├── src/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

---

# ⚙️ How to Run

## 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd AI-Stock-Market-Risk-Analyzer
```

## 2. Create a virtual environment

```bash
python -m venv .venv
```

## 3. Activate the virtual environment

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Dashboard

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

The dashboard can use either:

- Sample CSV data
- Yahoo Finance data

---

# 🧠 Train the Model

The trained model is stored in:

```text
models/risk_model.joblib
```

To train the model again:

```bash
python scripts/train_model.py
```

---

# 🧪 Run Tests

Run all tests using:

```bash
pytest -q
```

Current test result:

```text
34 passed, 3 skipped
```

The 3 skipped tests require an internet connection because they directly test Yahoo Finance data downloading.

---

# 🔌 API

The project also contains a FastAPI backend.

Run the API using:

```bash
uvicorn api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 💡 What I Learned

While building this project, I worked with:

- Real-world financial datasets
- Pandas data cleaning
- Time-series feature engineering
- Rolling volatility calculations
- Drawdown calculations
- VaR and Sharpe ratio
- Machine learning classification
- XGBoost
- Model evaluation
- Confusion matrices
- Streamlit dashboards
- FastAPI
- Unit testing with Pytest
- Saving and loading ML models with Joblib

One of the main things I learned is that getting a machine learning model to work is not enough. The data preparation, feature engineering, evaluation and testing are equally important.

---

# ⚠️ Limitations

- The model does not predict the future stock price.
- Risk classes are based on historical/future-volatility labels.
- Stock market behavior can change over time.
- The current model accuracy is around 54%.
- Yahoo Finance data availability can change.
- Historical performance does not guarantee future performance.
- The application should not be used to make actual investment decisions.

---

# 🔮 Possible Improvements

Some things I would like to improve in the future:

- Add RSI and MACD
- Add more stocks and indices
- Compare XGBoost with Random Forest
- Improve feature selection
- Add time-series cross-validation
- Add more historical data
- Improve probability calibration
- Add portfolio-level risk analysis
- Add automated model retraining
- Deploy the dashboard online

---

# 👨‍💻 Author

**Ramu Verma**


