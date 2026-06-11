# NIFTY-50 Investment Intelligence Platform

AI-powered investment decision-support system built on historical NIFTY-50 market data (2000–2021). Transforms raw OHLCV data into stock forecasts, portfolio recommendations, risk analytics, anomaly detection, and explainable insights.

## Features

### Mandatory Modules
- **Stock Predictor Engine** — XGBoost models for return forecasting and direction classification with MAE, RMSE, R², and directional accuracy metrics
- **Portfolio Construction** — Mean-variance optimized portfolios for Conservative, Balanced, and Aggressive investor profiles
- **Risk Assessment** — Volatility, Sharpe ratio, Sortino ratio, max drawdown, VaR, and CVaR

### Optional Modules
- **Explainable AI** — Feature importance and SHAP-based prediction explanations
- **Personalized Strategies** — Custom portfolio recommendations by risk tolerance and investment horizon
- **Anomaly Detection** — Isolation Forest detection of volatility spikes, extreme returns, and unusual volume
- **Interactive Dashboard** — Streamlit web application with Plotly visualizations

## Project Structure

```
├── app/                    # Streamlit dashboard
├── config/config.yaml      # Configuration
├── data/raw/               # Raw CSV stock files
├── data/processed/         # Processed parquet data
├── models/                 # Trained model artifacts
├── scripts/                # Data & training scripts
├── src/                    # Core Python modules
│   ├── data/               # Loading, features, preprocessing
│   ├── models/             # Predictor & anomaly detector
│   ├── portfolio/          # Portfolio optimizer
│   ├── risk/               # Risk assessor
│   └── explainability/     # XAI framework
└── reports/                # Technical report
```

## Environment Setup

### Prerequisites
- Python 3.10 or higher
- pip

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd "AIML Cult"

# Create virtual environment (recommended)
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Data Setup

### Option A: Kaggle Dataset (Recommended for competition)

1. Download [NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)
2. Place all CSV files in `data/raw/`
3. Ensure `stock_metadata.csv` is included

Or use the Kaggle API:

```bash
# Configure ~/.kaggle/kaggle.json with your API credentials
python scripts/download_data.py
```

### Option B: Sample Data (Demo/Testing)

Generates synthetic NIFTY-50-style data for immediate testing:

```bash
python scripts/generate_sample_data.py
```

## Running the Application

### Step 1: Train Models

```bash
python scripts/train_models.py
```

This will:
- Process raw data and engineer features
- Train return regressor and direction classifier
- Build portfolio allocations for all profiles
- Compute risk metrics and detect anomalies
- Save artifacts to `models/`

### Step 2: Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

## Reproducing Results

```bash
# Full pipeline from scratch
python scripts/generate_sample_data.py   # or download_data.py
python scripts/train_models.py
streamlit run app/streamlit_app.py
```

Training outputs are saved to:
- `models/stock_predictor.joblib` — ML models
- `models/portfolios.json` — Portfolio allocations
- `models/risk_metrics.csv` — Stock risk metrics
- `models/recent_anomalies.csv` — Detected anomalies
- `models/training_summary.json` — Run summary

## Configuration

Edit `config/config.yaml` to adjust:
- Prediction horizon (default: 5 days)
- Technical indicator windows
- Portfolio risk constraints per profile
- Anomaly detection sensitivity

## Methodology Summary

| Component | Approach |
|-----------|----------|
| Features | MA, EMA, RSI, MACD, Bollinger Bands, momentum, volatility |
| Prediction | XGBoost regressor (returns) + classifier (direction) |
| Validation | Time-series split (80/20) per symbol |
| Portfolio | Mean-variance optimization (SLSQP) with vol constraints |
| Risk | Historical simulation: Sharpe, Sortino, drawdown, VaR |
| Anomalies | Isolation Forest on return/volume/volatility features |
| XAI | Feature importance + SHAP TreeExplainer |

## Assumptions & Limitations

- Uses only historical data; no live feeds or external news/sentiment
- Past performance does not guarantee future results
- Models trained on 2000–2021 data; market regimes may shift
- Portfolio optimization assumes multivariate normal returns
- Synthetic sample data approximates real patterns but is not actual market data

## Team

AIML Cult — Data Science & Investment Analytics

## License

MIT License — For academic/competition use.
