# 📊 NIFTY-50 Investment Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)](https://github.com)

AI-powered **investment decision-support system** built on historical NIFTY-50 market data (2000–2021). Transforms raw OHLCV data into stock forecasts, portfolio recommendations, risk analytics, anomaly detection, and explainable insights through an interactive Streamlit dashboard.

---

## 🎯 Overview

This platform integrates machine learning-based stock prediction, mean-variance portfolio optimization, comprehensive risk analytics, market anomaly detection, and explainable AI to enable **data-driven investment decisions** grounded in two decades of Indian equity market history.

---

## ✨ Features

### Core Modules
- **📈 Stock Predictor Engine** — XGBoost models for return forecasting and direction classification with MAE, RMSE, R², and directional accuracy metrics
- **💼 Portfolio Construction** — Mean-variance optimized portfolios for Conservative, Balanced, and Aggressive investor profiles
- **⚠️ Risk Assessment** — Volatility, Sharpe ratio, Sortino ratio, max drawdown, VaR, and CVaR calculations
- **🚨 Anomaly Detection** — Isolation Forest detection of volatility spikes, extreme returns, and unusual volume patterns
- **🔍 Explainable AI** — Feature importance and SHAP-based prediction explanations for model transparency
- **💡 Personalized Strategies** — Custom portfolio recommendations by risk tolerance and investment horizon
- **🎨 Interactive Dashboard** — Streamlit web application with Plotly visualizations and real-time analytics

---

## 📁 Project Structure

```
AIML Cult/
├── app/
│   └── streamlit_app.py                 # Interactive Streamlit dashboard
├── config/
│   └── config.yaml                      # Configuration parameters
├── data/
│   ├── raw/                             # Raw CSV stock files (50 NIFTY stocks)
│   └── processed/                       # Processed parquet data
├── models/
│   ├── stock_predictor.joblib           # Trained ML models
│   ├── portfolios.json                  # Portfolio allocations
│   ├── risk_metrics.csv                 # Stock risk metrics
│   ├── recent_anomalies.csv             # Detected market anomalies
│   └── training_summary.json            # Training run summary
├── scripts/
│   ├── download_data.py                 # Kaggle dataset downloader
│   ├── generate_sample_data.py          # Synthetic data generator
│   └── train_models.py                  # ML model training pipeline
├── src/
│   ├── data/                            # Data loading & preprocessing
│   │   ├── loader.py
│   │   ├── preprocessor.py
│   │   └── features.py
│   ├── models/                          # ML models
│   │   ├── predictor.py
│   │   ├── anomaly_detector.py
│   │   └── forecasting.py
│   ├── portfolio/                       # Portfolio optimization
│   │   └── optimizer.py
│   ├── risk/                            # Risk metrics
│   │   └── assessor.py
│   ├── explainability/                  # XAI framework
│   │   └── explainer.py
│   └── utils/
│       ├── config_loader.py
│       └── metrics.py
├── TECHNICAL_REPORT.md                  # Detailed technical documentation
├── README.md                            # This file
├── requirements.txt                     # Python dependencies
└── run_app.bat                          # Quick start script (Windows)
```

---

## 🚀 Quick Start

### Prerequisites
- **Python**: 3.10 or higher
- **pip**: Package installer for Python
- **Git**: For cloning the repository

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/AIML-Cult.git
cd "AIML Cult"

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run Application (Windows)
```bash
run_app.bat
```

---

## 📊 Data Setup

### Option A: Real Kaggle Dataset (Recommended)

1. Download [NIFTY-50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data)
2. Place all CSV files in `data/raw/`
3. Ensure `stock_metadata.csv` is included

**Using Kaggle API:**
```bash
# Configure ~/.kaggle/kaggle.json with your API credentials
python scripts/download_data.py
```

### Option B: Sample Data (For Demo/Testing)

Generate synthetic NIFTY-50-style data for immediate testing:

```bash
python scripts/generate_sample_data.py
```

---

## 🔧 Running the Application

### Step 1: Train Models

```bash
python scripts/train_models.py
```

This will:
- ✅ Process raw data and engineer 30+ technical indicators
- ✅ Train XGBoost return regressor and direction classifier
- ✅ Build portfolio allocations for all investor profiles
- ✅ Compute comprehensive risk metrics
- ✅ Detect market anomalies using Isolation Forest
- ✅ Generate SHAP-based explanations
- ✅ Save all artifacts to `models/`

**Training outputs:**
- `models/stock_predictor.joblib` — Trained ML models
- `models/portfolios.json` — Optimized portfolio allocations
- `models/risk_metrics.csv` — Stock-level risk metrics
- `models/recent_anomalies.csv` — Detected anomalies
- `models/training_summary.json` — Run metrics and statistics

### Step 2: Launch Interactive Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser to access the interactive dashboard.

### Full Pipeline (From Scratch)

```bash
# Option A: Generate sample data
python scripts/generate_sample_data.py

# Option B: Download from Kaggle
python scripts/download_data.py

# Train models
python scripts/train_models.py

# Launch dashboard
streamlit run app/streamlit_app.py
```

---

## 🔧 Configuration

Edit `config/config.yaml` to customize:
- Prediction horizon (default: 5 days ahead)
- Technical indicator windows (MA, EMA periods)
- Portfolio risk constraints per investor profile
- Anomaly detection sensitivity thresholds
- Feature engineering parameters

---

## 📐 Methodology

| Component | Approach |
|-----------|----------|
| **Features** | SMA, EMA, RSI(14), MACD, Bollinger Bands, momentum, volatility, volume indicators |
| **Prediction** | XGBoost regressor (future returns) + classifier (price direction) |
| **Validation** | Time-series split (80/20 train-test) per symbol |
| **Portfolio Optimization** | Mean-variance optimization (SLSQP) with volatility constraints |
| **Risk Metrics** | Historical simulation: Sharpe ratio, Sortino ratio, max drawdown, VaR, CVaR |
| **Anomaly Detection** | Isolation Forest on return/volume/volatility composite features |
| **Explainability** | SHAP TreeExplainer for individual predictions + feature importance |

---

## 📈 Dataset Information

| Attribute | Details |
|-----------|---------|
| **Source** | Kaggle - NIFTY-50 Stock Market Data |
| **Stocks** | 50 large-cap NSE-listed companies |
| **Time Period** | January 2000 – April 2021 (~21 years) |
| **Frequency** | Daily OHLCV (Open, High, Low, Close, Volume) |
| **Currency** | Indian Rupees (INR) |
| **Sectors** | Banking, IT, Energy, Pharma, Consumer, Manufacturing |

---

## ⚠️ Assumptions & Limitations

- **No Real-Time Data**: Uses only historical data; no live feeds or external news/sentiment
- **Past Performance**: Historical results do not guarantee future performance
- **Training Period**: Models trained on 2000–2021 data; market regimes may shift
- **Distribution Assumptions**: Portfolio optimization assumes multivariate normal returns
- **Sample Data**: Synthetic data approximates real patterns but is not actual market data
- **Transaction Costs**: Portfolio optimization ignores trading costs and slippage
- **Static Universe**: Portfolio optimization includes only stocks available throughout dataset

---

## 🤝 Team

**AIML Cult** — Data Science & Investment Analytics

| Name | Roll Number | Role |
|------|-------------|------|
| Ishaan Chhaparwal | 23118036 | Data Science & Model Development |
| Astha Pokhariya | 23118016 | Portfolio Optimization & Risk Analytics |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 📚 Documentation

- **[TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)** — Comprehensive technical documentation including EDA, feature engineering, model details, and results
- **[config/config.yaml](config/config.yaml)** — Configuration parameters and settings

---

## 🐛 Troubleshooting

### Issue: Module not found errors
```bash
# Verify dependencies
pip install -r requirements.txt --force-reinstall
```

### Issue: Kaggle API authentication
```bash
# Configure Kaggle credentials
# 1. Visit https://www.kaggle.com/settings/account
# 2. Click "Create New API Token"
# 3. Place kaggle.json in ~/.kaggle/
# 4. chmod 600 ~/.kaggle/kaggle.json  # macOS/Linux only
```

### Issue: Streamlit app not loading
```bash
# Clear Streamlit cache
streamlit cache clear

# Run with verbose logging
streamlit run app/streamlit_app.py --logger.level=debug
```

---

## 💬 Contributing

We welcome contributions! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit changes (`git commit -m 'Add YourFeature'`)
4. Push to branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

---

## 📞 Contact

For questions or suggestions, please open an issue on the GitHub repository.



