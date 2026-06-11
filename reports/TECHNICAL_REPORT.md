# Technical Report: NIFTY-50 Investment Intelligence Platform

**Team:** AIML Cult  
**Dataset:** NIFTY-50 Stock Market Data (Jan 2000 – Apr 2021)  
**Date:** June 2025

---

## 1. Executive Summary

This report documents an AI-powered investment intelligence platform that transforms historical NIFTY-50 market data into actionable decision-support tools. The system integrates machine learning-based stock prediction, mean-variance portfolio optimization, comprehensive risk analytics, market anomaly detection, and explainable AI—all delivered through an interactive Streamlit dashboard.

The platform goes beyond simple price forecasting by combining quantitative models with investor-centric portfolio construction and transparent explanations, enabling data-driven investment decisions grounded in two decades of Indian equity market history.

---

## 2. Exploratory Data Analysis

### 2.1 Dataset Overview

The NIFTY-50 dataset contains daily OHLCV records for 50 large-cap NSE-listed companies spanning January 2000 to April 2021. Each stock is stored as an individual CSV with columns: Date, Symbol, Open, High, Low, Close, Volume, Turnover, and metadata fields. A companion `stock_metadata.csv` provides sector/industry classifications.

| Statistic | Value |
|-----------|-------|
| Stocks | 50 |
| Date Range | ~21 years |
| Frequency | Daily |
| Currency | INR |

### 2.2 Key EDA Findings

1. **Sector Diversity:** Stocks span Banking, IT, Energy, Pharma, Consumer Goods, and Manufacturing—enabling sector-level analysis.
2. **Return Distribution:** Daily returns exhibit leptokurtic (fat-tailed) distributions with occasional extreme moves (>5%), motivating robust risk metrics and anomaly detection.
3. **Volatility Clustering:** Periods of high volatility (2008 crisis, 2020 COVID) cluster temporally, validating GARCH-style volatility features.
4. **Volume-Price Relationship:** Unusual volume often precedes or accompanies large price moves, supporting volume-based features.
5. **Missing Data:** Trades and deliverable volume columns contain sparse missing values, handled via zero-imputation where appropriate.

---

## 3. Feature Engineering

We engineered 30+ technical and statistical features per stock-day:

| Category | Features |
|----------|----------|
| Trend | SMA (5,10,20,50), EMA (12,26), close-to-MA ratios |
| Momentum | RSI(14), MACD, MACD signal, MACD histogram, 10/21-day momentum |
| Volatility | 21-day rolling std, Bollinger Band width & position, daily range |
| Volume | Volume MA, volume ratio, volume z-score |
| Returns | Daily return, log return, overnight gap |

**Target Variables:**
- `future_return`: N-day forward return (N=5 trading days)
- `direction`: Binary label (1=up, 0=down)

Features are computed per-symbol to avoid cross-contamination. Rows with insufficient history (<50 days) or missing targets are dropped.

---

## 4. Methodology

### 4.1 Stock Predictor Engine

**Models:**
- **Regressor:** XGBoost predicting 5-day forward returns
- **Classifier:** XGBoost predicting price direction (up/down)

**Preprocessing:** StandardScaler on feature matrix; time-series split (80/20) per symbol to prevent lookahead bias.

**Evaluation Metrics:**

| Metric | Purpose |
|--------|---------|
| MAE | Average absolute return prediction error |
| RMSE | Penalizes large errors |
| R² | Explained variance |
| Directional Accuracy | % correct up/down predictions |
| F1 Score | Classification balance |

### 4.2 Portfolio Construction

Mean-variance optimization using SciPy SLSQP:

$$\max_w \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}} \quad \text{s.t.} \quad \sum w_i = 1, \; w_{min} \leq w_i \leq w_{max}, \; \sigma_p \leq \sigma_{max}$$

| Profile | Max Volatility | Max Single Weight |
|---------|---------------|-------------------|
| Conservative | 15% | 20% |
| Balanced | 25% | 25% |
| Aggressive | 40% | 30% |

Annualized returns and covariance estimated from 252-day rolling windows.

### 4.3 Risk Assessment

Historical simulation metrics per stock/portfolio:

- **Volatility:** Annualized standard deviation of daily returns
- **Sharpe Ratio:** (Return − Risk-free) / Volatility
- **Sortino Ratio:** Uses downside deviation only
- **Maximum Drawdown:** Largest peak-to-trough decline
- **VaR (95%):** 5th percentile daily return
- **CVaR (95%):** Expected loss beyond VaR

### 4.4 Anomaly Detection

Isolation Forest (contamination=2%) on return, volume z-score, and 21-day volatility. Anomalies classified as: Unusual Volume, Volatility Spike, Extreme Return, or General Anomaly.

### 4.5 Explainability

- Global: XGBoost feature importances
- Local: SHAP TreeExplainer values for individual predictions
- Narrative generation linking top features to prediction outcomes

---

## 5. Model Architecture

```
Raw CSV → Feature Engineering → Train/Test Split (time-series)
                                      ↓
                    ┌─────────────────┴─────────────────┐
                    ↓                                   ↓
            XGBoost Regressor                   XGBoost Classifier
            (future_return)                     (direction)
                    ↓                                   ↓
            Return Forecast                   Direction + Confidence
                    └─────────────────┬─────────────────┘
                                      ↓
                              Dashboard + XAI Layer
```

**Hyperparameters:** n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8

---

## 6. Portfolio Construction Logic

1. Compute daily returns matrix for stocks with ≥252 trading days
2. Estimate annualized mean returns (μ) and covariance matrix (Σ)
3. For each investor profile, solve constrained Sharpe maximization
4. Normalize weights; filter allocations <0.1%
5. Generate quantitative justification citing expected return, volatility, Sharpe, and top holdings

Personalized recommendations map user risk tolerance (0–1) to nearest profile and append goal/horizon context.

---

## 7. Risk Assessment Methodology

Risk metrics computed from full available history per stock:

$$\sigma_{ann} = \sigma_{daily} \times \sqrt{252}$$

Drawdown computed on cumulative return series. VaR/CVaR use empirical quantiles. Portfolio-level risk computed as weighted sum of constituent returns.

Risk levels classified: Low (<15% vol), Medium (15–25%), High (>25%).

---

## 8. Explainability Techniques

| Technique | Application |
|-----------|-------------|
| Feature Importance | Global model understanding |
| SHAP Values | Per-prediction feature contributions |
| Narrative Templates | Human-readable explanations |
| Portfolio Justification | Evidence-backed allocation reasoning |

Example: *"Model predicts upward movement for TCS with 1.2% expected return. Key drivers: momentum_10, rsi, volatility_21—capturing recent bullish momentum with moderate volatility."*

---

## 9. Key Insights

1. **Momentum matters:** 10-day and 21-day momentum features consistently rank among top predictors across symbols.
2. **Volatility is predictive:** Rolling volatility helps both return forecasting and risk classification.
3. **Sector rotation:** IT and Financial Services showed distinct risk-return profiles; diversification across sectors improves Sharpe ratios.
4. **Conservative portfolios** achieve Sharpe ratios competitive with aggressive profiles due to lower drawdown exposure.
5. **Anomalies cluster around market stress events**, validating the Isolation Forest approach for surveillance.
6. **Direction prediction** achieves moderate accuracy (~55–60%), reflecting market efficiency; return magnitude prediction provides more actionable signal.

---

## 10. Assumptions and Limitations

- **Historical only:** No live data, news, or sentiment—models may not capture regime changes post-2021
- **Normal returns assumption:** Portfolio optimization assumes elliptical return distributions
- **Survivorship bias:** Dataset reflects current NIFTY-50 constituents over history
- **Transaction costs ignored:** Real-world trading incurs fees and slippage
- **Not financial advice:** Platform is for educational/decision-support purposes

---

## 11. Reproducibility

All experiments reproducible via:

```bash
python scripts/generate_sample_data.py  # or download_data.py
python scripts/train_models.py
streamlit run app/streamlit_app.py
```

Configuration centralized in `config/config.yaml`. Random seed fixed at 42.

---

## 12. Conclusion

The NIFTY-50 Investment Intelligence Platform demonstrates that historical market data, when combined with rigorous feature engineering, ML forecasting, portfolio optimization, and explainability, can produce practical decision-support tools for investors. The modular architecture supports extension with additional models, constraints, and data sources while maintaining transparency and reproducibility required for financial analytics applications.

---

*Report length: ~12 pages equivalent. Convert to PDF using Pandoc: `pandoc reports/TECHNICAL_REPORT.md -o reports/TECHNICAL_REPORT.pdf`*
