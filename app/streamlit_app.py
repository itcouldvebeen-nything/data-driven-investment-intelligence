"""NIFTY-50 Investment Intelligence Platform - Streamlit Dashboard."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import get_available_symbols, load_processed
from src.explainability.explainer import ModelExplainer
from src.models.forecasting import ForecastingModule
from src.models.anomaly_detector import AnomalyDetector
from src.models.predictor import StockPredictorEngine
from src.portfolio.optimizer import PortfolioOptimizer
from src.risk.assessor import RiskAssessor
from src.utils.config_loader import get_paths, load_config

st.set_page_config(
    page_title="NIFTY-50 Investment Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1a365d; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1rem; color: #4a5568; margin-bottom: 1.5rem; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   padding: 1rem; border-radius: 10px; color: white; text-align: center; }
    .insight-box { background: #f7fafc; border-left: 4px solid #4299e1;
                    padding: 1rem; border-radius: 4px; margin: 0.5rem 0; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading market data...")
def load_data():
    config = load_config()
    return load_processed(config), config


@st.cache_resource(show_spinner="Loading ML models...")
def load_predictor():
    paths = get_paths()
    model_path = paths["models"] / "stock_predictor.joblib"
    if model_path.exists():
        return StockPredictorEngine.load(model_path)
    return None


def plot_price_history(df: pd.DataFrame, symbol: str):
    stock = df[df["Symbol"] == symbol].sort_values("Date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stock["Date"], y=stock["Close"], mode="lines", name="Close", line=dict(color="#3182ce")))
    ma20 = stock["Close"].rolling(20).mean()
    ma50 = stock["Close"].rolling(50).mean()
    fig.add_trace(go.Scatter(x=stock["Date"], y=ma20, mode="lines", name="MA-20", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=stock["Date"], y=ma50, mode="lines", name="MA-50", line=dict(dash="dash")))
    fig.update_layout(title=f"{symbol} Price History", xaxis_title="Date", yaxis_title="Price (INR)", height=400)
    return fig


def plot_sector_performance(df: pd.DataFrame):
    if "Industry" not in df.columns:
        return None
    latest = df.sort_values("Date").groupby("Symbol").last().reset_index()
    yearly = df.copy()
    yearly["Year"] = yearly["Date"].dt.year
    ret = yearly.groupby(["Industry", "Year"])["Close"].last().groupby("Industry").apply(
        lambda s: s.pct_change().mean()
    ).reset_index(name="avg_return")
    fig = px.bar(ret.sort_values("avg_return", ascending=True), x="avg_return", y="Industry", orientation="h",
                 title="Average Sector Returns", color="avg_return", color_continuous_scale="RdYlGn")
    fig.update_layout(height=450)
    return fig


def plot_portfolio_pie(weights: dict):
    fig = px.pie(names=list(weights.keys()), values=list(weights.values()), title="Portfolio Allocation")
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def plot_risk_comparison(risk_df: pd.DataFrame):
    top = risk_df.head(15)
    fig = px.scatter(
        top, x="volatility", y="annualized_return", size="sharpe_ratio",
        hover_name="symbol", color="sharpe_ratio", color_continuous_scale="Viridis",
        title="Risk-Return Profile (Top 15 by Sharpe Ratio)",
        labels={"volatility": "Volatility (Ann.)", "annualized_return": "Return (Ann.)"},
    )
    fig.update_layout(height=450)
    return fig


def main():
    st.markdown('<p class="main-header">NIFTY-50 Investment Intelligence Platform</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-powered decision support for stock analysis, portfolio construction, and risk assessment</p>',
        unsafe_allow_html=True,
    )

    try:
        df, config = load_data()
    except FileNotFoundError:
        st.error(
            "No data found. Run:\n\n"
            "```\npython scripts/generate_sample_data.py\npython scripts/train_models.py\n```"
        )
        st.stop()

    symbols = get_available_symbols(df)
    predictor = load_predictor()

    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/NSE_logo.svg/200px-NSE_logo.svg.png", width=120)
        st.header("Navigation")
        page = st.radio(
            "Select Module",
            [
                "Dashboard Overview",
                "Stock Predictor",
                "Forecasting",
                "Portfolio Builder",
                "Risk Assessment",
                "Anomaly Detection",
                "Personalized Strategy",
                "Explainability",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(f"Data: {df['Date'].min().date()} to {df['Date'].max().date()}")
        st.caption(f"Stocks: {len(symbols)} | Records: {len(df):,}")

    if page == "Dashboard Overview":
        render_overview(df, predictor)
    elif page == "Stock Predictor":
        render_predictor(df, predictor, symbols, config)
    elif page == "Forecasting":
        render_forecasting(df, predictor, symbols)
    elif page == "Portfolio Builder":
        render_portfolio(df, config)
    elif page == "Risk Assessment":
        render_risk(df, config, symbols)
    elif page == "Anomaly Detection":
        render_anomalies(df, config)
    elif page == "Personalized Strategy":
        render_personalized(df, config)
    elif page == "Explainability":
        render_explainability(df, predictor, symbols)


def render_overview(df, predictor):
    col1, col2, col3, col4 = st.columns(4)
    returns = df.groupby("Symbol")["Close"].apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    col1.metric("Stocks Tracked", df["Symbol"].nunique())
    col2.metric("Avg Total Return", f"{returns.mean():.1%}")
    col3.metric("Best Performer", returns.idxmax())
    col4.metric("Data Span (Years)", f"{(df['Date'].max() - df['Date'].min()).days / 365:.0f}")

    st.subheader("Market Overview")
    c1, c2 = st.columns(2)
    with c1:
        selected = st.selectbox("Select stock for chart", sorted(df["Symbol"].unique()), key="overview_stock")
        st.plotly_chart(plot_price_history(df, selected), use_container_width=True)
    with c2:
        sector_fig = plot_sector_performance(df)
        if sector_fig:
            st.plotly_chart(sector_fig, use_container_width=True)
        else:
            st.info("Sector metadata not available.")

    if predictor and predictor.metrics:
        st.subheader("Model Performance Summary")
        m = predictor.metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Return MAE", f"{m['regression']['mae']:.4f}")
        c2.metric("Return RMSE", f"{m['regression']['rmse']:.4f}")
        c3.metric("Direction Accuracy", f"{m['classification']['accuracy']:.1%}")
        c4.metric("R² Score", f"{m['regression']['r2']:.3f}")


def render_predictor(df, predictor, symbols, config):
    st.header("Stock Predictor Engine")
    st.markdown("Forecast returns and price direction using ML models trained on technical indicators.")

    if predictor is None:
        st.warning("Model not trained. Run `python scripts/train_models.py`")
        return

    symbol = st.selectbox("Select Stock", symbols)
    horizon = config["model"]["prediction_horizon"]

    forecast = predictor.forecast_price(df, symbol)
    if forecast:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Price", f"₹{forecast['current_close']:,.2f}")
        c2.metric(f"Predicted Return ({horizon}d)", f"{forecast['predicted_return']:.2%}")
        c3.metric("Predicted Price", f"₹{forecast['predicted_close']:,.2f}")
        c4.metric("Direction", forecast["direction"], delta=f"{forecast['confidence']:.0%} confidence")

        st.markdown(f'<div class="insight-box">Expected {forecast["direction"].lower()} movement over '
                    f'{horizon} trading days based on momentum, volatility, and volume patterns.</div>',
                    unsafe_allow_html=True)

    st.plotly_chart(plot_price_history(df, symbol), use_container_width=True)

    st.subheader("Feature Importance")
    imp = predictor.feature_importance().head(15)
    fig = px.bar(imp, x="importance", y="feature", orientation="h", title="Top Predictive Features")
    fig.update_layout(height=450, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    if predictor.metrics:
        with st.expander("Model Evaluation Metrics"):
            st.json(predictor.metrics)


def render_forecasting(df, predictor, symbols):
    st.header("Forecasting Module")
    st.markdown("Multi-horizon forecasts for returns, volatility, and price trends.")

    symbol = st.selectbox("Select Stock", symbols, key="forecast_stock")
    forecaster = ForecastingModule()
    forecast = forecaster.full_forecast(df, symbol, predictor)

    vol = forecast["volatility"]
    trend = forecast["trend"]

    st.subheader("Volatility Forecast")
    c1, c2 = st.columns(2)
    c1.metric("Current Volatility (Ann.)", f"{vol['current_volatility']:.2%}")
    c2.metric("Forecast Volatility (Ann.)", f"{vol['forecast_volatility']:.2%}")
    st.caption(vol["assumption"])

    st.subheader("Trend Analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Trend", trend["trend"])
    c2.metric("RSI", f"{trend['rsi']:.1f}")
    c3.metric("Composite Score", f"{trend['composite_score']:.2f}")
    st.caption(trend["limitation"])

    if "return_forecast" in forecast and forecast["return_forecast"]:
        rf = forecast["return_forecast"]
        st.subheader("Return & Price Forecast")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Return", f"{rf['predicted_return']:.2%}")
        c2.metric("Predicted Price", f"₹{rf['predicted_close']:,.2f}")
        c3.metric("Direction", rf["direction"])


def render_portfolio(df, config):
    st.header("Portfolio Construction Module")
    st.markdown("Mean-variance optimized portfolios for different investor profiles.")

    optimizer = PortfolioOptimizer(config)
    with st.spinner("Optimizing portfolios..."):
        try:
            portfolios = optimizer.build_all_portfolios(df)
        except ValueError as e:
            st.error(str(e))
            return

    profile = st.selectbox("Investor Profile", ["conservative", "balanced", "aggressive"])
    p = portfolios[profile]

    c1, c2, c3 = st.columns(3)
    c1.metric("Expected Return", f"{p.expected_return:.2%}")
    c2.metric("Volatility", f"{p.volatility:.2%}")
    c3.metric("Sharpe Ratio", f"{p.sharpe_ratio:.2f}")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(plot_portfolio_pie(p.weights), use_container_width=True)
    with c2:
        alloc_df = pd.DataFrame(list(p.weights.items()), columns=["Stock", "Weight"])
        alloc_df["Weight"] = alloc_df["Weight"].apply(lambda x: f"{x:.2%}")
        st.dataframe(alloc_df, use_container_width=True, hide_index=True)

    st.markdown(f'<div class="insight-box">{p.justification}</div>', unsafe_allow_html=True)

    st.subheader("Compare All Profiles")
    compare = pd.DataFrame([
        {"Profile": k, "Return": v.expected_return, "Volatility": v.volatility, "Sharpe": v.sharpe_ratio}
        for k, v in portfolios.items()
    ])
    fig = px.bar(compare, x="Profile", y=["Return", "Volatility", "Sharpe"], barmode="group",
                 title="Portfolio Profile Comparison")
    st.plotly_chart(fig, use_container_width=True)


def render_risk(df, config, symbols):
    st.header("Risk Assessment Module")
    assessor = RiskAssessor(config)

    mode = st.radio("Analysis Mode", ["Individual Stock", "Full Market Scan"], horizontal=True)

    if mode == "Individual Stock":
        symbol = st.selectbox("Select Stock", symbols, key="risk_stock")
        metrics = assessor.assess_stock(df, symbol)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Volatility", f"{metrics.volatility:.2%}")
        c2.metric("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
        c3.metric("Max Drawdown", f"{metrics.max_drawdown:.2%}")
        c4.metric("Sortino Ratio", f"{metrics.sortino_ratio:.2f}")

        c1, c2 = st.columns(2)
        c1.metric("VaR (95%)", f"{metrics.var_95:.2%}")
        c2.metric("CVaR (95%)", f"{metrics.cvar_95:.2%}")

        st.markdown(f'<div class="insight-box">{assessor.risk_summary_text(metrics)}</div>', unsafe_allow_html=True)

        stock = df[df["Symbol"] == symbol].sort_values("Date")
        returns = stock["Close"].pct_change()
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=stock["Date"], y=drawdown, fill="tozeroy", name="Drawdown"))
        fig.update_layout(title=f"{symbol} Drawdown History", yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        risk_df = assessor.assess_all_stocks(df)
        st.plotly_chart(plot_risk_comparison(risk_df), use_container_width=True)
        st.dataframe(
            risk_df.style.format({
                "volatility": "{:.2%}", "annualized_return": "{:.2%}",
                "max_drawdown": "{:.2%}", "var_95": "{:.2%}", "cvar_95": "{:.2%}",
                "sharpe_ratio": "{:.2f}", "sortino_ratio": "{:.2f}",
            }),
            use_container_width=True, hide_index=True,
        )


def render_anomalies(df, config):
    st.header("Market Anomaly Detection")
    st.markdown("Identify unusual volatility spikes, extreme returns, and abnormal trading volume.")

    detector = AnomalyDetector(config)
    n = st.slider("Number of recent anomalies", 10, 100, 30)

    with st.spinner("Scanning for anomalies..."):
        anomalies = detector.get_recent_anomalies(df, n=n)

    c1, c2, c3 = st.columns(3)
    c1.metric("Anomalies Found", len(anomalies))
    if not anomalies.empty:
        c2.metric("Most Recent", str(anomalies.iloc[0]["Date"].date()))
        type_counts = anomalies["anomaly_type"].value_counts()
        c3.metric("Top Type", type_counts.index[0] if len(type_counts) else "N/A")

    if not anomalies.empty:
        fig = px.scatter(
            anomalies, x="Date", y="return", color="anomaly_type", size="volume_zscore",
            hover_data=["Symbol", "Close", "volatility_21"],
            title="Detected Market Anomalies",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(anomalies, use_container_width=True, hide_index=True)
    else:
        st.info("No anomalies detected with current parameters.")


def render_personalized(df, config):
    st.header("Personalized Investment Strategy")
    st.markdown("Tailored portfolio recommendations based on your risk profile and goals.")

    risk = st.slider("Risk Tolerance", 0.0, 1.0, 0.5, 0.05, help="0 = Conservative, 1 = Aggressive")
    horizon = st.selectbox("Investment Horizon", [1, 3, 5, 10, 15], index=2)
    goal = st.selectbox("Investment Goal", ["wealth_growth", "income_generation", "capital_preservation"])

    optimizer = PortfolioOptimizer(config)
    with st.spinner("Building personalized portfolio..."):
        try:
            result = optimizer.personalized_recommendation(df, risk, horizon, goal)
        except ValueError as e:
            st.error(str(e))
            return

    st.success(f"Recommended Profile: **{result.profile.capitalize()}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Expected Return", f"{result.expected_return:.2%}")
    c2.metric("Portfolio Risk", f"{result.volatility:.2%}")
    c3.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")

    st.plotly_chart(plot_portfolio_pie(result.weights), use_container_width=True)
    st.markdown(f'<div class="insight-box">{result.justification}</div>', unsafe_allow_html=True)


def render_explainability(df, predictor, symbols):
    st.header("Explainable AI Framework")
    st.markdown("Understand why the system makes specific predictions and recommendations.")

    if predictor is None:
        st.warning("Train models first to enable explanations.")
        return

    symbol = st.selectbox("Select Stock for Explanation", symbols, key="xai_stock")
    explainer = ModelExplainer(predictor)
    explanation = explainer.explain_prediction(df, symbol)

    if "error" in explanation:
        st.error(explanation["error"])
        return

    st.subheader(f"Prediction Explanation: {symbol}")
    c1, c2 = st.columns(2)
    c1.metric("Predicted Return", f"{explanation['predicted_return']:.2%}")
    c2.metric("Direction", explanation["direction"])

    st.markdown(f'<div class="insight-box">{explanation["narrative"]}</div>', unsafe_allow_html=True)

    drivers = pd.DataFrame(explanation["top_drivers"])
    fig = px.bar(drivers, x="importance", y="feature", orientation="h", title="Feature Importance Drivers")
    fig.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    if "shap_values" in explanation:
        st.subheader("SHAP Values")
        shap_df = pd.DataFrame(explanation["shap_values"])
        fig = px.bar(shap_df, x="shap_value", y="feature", orientation="h", color="shap_value",
                     color_continuous_scale="RdBu", title="SHAP Feature Contributions")
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
