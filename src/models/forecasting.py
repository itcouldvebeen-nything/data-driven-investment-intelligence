"""Extended forecasting: returns, volatility, and price trends."""

import numpy as np
import pandas as pd

from src.data.features import add_technical_indicators
from src.utils.config_loader import load_config


class ForecastingModule:
    """Forecasts returns, volatility, and price trends."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self.horizon = self.config["model"]["prediction_horizon"]

    def forecast_volatility(self, df: pd.DataFrame, symbol: str, window: int = 21) -> dict:
        stock = df[df["Symbol"] == symbol].sort_values("Date")
        returns = stock["Close"].pct_change().dropna()
        current_vol = float(returns.tail(window).std() * np.sqrt(252))
        ewma_vol = float(returns.ewm(span=window).std().iloc[-1] * np.sqrt(252))
        trend = returns.tail(window).std() / returns.tail(window * 2).std() if len(returns) > window * 2 else 1.0
        forecast_vol = ewma_vol * float(trend)
        return {
            "symbol": symbol,
            "current_volatility": current_vol,
            "forecast_volatility": forecast_vol,
            "horizon_days": self.horizon,
            "assumption": "EWMA-based extrapolation assuming volatility clustering persists.",
        }

    def forecast_trend(self, df: pd.DataFrame, symbol: str) -> dict:
        feat_cfg = self.config["features"]
        stock = df[df["Symbol"] == symbol].copy()
        featured = add_technical_indicators(
            stock,
            ma_windows=feat_cfg["ma_windows"],
            ema_windows=feat_cfg["ema_windows"],
            rsi_window=feat_cfg["rsi_window"],
            macd_fast=feat_cfg["macd_fast"],
            macd_slow=feat_cfg["macd_slow"],
            macd_signal=feat_cfg["macd_signal"],
            bollinger_window=feat_cfg["bollinger_window"],
            bollinger_std=feat_cfg["bollinger_std"],
            volatility_window=feat_cfg["volatility_window"],
        )
        latest = featured.iloc[-1]
        ma_signal = 1 if latest["Close"] > latest.get("ma_50", latest["Close"]) else -1
        macd_signal = 1 if latest.get("macd_hist", 0) > 0 else -1
        rsi = latest.get("rsi", 50)
        rsi_signal = 1 if rsi < 70 else (-1 if rsi > 70 else 0)

        composite = (ma_signal + macd_signal + rsi_signal) / 3
        if composite > 0.33:
            trend = "Bullish"
        elif composite < -0.33:
            trend = "Bearish"
        else:
            trend = "Neutral"

        return {
            "symbol": symbol,
            "trend": trend,
            "composite_score": float(composite),
            "rsi": float(rsi),
            "ma_signal": "Above MA-50" if ma_signal > 0 else "Below MA-50",
            "macd_signal": "Positive" if macd_signal > 0 else "Negative",
            "limitation": "Trend based on lagging indicators; sudden regime changes not captured.",
        }

    def full_forecast(self, df: pd.DataFrame, symbol: str, predictor=None) -> dict:
        result = {
            "volatility": self.forecast_volatility(df, symbol),
            "trend": self.forecast_trend(df, symbol),
        }
        if predictor is not None:
            result["return_forecast"] = predictor.forecast_price(df, symbol)
        return result
