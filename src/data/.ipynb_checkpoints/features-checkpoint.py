"""Feature engineering for stock data."""

import numpy as np
import pandas as pd


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def add_technical_indicators(
    df: pd.DataFrame,
    ma_windows: list[int] | None = None,
    ema_windows: list[int] | None = None,
    rsi_window: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bollinger_window: int = 20,
    bollinger_std: float = 2.0,
    volatility_window: int = 21,
) -> pd.DataFrame:
    ma_windows = ma_windows or [5, 10, 20, 50]
    ema_windows = ema_windows or [12, 26]

    out = df.copy()
    out = out.sort_values(["Symbol", "Date"])

    grouped = out.groupby("Symbol", group_keys=False)

    out["return"] = grouped["Close"].pct_change()
    out["log_return"] = grouped["Close"].apply(lambda s: np.log(s / s.shift(1)))

    for w in ma_windows:
        out[f"ma_{w}"] = grouped["Close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        out[f"close_to_ma_{w}"] = out["Close"] / out[f"ma_{w}"] - 1

    for w in ema_windows:
        out[f"ema_{w}"] = grouped["Close"].transform(lambda s: _ema(s, w))

    # RSI
    def compute_rsi(close: pd.Series, window: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
        loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    out["rsi"] = grouped["Close"].transform(lambda s: compute_rsi(s, rsi_window))

    # MACD
    ema_fast = grouped["Close"].transform(lambda s: _ema(s, macd_fast))
    ema_slow = grouped["Close"].transform(lambda s: _ema(s, macd_slow))
    out["macd"] = ema_fast - ema_slow
    out["macd_signal"] = out.groupby("Symbol")["macd"].transform(lambda s: _ema(s, macd_signal))
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands
    rolling_mean = grouped["Close"].transform(
        lambda s: s.rolling(bollinger_window, min_periods=bollinger_window).mean()
    )
    rolling_std = grouped["Close"].transform(
        lambda s: s.rolling(bollinger_window, min_periods=bollinger_window).std()
    )
    out["bb_upper"] = rolling_mean + bollinger_std * rolling_std
    out["bb_lower"] = rolling_mean - bollinger_std * rolling_std
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / rolling_mean
    out["bb_position"] = (out["Close"] - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"])

    # Volatility & momentum
    out["volatility_21"] = grouped["return"].transform(
        lambda s: s.rolling(volatility_window, min_periods=volatility_window).std()
    )
    out["momentum_10"] = grouped["Close"].transform(lambda s: s.pct_change(10))
    out["momentum_21"] = grouped["Close"].transform(lambda s: s.pct_change(21))

    # Volume features
    out["volume_ma_20"] = grouped["Volume"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    out["volume_ratio"] = out["Volume"] / out["volume_ma_20"]
    vol_std = grouped["Volume"].transform(lambda s: s.rolling(20, min_periods=20).std())
    out["volume_zscore"] = (out["Volume"] - out["volume_ma_20"]) / vol_std.replace(0, np.nan)

    # Price range
    out["daily_range"] = (out["High"] - out["Low"]) / out["Close"]
    if "Prev Close" in out.columns:
        out["gap"] = (out["Open"] - out["Prev Close"]) / out["Prev Close"].replace(0, np.nan)
    else:
        out["gap"] = grouped["Open"].transform(lambda s: s.pct_change())

    return out


def add_targets(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby("Symbol", group_keys=False)
    out["future_return"] = grouped["Close"].transform(
        lambda s: s.shift(-horizon) / s - 1
    )
    out["future_close"] = grouped["Close"].shift(-horizon)
    out["direction"] = (out["future_return"] > 0).astype(int)
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {
        "Date",
        "Symbol",
        "Series",
        "Industry",
        "Company Name",
        "ISIN Code",
        "future_return",
        "future_close",
        "direction",
        "Last",
    }
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in exclude and not c.startswith("future")]
