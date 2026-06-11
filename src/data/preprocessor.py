"""Data preprocessing pipeline."""

import numpy as np
import pandas as pd

from src.data.features import add_targets, add_technical_indicators, get_feature_columns
from src.utils.config_loader import load_config


def build_feature_matrix(
    df: pd.DataFrame,
    config: dict | None = None,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    cfg = config or load_config()
    feat_cfg = cfg["features"]
    model_cfg = cfg["model"]

    featured = add_technical_indicators(
        df,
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
    featured = add_targets(featured, horizon=model_cfg["prediction_horizon"])

    if drop_na:
        featured = featured.replace([np.inf, -np.inf], np.nan)
        featured = featured.dropna(subset=get_feature_columns(featured) + ["future_return", "direction"])

    feature_cols = get_feature_columns(featured)
    return featured, feature_cols


def time_series_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    date_col: str = "Date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(date_col)
    split_idx = int(len(df) * (1 - test_size))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def split_by_symbol(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts, test_parts = [], []
    for _, group in df.groupby("Symbol"):
        tr, te = time_series_split(group, test_size=test_size)
        train_parts.append(tr)
        test_parts.append(te)
    return pd.concat(train_parts), pd.concat(test_parts)
