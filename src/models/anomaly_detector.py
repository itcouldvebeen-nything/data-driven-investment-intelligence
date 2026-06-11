"""Market anomaly detection."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.data.features import add_technical_indicators
from src.utils.config_loader import load_config


class AnomalyDetector:
    """Detects unusual volatility, volume, and return patterns."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self.anomaly_cfg = self.config["anomaly"]
        self.model = IsolationForest(
            contamination=self.anomaly_cfg["contamination"],
            random_state=self.config["model"]["random_state"],
            n_jobs=-1,
        )
        self.feature_cols = self.anomaly_cfg["features"]

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        feat_cfg = self.config["features"]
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
        featured = featured.replace([np.inf, -np.inf], np.nan).dropna(subset=self.feature_cols)

        x = featured[self.feature_cols].values
        labels = self.model.fit_predict(x)
        scores = self.model.decision_function(x)

        featured["anomaly"] = labels == -1
        featured["anomaly_score"] = scores
        featured["anomaly_type"] = featured.apply(self._classify_anomaly, axis=1)
        return featured

    @staticmethod
    def _classify_anomaly(row: pd.Series) -> str:
        if not row.get("anomaly", False):
            return "Normal"
        if abs(row.get("volume_zscore", 0)) > 2.5:
            return "Unusual Volume"
        if row.get("volatility_21", 0) > 0.04:
            return "Volatility Spike"
        if abs(row.get("return", 0)) > 0.05:
            return "Extreme Return"
        return "General Anomaly"

    def get_recent_anomalies(self, df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        result = self.fit_predict(df)
        anomalies = result[result["anomaly"]].sort_values("Date", ascending=False).head(n)
        return anomalies[
            ["Date", "Symbol", "Close", "return", "volatility_21", "volume_zscore", "anomaly_type", "anomaly_score"]
        ]
