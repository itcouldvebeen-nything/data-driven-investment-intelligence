"""Stock prediction engine."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.data.preprocessor import build_feature_matrix, split_by_symbol
from src.utils.config_loader import get_paths, load_config
from src.utils.metrics import classification_metrics, regression_metrics


def _build_regressor(name: str, random_state: int):
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
        )
    return GradientBoostingRegressor(random_state=random_state)


def _build_classifier(name: str, random_state: int):
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss",
        )
    return GradientBoostingClassifier(random_state=random_state)


class StockPredictorEngine:
    """Forecasts returns and price direction from engineered features."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self.model_cfg = self.config["model"]
        self.feature_cols: list[str] = []
        self.scaler = StandardScaler()
        self.regressor = _build_regressor(
            self.model_cfg["regressor"], self.model_cfg["random_state"]
        )
        self.classifier = _build_classifier(
            self.model_cfg["classifier"], self.model_cfg["random_state"]
        )
        self.metrics: dict = {}

    def prepare_data(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        featured, self.feature_cols = build_feature_matrix(df, self.config)
        return split_by_symbol(featured, test_size=self.model_cfg["test_size"])

    def train(self, df: pd.DataFrame) -> dict:
        train_df, test_df = self.prepare_data(df)

        x_train = train_df[self.feature_cols].values
        y_train_reg = train_df["future_return"].values
        y_train_cls = train_df["direction"].values

        x_test = test_df[self.feature_cols].values
        y_test_reg = test_df["future_return"].values
        y_test_cls = test_df["direction"].values

        x_train_scaled = self.scaler.fit_transform(x_train)
        x_test_scaled = self.scaler.transform(x_test)

        self.regressor.fit(x_train_scaled, y_train_reg)
        self.classifier.fit(x_train_scaled, y_train_cls)

        reg_pred = self.regressor.predict(x_test_scaled)
        cls_pred = self.classifier.predict(x_test_scaled)

        self.metrics = {
            "regression": regression_metrics(y_test_reg, reg_pred),
            "classification": classification_metrics(y_test_cls, cls_pred),
            "train_samples": len(train_df),
            "test_samples": len(test_df),
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        featured, cols = build_feature_matrix(df, self.config)
        if not self.feature_cols:
            self.feature_cols = cols
        latest = featured.groupby("Symbol").tail(1).copy()
        x = self.scaler.transform(latest[self.feature_cols].values)
        latest["predicted_return"] = self.regressor.predict(x)
        latest["predicted_direction"] = self.classifier.predict(x)
        latest["predicted_direction_prob"] = self.classifier.predict_proba(x)[:, 1]
        return latest[
            ["Symbol", "Date", "Close", "predicted_return", "predicted_direction", "predicted_direction_prob"]
        ]

    def forecast_price(self, df: pd.DataFrame, symbol: str) -> dict:
        stock_df = df[df["Symbol"] == symbol].copy()
        pred = self.predict(stock_df)
        if pred.empty:
            return {}
        row = pred.iloc[0]
        horizon = self.model_cfg["prediction_horizon"]
        predicted_close = float(row["Close"] * (1 + row["predicted_return"]))
        return {
            "symbol": symbol,
            "current_close": float(row["Close"]),
            "predicted_return": float(row["predicted_return"]),
            "predicted_close": predicted_close,
            "direction": "Up" if row["predicted_direction"] == 1 else "Down",
            "confidence": float(row["predicted_direction_prob"]),
            "horizon_days": horizon,
        }

    def feature_importance(self) -> pd.DataFrame:
        if hasattr(self.regressor, "feature_importances_"):
            imp = self.regressor.feature_importances_
        else:
            imp = np.zeros(len(self.feature_cols))
        return (
            pd.DataFrame({"feature": self.feature_cols, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, directory: Path | None = None) -> Path:
        paths = get_paths(self.config)
        directory = directory or paths["models"]
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "regressor": self.regressor,
            "classifier": self.classifier,
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "metrics": self.metrics,
            "config": self.config,
        }
        out = directory / "stock_predictor.joblib"
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: Path | None = None) -> "StockPredictorEngine":
        paths = get_paths()
        path = path or paths["models"] / "stock_predictor.joblib"
        payload = joblib.load(path)
        engine = cls(payload.get("config"))
        engine.regressor = payload["regressor"]
        engine.classifier = payload["classifier"]
        engine.scaler = payload["scaler"]
        engine.feature_cols = payload["feature_cols"]
        engine.metrics = payload.get("metrics", {})
        return engine
