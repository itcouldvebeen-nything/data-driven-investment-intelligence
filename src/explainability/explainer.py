"""Explainable AI framework for model transparency."""

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ModelExplainer:
    """Provides feature importance and SHAP-based explanations."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.explainer = None

    def feature_importance(self) -> pd.DataFrame:
        return self.predictor.feature_importance()

    def explain_prediction(
        self,
        df: pd.DataFrame,
        symbol: str,
        max_features: int = 10,
    ) -> dict:
        from src.data.preprocessor import build_feature_matrix

        featured, _ = build_feature_matrix(df, self.predictor.config)
        row = featured[featured["Symbol"] == symbol].tail(1)
        if row.empty:
            return {"error": f"No data for {symbol}"}

        x = self.predictor.scaler.transform(row[self.predictor.feature_cols].values)
        pred_return = float(self.predictor.regressor.predict(x)[0])
        direction = int(self.predictor.classifier.predict(x)[0])

        importance = self.feature_importance()
        top_features = importance.head(max_features)

        explanation = {
            "symbol": symbol,
            "predicted_return": pred_return,
            "direction": "Upward" if direction == 1 else "Downward",
            "top_drivers": top_features.to_dict("records"),
            "narrative": self._build_narrative(symbol, pred_return, direction, top_features),
        }

        if SHAP_AVAILABLE:
            try:
                shap_values = self._compute_shap(x)
                if shap_values is not None:
                    explanation["shap_values"] = shap_values
            except Exception:
                pass

        return explanation

    def _compute_shap(self, x: np.ndarray) -> list[dict] | None:
        if not hasattr(self.predictor.regressor, "predict"):
            return None
        explainer = shap.TreeExplainer(self.predictor.regressor)
        sv = explainer.shap_values(x)[0]
        pairs = sorted(
            zip(self.predictor.feature_cols, sv),
            key=lambda p: abs(p[1]),
            reverse=True,
        )[:10]
        return [{"feature": f, "shap_value": float(v)} for f, v in pairs]

    @staticmethod
    def _build_narrative(
        symbol: str,
        pred_return: float,
        direction: int,
        top_features: pd.DataFrame,
    ) -> str:
        drivers = ", ".join(
            f"{r['feature']} (importance {r['importance']:.3f})"
            for _, r in top_features.head(5).iterrows()
        )
        dir_word = "upward" if direction == 1 else "downward"
        return (
            f"Model predicts {dir_word} movement for {symbol} with "
            f"{pred_return:.2%} expected return over the forecast horizon. "
            f"Key drivers: {drivers}. "
            f"These technical indicators capture momentum, volatility, and volume patterns "
            f"that historically preceded similar price movements."
        )

    def portfolio_explanation(self, portfolio_result) -> str:
        weights = portfolio_result.weights
        sorted_w = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        alloc = ", ".join(f"{s}: {w:.1%}" for s, w in sorted_w[:8])
        return (
            f"Portfolio '{portfolio_result.profile}' allocates capital based on mean-variance optimization. "
            f"Expected return {portfolio_result.expected_return:.2%}, risk {portfolio_result.volatility:.2%}, "
            f"Sharpe {portfolio_result.sharpe_ratio:.2f}. Allocations: {alloc}. "
            f"Higher-weight stocks contributed favorable risk-adjusted returns in the training window."
        )
