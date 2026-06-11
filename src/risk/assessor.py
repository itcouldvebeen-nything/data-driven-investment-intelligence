"""Risk assessment module."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config_loader import load_config


@dataclass
class RiskMetrics:
    symbol: str
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    annualized_return: float
    risk_adjusted_return: float


class RiskAssessor:
    """Evaluates historical risk for stocks and portfolios."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self.risk_free = self.config["portfolio"]["risk_free_rate"]
        self.trading_days = self.config["risk"]["trading_days"]
        self.confidence = self.config["risk"]["confidence_level"]

    def _compute_metrics(self, returns: pd.Series, symbol: str) -> RiskMetrics:
        returns = returns.dropna()
        if len(returns) < 30:
            return RiskMetrics(symbol, 0, 0, 0, 0, 0, 0, 0, 0)

        ann_return = float(returns.mean() * self.trading_days)
        vol = float(returns.std() * np.sqrt(self.trading_days))
        downside = returns[returns < 0]
        downside_std = float(downside.std() * np.sqrt(self.trading_days)) if len(downside) > 0 else vol

        sharpe = (ann_return - self.risk_free) / vol if vol > 0 else 0.0
        sortino = (ann_return - self.risk_free) / downside_std if downside_std > 0 else 0.0

        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_dd = float(drawdown.min())

        var = float(np.percentile(returns, (1 - self.confidence) * 100))
        cvar = float(returns[returns <= var].mean()) if (returns <= var).any() else var

        risk_adj = ann_return / vol if vol > 0 else 0.0

        return RiskMetrics(
            symbol=symbol,
            volatility=vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            var_95=var,
            cvar_95=cvar,
            annualized_return=ann_return,
            risk_adjusted_return=risk_adj,
        )

    def assess_stock(self, df: pd.DataFrame, symbol: str) -> RiskMetrics:
        stock = df[df["Symbol"] == symbol].sort_values("Date")
        returns = stock["Close"].pct_change()
        return self._compute_metrics(returns, symbol)

    def assess_all_stocks(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for symbol in df["Symbol"].unique():
            metrics = self.assess_stock(df, symbol)
            rows.append(metrics.__dict__)
        return pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False)

    def assess_portfolio(
        self, df: pd.DataFrame, weights: dict[str, float]
    ) -> RiskMetrics:
        pivot = df.pivot_table(index="Date", columns="Symbol", values="Close")
        returns = pivot.pct_change().dropna()
        symbols = [s for s in weights if s in returns.columns]
        w = np.array([weights[s] for s in symbols])
        w = w / w.sum()
        port_returns = (returns[symbols] * w).sum(axis=1)
        return self._compute_metrics(port_returns, "Portfolio")

    def risk_summary_text(self, metrics: RiskMetrics) -> str:
        risk_level = "Low" if metrics.volatility < 0.15 else "Medium" if metrics.volatility < 0.25 else "High"
        return (
            f"{metrics.symbol}: {risk_level} risk (volatility {metrics.volatility:.2%}). "
            f"Sharpe {metrics.sharpe_ratio:.2f}, Sortino {metrics.sortino_ratio:.2f}, "
            f"Max drawdown {metrics.max_drawdown:.2%}, VaR(95%) {metrics.var_95:.2%}."
        )
