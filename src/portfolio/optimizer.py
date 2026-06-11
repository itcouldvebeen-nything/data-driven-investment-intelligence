"""Portfolio construction and optimization."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.utils.config_loader import load_config


@dataclass
class PortfolioResult:
    profile: str
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    justification: str
    stocks: list[str]


class PortfolioOptimizer:
    """Mean-variance portfolio optimization for investor profiles."""

    def __init__(self, config: dict | None = None):
        self.config = config or load_config()
        self.risk_free = self.config["portfolio"]["risk_free_rate"]
        self.profiles = self.config["portfolio"]["profiles"]

    def compute_returns_matrix(
        self, df: pd.DataFrame, min_history: int = 252
    ) -> tuple[pd.DataFrame, list[str]]:
        pivot = df.pivot_table(index="Date", columns="Symbol", values="Close")
        returns = pivot.pct_change().dropna(how="all")
        valid = [c for c in returns.columns if returns[c].count() >= min_history]
        returns = returns[valid].dropna(axis=1, how="any")
        return returns, list(returns.columns)

    def _optimize(
        self,
        mean_returns: np.ndarray,
        cov_matrix: np.ndarray,
        symbols: list[str],
        profile_name: str,
        profile_cfg: dict,
    ) -> PortfolioResult:
        n = len(symbols)
        min_w = profile_cfg["min_weight"]
        max_w = profile_cfg["max_weight"]
        max_vol = profile_cfg["max_volatility"]

        def portfolio_stats(weights):
            ret = weights @ mean_returns
            vol = np.sqrt(weights @ cov_matrix @ weights)
            return ret, vol

        def neg_sharpe(weights):
            ret, vol = portfolio_stats(weights)
            if vol < 1e-8:
                return 1e6
            return -(ret - self.risk_free) / vol

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "ineq", "fun": lambda w: max_vol - np.sqrt(w @ cov_matrix @ w)},
        ]
        bounds = [(min_w, max_w) for _ in range(n)]
        x0 = np.ones(n) / n

        result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)

        if not result.success:
            weights = x0
        else:
            weights = result.x
            weights = np.clip(weights, min_w, max_w)
            weights = weights / weights.sum()

        exp_ret, vol = portfolio_stats(weights)
        sharpe = (exp_ret - self.risk_free) / vol if vol > 0 else 0.0

        weight_dict = {s: float(w) for s, w in zip(symbols, weights) if w > 0.001}
        top = sorted(weight_dict.items(), key=lambda x: x[1], reverse=True)

        justification = self._build_justification(profile_name, top, exp_ret, vol, sharpe, max_vol)

        return PortfolioResult(
            profile=profile_name,
            weights=weight_dict,
            expected_return=float(exp_ret),
            volatility=float(vol),
            sharpe_ratio=float(sharpe),
            justification=justification,
            stocks=list(weight_dict.keys()),
        )

    @staticmethod
    def _build_justification(
        profile: str,
        top_holdings: list[tuple[str, float]],
        exp_ret: float,
        vol: float,
        sharpe: float,
        max_vol: float,
    ) -> str:
        holdings_str = ", ".join(f"{s} ({w:.1%})" for s, w in top_holdings[:5])
        return (
            f"{profile.capitalize()} portfolio optimized for risk-adjusted returns. "
            f"Expected annual return: {exp_ret:.2%}, volatility: {vol:.2%} "
            f"(cap: {max_vol:.0%}), Sharpe ratio: {sharpe:.2f}. "
            f"Top allocations: {holdings_str}. "
            f"Diversification constraints limit single-stock exposure."
        )

    def build_all_portfolios(self, df: pd.DataFrame) -> dict[str, PortfolioResult]:
        returns, symbols = self.compute_returns_matrix(df)
        if len(symbols) < 5:
            raise ValueError("Insufficient stocks with complete history for portfolio optimization.")

        mean_returns = returns.mean().values * 252
        cov_matrix = returns.cov().values * 252

        results = {}
        for name, cfg in self.profiles.items():
            results[name] = self._optimize(mean_returns, cov_matrix, symbols, name, cfg)
        return results

    def personalized_recommendation(
        self,
        df: pd.DataFrame,
        risk_tolerance: float,
        investment_horizon_years: int,
        goal: str = "wealth_growth",
    ) -> PortfolioResult:
        """Map user inputs to nearest profile and adjust justification."""
        if risk_tolerance <= 0.33:
            profile = "conservative"
        elif risk_tolerance <= 0.66:
            profile = "balanced"
        else:
            profile = "aggressive"

        portfolios = self.build_all_portfolios(df)
        result = portfolios[profile]
        result.justification += (
            f" Personalized for {goal.replace('_', ' ')} over {investment_horizon_years} years "
            f"with risk tolerance {risk_tolerance:.0%}."
        )
        return result
