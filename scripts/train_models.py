"""Train all models and save artifacts."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import load_all_stocks, load_processed, save_processed
from src.models.anomaly_detector import AnomalyDetector
from src.models.predictor import StockPredictorEngine
from src.portfolio.optimizer import PortfolioOptimizer
from src.risk.assessor import RiskAssessor
from src.utils.config_loader import get_paths, load_config


def main():
    config = load_config()
    paths = get_paths(config)
    paths["models"].mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    try:
        df = load_processed(config)
    except FileNotFoundError:
        df = load_all_stocks(paths["raw"])
        save_processed(df, config)

    print(f"Loaded {len(df):,} rows, {df['Symbol'].nunique()} symbols")

    print("Training stock predictor...")
    engine = StockPredictorEngine(config)
    metrics = engine.train(df)
    model_path = engine.save()
    print(f"Model saved to {model_path}")
    print(f"Regression metrics: {metrics['regression']}")
    print(f"Classification metrics: {metrics['classification']}")

    print("Building portfolios...")
    optimizer = PortfolioOptimizer(config)
    portfolios = optimizer.build_all_portfolios(df)
    portfolio_data = {
        name: {
            "weights": p.weights,
            "expected_return": p.expected_return,
            "volatility": p.volatility,
            "sharpe_ratio": p.sharpe_ratio,
            "justification": p.justification,
        }
        for name, p in portfolios.items()
    }
    portfolio_path = paths["models"] / "portfolios.json"
    with open(portfolio_path, "w", encoding="utf-8") as f:
        json.dump(portfolio_data, f, indent=2)
    print(f"Portfolios saved to {portfolio_path}")

    print("Computing risk metrics...")
    assessor = RiskAssessor(config)
    risk_df = assessor.assess_all_stocks(df)
    risk_path = paths["models"] / "risk_metrics.csv"
    risk_df.to_csv(risk_path, index=False)
    print(f"Risk metrics saved to {risk_path}")

    print("Detecting anomalies...")
    detector = AnomalyDetector(config)
    anomalies = detector.get_recent_anomalies(df, n=50)
    anomaly_path = paths["models"] / "recent_anomalies.csv"
    anomalies.to_csv(anomaly_path, index=False)
    print(f"Anomalies saved to {anomaly_path}")

    summary = {
        "model_metrics": metrics,
        "portfolio_count": len(portfolios),
        "stocks_analyzed": int(df["Symbol"].nunique()),
        "anomalies_detected": int(len(anomalies)),
    }
    with open(paths["models"] / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
