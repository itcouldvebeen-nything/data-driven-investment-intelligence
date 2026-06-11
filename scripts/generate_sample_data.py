"""Generate synthetic NIFTY-50-style data for demo and testing."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config_loader import get_paths

NIFTY50_SYMBOLS = [
    ("ADANIPORTS", "Adani Ports", "Infrastructure"),
    ("ASIANPAINT", "Asian Paints", "Consumer Goods"),
    ("AXISBANK", "Axis Bank", "Financial Services"),
    ("BAJFINANCE", "Bajaj Finance", "Financial Services"),
    ("BAJAJFINSV", "Bajaj Finserv", "Financial Services"),
    ("BPCL", "BPCL", "Energy"),
    ("BHARTIARTL", "Bharti Airtel", "Telecommunication"),
    ("INFRATEL", "Bharti Infratel", "Telecommunication"),
    ("CIPLA", "Cipla", "Pharmaceuticals"),
    ("COALINDIA", "Coal India", "Energy"),
    ("DRREDDY", "Dr Reddy's", "Pharmaceuticals"),
    ("EICHERMOT", "Eicher Motors", "Automobile"),
    ("GAIL", "GAIL", "Energy"),
    ("GRASIM", "Grasim", "Manufacturing"),
    ("HCLTECH", "HCL Tech", "Information Technology"),
    ("HDFCBANK", "HDFC Bank", "Financial Services"),
    ("HEROMOTOCO", "Hero MotoCorp", "Automobile"),
    ("HINDALCO", "Hindalco", "Metals"),
    ("HINDUNILVR", "Hindustan Unilever", "Consumer Goods"),
    ("HDFC", "HDFC", "Financial Services"),
    ("ITC", "ITC", "Consumer Goods"),
    ("ICICIBANK", "ICICI Bank", "Financial Services"),
    ("IBULHSGFIN", "Indiabulls Housing", "Financial Services"),
    ("IOC", "Indian Oil", "Energy"),
    ("INFY", "Infosys", "Information Technology"),
    ("INDUSINDBK", "IndusInd Bank", "Financial Services"),
    ("JSWSTEEL", "JSW Steel", "Metals"),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Financial Services"),
    ("LT", "L&T", "Infrastructure"),
    ("LUPIN", "Lupin", "Pharmaceuticals"),
    ("M&M", "Mahindra & Mahindra", "Automobile"),
    ("MARUTI", "Maruti Suzuki", "Automobile"),
    ("NTPC", "NTPC", "Energy"),
    ("ONGC", "ONGC", "Energy"),
    ("POWERGRID", "Power Grid", "Energy"),
    ("RELIANCE", "Reliance Industries", "Energy"),
    ("SBIN", "State Bank of India", "Financial Services"),
    ("SHREECEM", "Shree Cement", "Manufacturing"),
    ("SUNPHARMA", "Sun Pharma", "Pharmaceuticals"),
    ("TCS", "Tata Consultancy Services", "Information Technology"),
    ("TATAMOTORS", "Tata Motors", "Automobile"),
    ("TATASTEEL", "Tata Steel", "Metals"),
    ("TECHM", "Tech Mahindra", "Information Technology"),
    ("TITAN", "Titan", "Consumer Goods"),
    ("UPL", "UPL", "Chemicals"),
    ("ULTRACEMCO", "UltraTech Cement", "Manufacturing"),
    ("VEDL", "Vedanta", "Metals"),
    ("WIPRO", "Wipro", "Information Technology"),
    ("YESBANK", "Yes Bank", "Financial Services"),
    ("ZEEL", "Zee Entertainment", "Media"),
]


def simulate_stock(symbol: str, start: str, end: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    base_price = rng.uniform(100, 3000)
    drift = rng.uniform(-0.0001, 0.0003)
    vol = rng.uniform(0.012, 0.028)

    returns = rng.normal(drift, vol, n)
    # Add occasional spikes for anomaly detection demo
    spike_idx = rng.choice(n, size=max(1, n // 200), replace=False)
    returns[spike_idx] *= rng.uniform(2.5, 4.0, size=len(spike_idx))

    close = base_price * np.cumprod(1 + returns)
    open_p = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_p, close) * (1 + rng.uniform(0, 0.015, n))
    low = np.minimum(open_p, close) * (1 - rng.uniform(0, 0.015, n))
    volume = rng.integers(100_000, 5_000_000, n).astype(float)
    volume[spike_idx] *= rng.uniform(2, 5, size=len(spike_idx))

    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]

    df = pd.DataFrame(
        {
            "Date": dates,
            "Symbol": symbol,
            "Series": "EQ",
            "Prev Close": prev_close,
            "Open": open_p,
            "High": high,
            "Low": low,
            "Last": close,
            "Close": close,
            "VWAP": (high + low + close) / 3,
            "Volume": volume,
            "Turnover": volume * close,
            "Trades": rng.integers(1000, 50000, n),
            "Deliverable Volume": volume * rng.uniform(0.3, 0.7, n),
            "%Deliverable": rng.uniform(30, 70, n),
        }
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate sample NIFTY-50 data")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2021-04-30")
    args = parser.parse_args()

    paths = get_paths()
    raw_dir = paths["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    for i, (symbol, name, industry) in enumerate(NIFTY50_SYMBOLS):
        df = simulate_stock(symbol, args.start, args.end, seed=42 + i)
        df.to_csv(raw_dir / f"{symbol}.csv", index=False)
        metadata_rows.append(
            {"Symbol": symbol, "Company Name": name, "Industry": industry, "Series": "EQ"}
        )

    pd.DataFrame(metadata_rows).to_csv(raw_dir / "stock_metadata.csv", index=False)
    print(f"Generated {len(NIFTY50_SYMBOLS)} stock files in {raw_dir}")


if __name__ == "__main__":
    main()
