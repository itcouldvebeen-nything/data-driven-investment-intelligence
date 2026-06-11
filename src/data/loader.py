"""Data loading utilities for NIFTY-50 dataset."""

from pathlib import Path

import pandas as pd

from src.utils.config_loader import get_paths, load_config

STANDARD_COLUMNS = [
    "Date",
    "Symbol",
    "Series",
    "Prev Close",
    "Open",
    "High",
    "Low",
    "Last",
    "Close",
    "VWAP",
    "Volume",
    "Turnover",
    "Trades",
    "Deliverable Volume",
    "%Deliverable",
]

METADATA_COLUMNS = ["Symbol", "Company Name", "Industry", "Series", "ISIN Code"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Open", "High", "Low", "Close", "Volume", "Turnover", "VWAP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_stock_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_columns(df)
    if "Symbol" not in df.columns:
        df["Symbol"] = path.stem.upper()
    return df


def list_stock_files(raw_dir: Path) -> list[Path]:
    exclude = {"stock_metadata.csv", "nifty50_all.csv", "nifty50.csv"}
    files = []
    for p in raw_dir.glob("*.csv"):
        if p.name.lower() not in exclude and not p.name.lower().startswith("metadata"):
            files.append(p)
    return sorted(files)


def load_metadata(raw_dir: Path) -> pd.DataFrame | None:
    for name in ("stock_metadata.csv", "StockMetadata.csv", "metadata.csv"):
        path = raw_dir / name
        if path.exists():
            meta = pd.read_csv(path)
            meta.columns = [c.strip() for c in meta.columns]
            return meta
    return None


def load_all_stocks(raw_dir: Path | None = None) -> pd.DataFrame:
    paths = get_paths()
    raw_dir = raw_dir or paths["raw"]
    stock_files = list_stock_files(raw_dir)
    if not stock_files:
        raise FileNotFoundError(
            f"No stock CSV files found in {raw_dir}. "
            "Run scripts/download_data.py or scripts/generate_sample_data.py first."
        )

    frames = []
    for fp in stock_files:
        try:
            df = load_stock_csv(fp)
            frames.append(df)
        except Exception as exc:
            print(f"Warning: skipping {fp.name}: {exc}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["Date", "Close"])
    combined = combined.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    metadata = load_metadata(raw_dir)
    if metadata is not None and "Symbol" in metadata.columns:
        industry_col = next(
            (c for c in metadata.columns if "industry" in c.lower() or "sector" in c.lower()),
            None,
        )
        if industry_col:
            meta_subset = metadata[["Symbol", industry_col]].drop_duplicates("Symbol")
            meta_subset = meta_subset.rename(columns={industry_col: "Industry"})
            combined = combined.merge(meta_subset, on="Symbol", how="left")

    return combined


def save_processed(df: pd.DataFrame, config: dict | None = None) -> Path:
    cfg = config or load_config()
    paths = get_paths(cfg)
    paths["processed"].mkdir(parents=True, exist_ok=True)
    out_path = paths["processed"] / cfg["data"]["combined_file"]
    df.to_parquet(out_path, index=False)
    return out_path


def load_processed(config: dict | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    paths = get_paths(cfg)
    out_path = paths["processed"] / cfg["data"]["combined_file"]
    if out_path.exists():
        return pd.read_parquet(out_path)
    df = load_all_stocks(paths["raw"])
    save_processed(df, cfg)
    return df


def get_available_symbols(df: pd.DataFrame | None = None) -> list[str]:
    if df is None:
        df = load_processed()
    return sorted(df["Symbol"].unique().tolist())
