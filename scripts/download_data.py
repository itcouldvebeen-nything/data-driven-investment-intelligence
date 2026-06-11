"""Download NIFTY-50 dataset from Kaggle."""

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config_loader import get_paths


def download_kaggle_dataset(dataset: str, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    for zf in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(raw_dir)
        zf.unlink()


def main():
    parser = argparse.ArgumentParser(description="Download NIFTY-50 data from Kaggle")
    parser.add_argument(
        "--dataset",
        default="rohanrao/nifty50-stock-market-data",
        help="Primary Kaggle dataset",
    )
    parser.add_argument(
        "--secondary",
        default=None,
        help="Optional secondary dataset (stoicstatic/india-stock-data-nse-1990-2020)",
    )
    args = parser.parse_args()

    paths = get_paths()
    raw_dir = paths["raw"]

    try:
        download_kaggle_dataset(args.dataset, raw_dir)
        print(f"Primary dataset saved to {raw_dir}")
    except subprocess.CalledProcessError as exc:
        print(
            "Kaggle download failed. Ensure kaggle.json is configured (~/.kaggle/kaggle.json).\n"
            "Fallback: python scripts/generate_sample_data.py"
        )
        raise SystemExit(exc.returncode) from exc

    if args.secondary:
        secondary_dir = raw_dir / "secondary"
        secondary_dir.mkdir(exist_ok=True)
        try:
            download_kaggle_dataset(args.secondary, secondary_dir)
        except subprocess.CalledProcessError:
            print("Secondary dataset download failed (optional).")


if __name__ == "__main__":
    main()
