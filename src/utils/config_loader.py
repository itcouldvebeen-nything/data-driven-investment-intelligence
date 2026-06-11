"""Configuration utilities."""

from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path else ROOT_DIR / "config" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_paths(config: dict | None = None) -> dict[str, Path]:
    cfg = config or load_config()
    return {
        "root": ROOT_DIR,
        "raw": ROOT_DIR / cfg["data"]["raw_dir"],
        "processed": ROOT_DIR / cfg["data"]["processed_dir"],
        "models": ROOT_DIR / cfg["model"]["models_dir"],
    }
