"""Dataset acquisition and loading helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from .config import ProjectConfig
from .schema import TARGET_COLUMN


def dataset_path(config: ProjectConfig) -> Path:
    """Return the local path to the raw dataset."""

    return config.raw_data_dir / config.dataset.local_filename


def download_dataset(config: ProjectConfig, force: bool = False) -> Path:
    """Download the raw dataset using configured fallback URLs."""

    target_path = dataset_path(config)
    if target_path.exists() and not force:
        return target_path

    errors: list[str] = []
    for url in config.dataset.urls:
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            target_path.write_bytes(response.content)
            return target_path
        except Exception as exc:  # pragma: no cover
            errors.append(f"{url}: {exc}")

    raise RuntimeError("Unable to download dataset.\n" + "\n".join(errors))


def load_raw_dataset(config: ProjectConfig) -> pd.DataFrame:
    """Load the raw CSV into a DataFrame."""

    raw_path = dataset_path(config)
    if not raw_path.exists():
        raw_path = download_dataset(config)
    return pd.read_csv(raw_path)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Persist a DataFrame to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_json(data: dict | list, path: Path) -> None:
    """Persist JSON-serializable data."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def class_balance(y: pd.Series) -> dict[str, float]:
    """Return class count and rate summary for a binary target."""

    counts = y.value_counts().sort_index()
    total = float(counts.sum())
    return {
        "negative_count": float(counts.get(0, 0)),
        "positive_count": float(counts.get(1, 0)),
        "positive_rate": float(counts.get(1, 0) / total if total else 0.0),
    }


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned dataset into features and target."""

    return df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN]

