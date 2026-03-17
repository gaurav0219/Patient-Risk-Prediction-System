"""Configuration loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "project_config.yaml"


@dataclass(slots=True)
class DatasetConfig:
    name: str
    description: str
    urls: list[str]
    local_filename: str


@dataclass(slots=True)
class TrainingConfig:
    random_state: int
    test_size: float
    validation_size: float
    cv_folds: int
    xgb_tuning_trials: int
    xgb_cv_folds: int
    probability_threshold: float
    threshold_metric: str
    threshold_grid_size: int
    early_stopping_rounds: int
    shap_sample_size: int
    test_prediction_export_rows: int


@dataclass(slots=True)
class ReportingConfig:
    top_n_drivers: int
    min_segment_size: int


@dataclass(slots=True)
class ProjectInfo:
    name: str
    use_case: str
    target_column: str
    positive_class_label: str


@dataclass(slots=True)
class ProjectConfig:
    info: ProjectInfo
    dataset: DatasetConfig
    training: TrainingConfig
    reporting: ReportingConfig
    root_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    model_dir: Path
    reports_dir: Path
    figures_dir: Path


def load_config(config_path: Path | None = None) -> ProjectConfig:
    """Load the YAML config and attach resolved project paths."""

    path = config_path or DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    root_dir = ROOT_DIR
    return ProjectConfig(
        info=ProjectInfo(**raw["project"]),
        dataset=DatasetConfig(**raw["dataset"]),
        training=TrainingConfig(**raw["training"]),
        reporting=ReportingConfig(**raw["reporting"]),
        root_dir=root_dir,
        raw_data_dir=root_dir / "data" / "raw",
        processed_data_dir=root_dir / "data" / "processed",
        model_dir=root_dir / "models",
        reports_dir=root_dir / "reports",
        figures_dir=root_dir / "reports" / "figures",
    )


def ensure_project_directories(config: ProjectConfig) -> None:
    """Create runtime directories expected by the project."""

    for path in (
        config.raw_data_dir,
        config.processed_data_dir,
        config.model_dir,
        config.reports_dir,
        config.figures_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
