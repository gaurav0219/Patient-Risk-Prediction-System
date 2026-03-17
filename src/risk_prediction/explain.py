"""Model explainability utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .modeling import RiskModelBundle
from .schema import ALL_MODEL_FEATURES


def _source_feature_name(encoded_name: str) -> str:
    name = encoded_name.split("__", 1)[-1]
    for candidate in sorted(ALL_MODEL_FEATURES, key=len, reverse=True):
        if name == candidate or name.startswith(candidate + "_"):
            return candidate
    return name


def _build_explainer(bundle: RiskModelBundle, background_matrix: np.ndarray):
    try:
        return shap.TreeExplainer(bundle.estimator)
    except Exception:
        try:
            return shap.LinearExplainer(bundle.estimator, background_matrix)
        except Exception:
            return shap.Explainer(bundle.estimator, background_matrix)


def _extract_shap_values(shap_output) -> np.ndarray:
    if isinstance(shap_output, shap.Explanation):
        values = shap_output.values
    elif isinstance(shap_output, list):
        values = shap_output[-1]
    else:
        values = shap_output

    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def _compute_shap_values(bundle: RiskModelBundle, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    matrix = bundle.transform(X)
    explainer = _build_explainer(bundle, matrix)
    try:
        shap_output = explainer(matrix)
    except Exception:
        shap_output = explainer.shap_values(matrix)

    shap_values = _extract_shap_values(shap_output)
    return np.asarray(shap_values), bundle.feature_names_


def explanation_frame(bundle: RiskModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """Build an aggregated source-feature contribution table for one observation."""

    shap_values, feature_names = _compute_shap_values(bundle, X.reset_index(drop=True))
    contributions = pd.DataFrame(
        {
            "feature": feature_names,
            "source_feature": [_source_feature_name(name) for name in feature_names],
            "contribution": shap_values[0],
        }
    )
    grouped = (
        contributions.groupby("source_feature", as_index=False)["contribution"]
        .sum()
        .sort_values("contribution", key=lambda s: np.abs(s), ascending=False)
    )
    grouped["direction"] = np.where(grouped["contribution"] >= 0, "increases risk", "decreases risk")
    return grouped


def save_local_explanation_plot(explanation_df: pd.DataFrame, output_figure: Path, top_n: int = 8) -> None:
    """Save a local explanation chart for a single example profile."""

    top = explanation_df.head(top_n).sort_values("contribution")
    colors = ["#d55e5e" if value > 0 else "#4c78a8" for value in top["contribution"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top["source_feature"], top["contribution"], color=colors)
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set_title("Local Risk Driver Explanation")
    ax.set_xlabel("SHAP contribution")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_figure, dpi=180)
    plt.close(fig)


def save_global_shap_artifacts(
    bundle: RiskModelBundle,
    X: pd.DataFrame,
    output_csv: Path,
    output_figure: Path,
    sample_size: int,
) -> pd.DataFrame:
    """Compute SHAP values and persist global feature-importance artifacts."""

    sample = X.sample(min(sample_size, len(X)), random_state=42).reset_index(drop=True)
    shap_values, feature_names = _compute_shap_values(bundle, sample)
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "source_feature": [_source_feature_name(name) for name in feature_names],
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    grouped = (
        importance.groupby("source_feature", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    grouped.to_csv(output_csv, index=False)

    top = grouped.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["source_feature"], top["mean_abs_shap"], color="#1f77b4")
    ax.set_title("Top Global Risk Drivers (mean |SHAP|)")
    ax.set_xlabel("Average absolute contribution to churn risk")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    output_figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_figure, dpi=180)
    plt.close(fig)
    return grouped


def explain_single_prediction(bundle: RiskModelBundle, X: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Generate top risk drivers for a single prediction."""

    grouped = explanation_frame(bundle, X).head(top_n)
    explanations = []
    for _, row in grouped.iterrows():
        explanations.append(
            {
                "feature": row["source_feature"],
                "impact": float(row["contribution"]),
                "direction": row["direction"],
            }
        )
    return explanations
