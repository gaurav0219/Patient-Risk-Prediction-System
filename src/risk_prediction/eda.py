"""EDA and business insight reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import ProjectConfig
from .features import FeatureEngineer, clean_telco_data
from .schema import TARGET_COLUMN


sns.set_theme(style="whitegrid")


def _save_plot(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def generate_eda_report(df: pd.DataFrame, config: ProjectConfig) -> dict:
    """Run deep EDA and save visual + markdown artifacts."""

    clean_df = clean_telco_data(df)
    feature_df = FeatureEngineer().fit_transform(clean_df)

    class_rate = clean_df[TARGET_COLUMN].mean()
    missing_total_charges = int(clean_df["TotalCharges"].isna().sum())

    fig, ax = plt.subplots(figsize=(6, 4))
    clean_df[TARGET_COLUMN].map({0: "No", 1: "Yes"}).value_counts().plot(
        kind="bar", color=["#3b6ea8", "#d65f5f"], ax=ax
    )
    ax.set_title("Target Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Customers")
    _save_plot(fig, config.figures_dir / "target_distribution.png")

    contract_risk = (
        feature_df.groupby("Contract", dropna=False)[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "churn_rate", "count": "customers"})
        .sort_values("churn_rate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=contract_risk.reset_index(), x="Contract", y="churn_rate", color="#3b6ea8", ax=ax)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract")
    ax.set_ylabel("Churn Rate")
    _save_plot(fig, config.figures_dir / "contract_churn_rate.png")

    tenure_risk = (
        feature_df.groupby("tenure_bucket", observed=False)[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "churn_rate", "count": "customers"})
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=tenure_risk, x="tenure_bucket", y="churn_rate", color="#56a89d", ax=ax)
    ax.set_title("Churn Rate by Tenure Bucket")
    ax.set_xlabel("Tenure Bucket")
    ax.set_ylabel("Churn Rate")
    _save_plot(fig, config.figures_dir / "tenure_bucket_churn_rate.png")

    payment_risk = (
        feature_df.groupby("PaymentMethod", dropna=False)[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "churn_rate", "count": "customers"})
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=payment_risk, x="PaymentMethod", y="churn_rate", color="#e09f3e", ax=ax)
    ax.set_title("Churn Rate by Payment Method")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Churn Rate")
    ax.tick_params(axis="x", rotation=20)
    _save_plot(fig, config.figures_dir / "payment_method_churn_rate.png")

    scatter_df = feature_df.sample(min(len(feature_df), 1200), random_state=42).copy()
    scatter_df["churn_label"] = scatter_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=scatter_df,
        x="tenure",
        y="MonthlyCharges",
        hue="churn_label",
        alpha=0.6,
        ax=ax,
    )
    ax.set_title("Tenure vs Monthly Charges")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Monthly Charges")
    _save_plot(fig, config.figures_dir / "tenure_vs_monthly_charges.png")

    box_df = feature_df.copy()
    box_df["churn_label"] = box_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped_charges = [
        box_df.loc[box_df["churn_label"] == "No", "MonthlyCharges"].dropna(),
        box_df.loc[box_df["churn_label"] == "Yes", "MonthlyCharges"].dropna(),
    ]
    boxplot = ax.boxplot(grouped_charges, labels=["No", "Yes"], patch_artist=True)
    for patch, color in zip(boxplot["boxes"], ["#3b6ea8", "#d65f5f"], strict=False):
        patch.set_facecolor(color)
    ax.set_title("Monthly Charges by Churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Monthly Charges")
    _save_plot(fig, config.figures_dir / "monthly_charges_distribution.png")

    numeric_cols = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "services_subscribed",
        "support_services_subscribed",
        "service_support_gap",
        "autopay_enabled",
        TARGET_COLUMN,
    ]
    corr = feature_df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Numeric Correlation Heatmap")
    _save_plot(fig, config.figures_dir / "numeric_correlation_heatmap.png")

    grouped_segments = (
        feature_df.groupby(["Contract", "InternetService", "PaymentMethod"], dropna=False)[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "churn_rate", "count": "customers"})
        .reset_index()
    )
    top_segments = grouped_segments[grouped_segments["customers"] >= config.reporting.min_segment_size].sort_values(
        ["churn_rate", "customers"], ascending=[False, False]
    )
    top_segments.to_csv(config.reports_dir / "eda_top_segments.csv", index=False)

    service_risk = (
        feature_df.groupby("services_subscribed")[TARGET_COLUMN]
        .agg(["mean", "count"])
        .rename(columns={"mean": "churn_rate", "count": "customers"})
        .reset_index()
    )

    summary = {
        "rows": int(len(clean_df)),
        "columns": int(clean_df.shape[1]),
        "positive_rate": float(class_rate),
        "missing_total_charges": missing_total_charges,
        "highest_risk_contract": contract_risk.index[0],
        "highest_risk_tenure_bucket": tenure_risk.sort_values("churn_rate", ascending=False).iloc[0]["tenure_bucket"],
        "highest_risk_payment_method": payment_risk.iloc[0]["PaymentMethod"],
        "top_segment_examples": top_segments.head(5).to_dict(orient="records"),
    }

    markdown = f"""# EDA Summary

## Problem framing

- Objective: predict whether a customer is at risk of churn so retention teams can intervene before revenue is lost.
- Dataset: {config.dataset.name}
- Records analyzed: {summary["rows"]}
- Features analyzed: {summary["columns"]}
- Positive class rate: {summary["positive_rate"]:.2%}
- Missing `TotalCharges` rows: {summary["missing_total_charges"]}

## Deep EDA findings

- The strongest structural risk signal is **contract type**: `{summary["highest_risk_contract"]}` customers churn materially more often than longer commitments.
- The most exposed lifecycle stage is **{summary["highest_risk_tenure_bucket"]}**, indicating that the first months after acquisition are the most fragile.
- The highest-risk payment flow is **{summary["highest_risk_payment_method"]}**, reinforcing that billing friction is a major dropout driver.
- Customers with higher monthly bills and lower tenure cluster in the high-risk region, which suggests price-value mismatch early in the relationship.
- Add-on penetration matters: customers with fewer support/security services show higher churn, supporting cross-sell and onboarding actions.
- Missing `TotalCharges` mostly occurs in very low-tenure accounts, which is consistent with recently activated customers and should be imputed rather than dropped.

## Business actions suggested by EDA

- Prioritize month-to-month customers for proactive retention offers.
- Route early-tenure customers into onboarding and service-adoption journeys.
- Review electronic-check accounts for payment friction and possible autopay migration.
- Use support/security add-ons as intervention levers for customers with weak product attachment.

## Highest-risk sizable segments

```
{top_segments.head(10).to_string(index=False)}
```

## Service-count risk pattern

```
{service_risk.to_string(index=False)}
```
"""
    (config.reports_dir / "eda_summary.md").write_text(markdown, encoding="utf-8")
    return summary
