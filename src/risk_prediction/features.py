"""Cleaning, feature engineering, and preprocessing transformers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import (
    ALL_MODEL_FEATURES,
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    TARGET_COLUMN,
)


INTERNET_DEPENDENT_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco data into a modeling-friendly frame."""

    cleaned = df.copy()

    for column in cleaned.select_dtypes(include="object").columns:
        cleaned[column] = cleaned[column].astype(str).str.strip()
        cleaned.loc[cleaned[column].isin({"", "nan", "None"}), column] = np.nan

    for column in ("TotalCharges", "MonthlyCharges", "tenure", "SeniorCitizen"):
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    return cleaned


def normalize_service_dependencies(df: pd.DataFrame) -> pd.DataFrame:
    """Fix inconsistent service combinations in raw input records."""

    normalized = df.copy()

    if "PhoneService" in normalized.columns and "MultipleLines" in normalized.columns:
        no_phone_mask = normalized["PhoneService"].fillna("No") == "No"
        normalized.loc[no_phone_mask, "MultipleLines"] = "No phone service"

    if "InternetService" in normalized.columns:
        no_internet_mask = normalized["InternetService"].fillna("No") == "No"
        for column in INTERNET_DEPENDENT_COLUMNS:
            if column in normalized.columns:
                normalized.loc[no_internet_mask, column] = "No internet service"

    return normalized


def normalize_inference_record(record: dict) -> dict:
    """Normalize a single inference payload to match training semantics."""

    frame = pd.DataFrame([record])
    normalized = normalize_service_dependencies(clean_telco_data(frame)).iloc[0].to_dict()

    total_charges = normalized.get("TotalCharges")
    if pd.isna(total_charges):
        monthly = normalized.get("MonthlyCharges", 0.0) or 0.0
        tenure = normalized.get("tenure", 0.0) or 0.0
        normalized["TotalCharges"] = float(monthly) * float(tenure)

    if "SeniorCitizen" in normalized and not pd.isna(normalized["SeniorCitizen"]):
        normalized["SeniorCitizen"] = int(normalized["SeniorCitizen"])
    if "tenure" in normalized and not pd.isna(normalized["tenure"]):
        normalized["tenure"] = int(normalized["tenure"])
    return normalized


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create behavioral and tenure-based features for churn risk modeling."""

    add_on_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    support_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
    ]
    streaming_columns = [
        "StreamingTV",
        "StreamingMovies",
    ]

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = normalize_service_dependencies(clean_telco_data(X))

        for column in BASE_NUMERIC_FEATURES:
            if column not in frame.columns:
                frame[column] = np.nan
        for column in BASE_CATEGORICAL_FEATURES:
            if column not in frame.columns:
                frame[column] = np.nan

        def yes_like(series: pd.Series) -> pd.Series:
            return series.fillna("No").astype(str).eq("Yes").astype(int)

        total_charges_missing = frame["TotalCharges"].isna().astype(int)
        safe_total = frame["TotalCharges"].fillna(frame["MonthlyCharges"] * frame["tenure"].fillna(0))
        safe_tenure = frame["tenure"].fillna(0).clip(lower=0)
        safe_tenure_nonzero = safe_tenure.replace(0, 1)

        services_subscribed = sum(yes_like(frame[column]) for column in self.add_on_columns)
        support_services = sum(yes_like(frame[column]) for column in self.support_columns)
        streaming_services = sum(yes_like(frame[column]) for column in self.streaming_columns)
        automatic_payment = frame["PaymentMethod"].fillna("").astype(str).str.contains("automatic", case=False)

        frame["services_subscribed"] = services_subscribed
        frame["support_services_subscribed"] = support_services
        frame["streaming_services_subscribed"] = streaming_services
        frame["charges_per_month_est"] = np.where(
            safe_tenure > 0,
            safe_total / safe_tenure_nonzero,
            frame["MonthlyCharges"],
        )
        frame["monthly_charge_per_service"] = frame["MonthlyCharges"] / services_subscribed.replace(0, 1)
        frame["contract_term_months"] = frame["Contract"].map(
            {"Month-to-month": 1, "One year": 12, "Two year": 24}
        )
        frame["is_month_to_month"] = (frame["Contract"] == "Month-to-month").astype(int)
        frame["is_electronic_check"] = (frame["PaymentMethod"] == "Electronic check").astype(int)
        frame["autopay_enabled"] = automatic_payment.astype(int)
        frame["is_paperless_and_electronic"] = (
            (frame["PaperlessBilling"] == "Yes") & (frame["PaymentMethod"] == "Electronic check")
        ).astype(int)
        frame["is_new_customer"] = safe_tenure.le(6).astype(int)
        frame["has_fiber_optic"] = (frame["InternetService"] == "Fiber optic").astype(int)
        frame["has_dependents_or_partner"] = (
            (frame["Dependents"] == "Yes") | (frame["Partner"] == "Yes")
        ).astype(int)
        frame["total_charges_missing"] = total_charges_missing
        frame["service_support_gap"] = (services_subscribed - support_services).clip(lower=0)
        frame["tenure_bucket"] = pd.cut(
            frame["tenure"],
            bins=[-1, 6, 12, 24, 48, 72],
            labels=["0-6m", "7-12m", "13-24m", "25-48m", "49m+"],
        ).astype("object")

        for column in ENGINEERED_NUMERIC_FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        for column in ENGINEERED_CATEGORICAL_FEATURES:
            frame[column] = frame[column].fillna("Unknown").astype(str)

        return frame


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to IQR-based bounds to reduce outlier sensitivity."""

    def __init__(self, whisker_width: float = 1.5) -> None:
        self.whisker_width = whisker_width

    def fit(self, X, y=None):  # noqa: ANN001 - sklearn API
        array = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(array, 25, axis=0)
        q3 = np.nanpercentile(array, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - (self.whisker_width * iqr)
        self.upper_bounds_ = q3 + (self.whisker_width * iqr)
        return self

    def transform(self, X):  # noqa: ANN001 - sklearn API
        array = np.asarray(X, dtype=float)
        return np.clip(array, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):  # noqa: ANN001 - sklearn API
        return np.asarray(input_features, dtype=object)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create the preprocessing graph for a given model family."""

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", IQRClipper()),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), MODEL_NUMERIC_FEATURES),
            ("cat", Pipeline(categorical_steps), MODEL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


@dataclass(slots=True)
class PreparedFrame:
    """Convenience container for data after feature engineering."""

    features: pd.DataFrame
    available_features: list[str]


def prepare_feature_frame(df: pd.DataFrame) -> PreparedFrame:
    """Apply cleaning and feature engineering outside of model training."""

    engineered = FeatureEngineer().fit_transform(df)
    return PreparedFrame(
        features=engineered,
        available_features=[feature for feature in ALL_MODEL_FEATURES if feature in engineered.columns],
    )
