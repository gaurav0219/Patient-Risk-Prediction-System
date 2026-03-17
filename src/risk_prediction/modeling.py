"""Model bundle definitions and training helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import FeatureEngineer, build_preprocessor


@dataclass
class RiskModelBundle:
    """Serializable trained model bundle with preprocessing and metadata."""

    model_name: str
    estimator: object
    scale_numeric: bool
    threshold: float = 0.5
    feature_engineer: FeatureEngineer = field(default_factory=FeatureEngineer)
    preprocessor: ColumnTransformer | None = None
    feature_names_: list[str] = field(default_factory=list)
    training_metrics_: dict[str, float] = field(default_factory=dict)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> "RiskModelBundle":
        """Fit feature engineering, preprocessing, and estimator."""

        self.preprocessor = build_preprocessor(scale_numeric=self.scale_numeric)

        X_train = self.feature_engineer.fit_transform(X)
        X_train_processed = self.preprocessor.fit_transform(X_train)

        fit_kwargs = {}
        if eval_set is not None and isinstance(self.estimator, XGBClassifier):
            X_eval_raw, y_eval = eval_set
            X_eval = self.feature_engineer.transform(X_eval_raw)
            X_eval_processed = self.preprocessor.transform(X_eval)
            fit_kwargs = {
                "eval_set": [(X_eval_processed, y_eval)],
                "verbose": False,
            }

        self.estimator.fit(X_train_processed, y, **fit_kwargs)
        self.feature_names_ = list(self.preprocessor.get_feature_names_out())
        return self

    def transform(self, X: pd.DataFrame):
        """Transform raw records into the estimator feature matrix."""

        if self.preprocessor is None:
            raise RuntimeError("Bundle must be fitted before calling transform().")
        engineered = self.feature_engineer.transform(X)
        matrix = self.preprocessor.transform(engineered)
        return matrix.toarray() if sparse.issparse(matrix) else matrix

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict positive-class probabilities."""

        matrix = self.transform(X)
        return self.estimator.predict_proba(matrix)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary churn labels using the configured threshold."""

        probabilities = self.predict_proba(X)
        return (probabilities >= self.threshold).astype(int)


def compute_metrics(y_true: pd.Series, y_proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Compute standard binary classification metrics."""

    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def select_decision_threshold(
    y_true: pd.Series,
    y_proba: np.ndarray,
    metric: str = "f1",
    grid_size: int = 301,
) -> tuple[float, dict[str, float]]:
    """Tune the probability threshold on validation data only."""

    candidates = np.unique(
        np.clip(
            np.concatenate(
                [
                    np.linspace(0.05, 0.95, grid_size),
                    np.asarray(y_proba, dtype=float),
                ]
            ),
            0.01,
            0.99,
        )
    )
    best_threshold = 0.5
    best_metrics = compute_metrics(y_true, y_proba, threshold=best_threshold)
    best_score = best_metrics[metric]

    for threshold in candidates:
        metrics = compute_metrics(y_true, y_proba, threshold=float(threshold))
        score = metrics[metric]
        if (score > best_score) or (
            np.isclose(score, best_score) and metrics["recall"] > best_metrics["recall"]
        ):
            best_threshold = float(threshold)
            best_metrics = metrics
            best_score = score

    return best_threshold, best_metrics


def build_logistic_bundle(random_state: int, threshold: float) -> RiskModelBundle:
    """Build the logistic regression baseline."""

    estimator = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
    )
    return RiskModelBundle("logistic_regression", estimator, scale_numeric=True, threshold=threshold)


def build_random_forest_bundle(random_state: int, threshold: float) -> RiskModelBundle:
    """Build the random forest benchmark."""

    estimator = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    return RiskModelBundle("random_forest", estimator, scale_numeric=False, threshold=threshold)


def build_xgb_bundle(
    random_state: int,
    threshold: float,
    scale_pos_weight: float,
    params: dict[str, float] | None = None,
    early_stopping_rounds: int | None = None,
) -> RiskModelBundle:
    """Build the boosted-tree production model."""

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "n_estimators": 450,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 3,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "scale_pos_weight": scale_pos_weight,
        "tree_method": "hist",
        "random_state": random_state,
        "n_jobs": -1,
    }
    if early_stopping_rounds is not None:
        xgb_params["early_stopping_rounds"] = early_stopping_rounds
    if params:
        xgb_params.update(params)
    estimator = XGBClassifier(**xgb_params)
    return RiskModelBundle("xgboost", estimator, scale_numeric=False, threshold=threshold)


def cross_validate_bundle(
    bundle_builder: Callable[[], RiskModelBundle],
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int,
    random_state: int,
) -> pd.DataFrame:
    """Run manual cross-validation so every fold mirrors the production fit path."""

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    rows: list[dict[str, float]] = []

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx].reset_index(drop=True)
        X_valid = X.iloc[valid_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_valid = y.iloc[valid_idx].reset_index(drop=True)

        bundle = bundle_builder()
        bundle.fit(X_train, y_train, eval_set=(X_valid, y_valid))
        metrics = compute_metrics(y_valid, bundle.predict_proba(X_valid), bundle.threshold)
        rows.append({"fold": fold, **metrics})

    return pd.DataFrame(rows)
