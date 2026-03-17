"""End-to-end training pipeline for the risk prediction system."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import optuna
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

from .config import DEFAULT_CONFIG_PATH, ensure_project_directories, load_config
from .data import class_balance, download_dataset, load_raw_dataset, save_dataframe, save_json, split_features_target
from .eda import generate_eda_report
from .explain import explanation_frame, save_global_shap_artifacts, save_local_explanation_plot
from .features import clean_telco_data
from .modeling import (
    build_logistic_bundle,
    build_random_forest_bundle,
    build_xgb_bundle,
    compute_metrics,
    cross_validate_bundle,
    select_decision_threshold,
)


def _build_bundle(
    model_name: str,
    random_state: int,
    threshold: float,
    scale_pos_weight: float,
    xgb_params: dict[str, float] | None = None,
    early_stopping_rounds: int | None = None,
):
    if model_name == "logistic_regression":
        return build_logistic_bundle(random_state=random_state, threshold=threshold)
    if model_name == "random_forest":
        return build_random_forest_bundle(random_state=random_state, threshold=threshold)
    if model_name == "xgboost":
        return build_xgb_bundle(
            random_state=random_state,
            threshold=threshold,
            scale_pos_weight=scale_pos_weight,
            params=xgb_params,
            early_stopping_rounds=early_stopping_rounds,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def tune_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    threshold: float,
    scale_pos_weight: float,
    trials: int,
    cv_folds: int,
    early_stopping_rounds: int,
) -> dict[str, float]:
    """Tune XGBoost hyperparameters with Optuna and stratified ROC-AUC CV."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 250, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }

        bundle_builder = lambda: _build_bundle(
            model_name="xgboost",
            random_state=random_state,
            threshold=threshold,
            scale_pos_weight=scale_pos_weight,
            xgb_params=params,
            early_stopping_rounds=early_stopping_rounds,
        )
        cv_results = cross_validate_bundle(
            bundle_builder=bundle_builder,
            X=X,
            y=y,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        return float(cv_results["roc_auc"].mean())

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_params


def _plot_model_curves(results: dict[str, tuple[pd.Series, list[float]]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, (y_true, y_proba) in results.items():
        RocCurveDisplay.from_predictions(y_true, y_proba, name=model_name, ax=ax)
    ax.set_title("ROC Curves")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, (y_true, y_proba) in results.items():
        PrecisionRecallDisplay.from_predictions(y_true, y_proba, name=model_name, ax=ax)
    ax.set_title("Precision-Recall Curves")
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn risk prediction system.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the project config YAML.")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    ensure_project_directories(config)
    download_dataset(config)

    raw_df = load_raw_dataset(config)
    clean_df = clean_telco_data(raw_df)
    save_dataframe(clean_df, config.processed_data_dir / "cleaned_telco_data.csv")
    generate_eda_report(raw_df, config)

    X, y = split_features_target(clean_df)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=config.training.test_size,
        random_state=config.training.random_state,
        stratify=y,
    )
    X_dev = X_dev.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_dev = y_dev.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev,
        y_dev,
        test_size=config.training.validation_size,
        random_state=config.training.random_state,
        stratify=y_dev,
    )
    X_train = X_train.reset_index(drop=True)
    X_valid = X_valid.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_valid = y_valid.reset_index(drop=True)

    balance_dev = class_balance(y_dev)
    balance_train = class_balance(y_train)
    scale_pos_weight_dev = balance_dev["negative_count"] / max(balance_dev["positive_count"], 1.0)
    scale_pos_weight_train = balance_train["negative_count"] / max(balance_train["positive_count"], 1.0)

    best_xgb_params = tune_xgboost(
        X=X_dev,
        y=y_dev,
        random_state=config.training.random_state,
        threshold=config.training.probability_threshold,
        scale_pos_weight=scale_pos_weight_dev,
        trials=config.training.xgb_tuning_trials,
        cv_folds=config.training.xgb_cv_folds,
        early_stopping_rounds=config.training.early_stopping_rounds,
    )

    model_names = ["logistic_regression", "random_forest", "xgboost"]

    comparison_rows: list[dict] = []
    threshold_rows: list[dict] = []
    curve_inputs: dict[str, tuple[pd.Series, list[float]]] = {}
    evaluation_bundles: dict[str, object] = {}

    for model_name in model_names:
        cv_results = cross_validate_bundle(
            bundle_builder=lambda model_name=model_name: _build_bundle(
                model_name=model_name,
                random_state=config.training.random_state,
                threshold=config.training.probability_threshold,
                scale_pos_weight=scale_pos_weight_dev,
                xgb_params=best_xgb_params if model_name == "xgboost" else None,
                early_stopping_rounds=config.training.early_stopping_rounds if model_name == "xgboost" else None,
            ),
            X=X_dev,
            y=y_dev,
            cv_folds=config.training.cv_folds,
            random_state=config.training.random_state,
        )

        bundle = _build_bundle(
            model_name=model_name,
            random_state=config.training.random_state,
            threshold=config.training.probability_threshold,
            scale_pos_weight=scale_pos_weight_train,
            xgb_params=best_xgb_params if model_name == "xgboost" else None,
            early_stopping_rounds=config.training.early_stopping_rounds if model_name == "xgboost" else None,
        )
        bundle.fit(X_train, y_train, eval_set=(X_valid, y_valid))

        valid_proba = bundle.predict_proba(X_valid)
        threshold, valid_metrics = select_decision_threshold(
            y_valid,
            valid_proba,
            metric=config.training.threshold_metric,
            grid_size=config.training.threshold_grid_size,
        )
        bundle.threshold = threshold

        test_proba = bundle.predict_proba(X_test)
        test_metrics = compute_metrics(y_test, test_proba, threshold=bundle.threshold)

        bundle.training_metrics_ = {
            **{f"cv_{metric}_mean": float(cv_results[metric].mean()) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
            **{f"validation_{metric}": float(valid_metrics[metric]) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
            **{f"test_{metric}": float(test_metrics[metric]) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
            "selected_threshold": float(threshold),
        }
        evaluation_bundles[model_name] = bundle
        curve_inputs[model_name] = (y_test, test_proba)
        threshold_rows.append({"model": model_name, "selected_threshold": float(threshold), **valid_metrics})
        comparison_rows.append(
            {
                "model": model_name,
                **{f"cv_{metric}_mean": float(cv_results[metric].mean()) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
                **{f"cv_{metric}_std": float(cv_results[metric].std()) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
                **{f"validation_{metric}": float(valid_metrics[metric]) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
                **{f"test_{metric}": float(test_metrics[metric]) for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]},
                "selected_threshold": float(threshold),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        ["cv_roc_auc_mean", "cv_average_precision_mean", "cv_f1_mean"],
        ascending=False,
    )
    thresholds_df = pd.DataFrame(threshold_rows).sort_values("model")
    save_dataframe(comparison_df, config.reports_dir / "model_comparison.csv")
    save_json(comparison_df.to_dict(orient="records"), config.reports_dir / "model_comparison.json")
    save_dataframe(thresholds_df, config.reports_dir / "threshold_tuning_summary.csv")

    best_model_name = comparison_df.iloc[0]["model"]
    best_evaluation_bundle = evaluation_bundles[best_model_name]

    production_threshold = float(best_evaluation_bundle.threshold)
    production_xgb_params = dict(best_xgb_params)
    if best_model_name == "xgboost":
        best_iteration = getattr(best_evaluation_bundle.estimator, "best_iteration", None)
        if best_iteration is not None:
            production_xgb_params["n_estimators"] = int(best_iteration) + 1

    production_bundle = _build_bundle(
        model_name=best_model_name,
        random_state=config.training.random_state,
        threshold=production_threshold,
        scale_pos_weight=scale_pos_weight_dev,
        xgb_params=production_xgb_params if best_model_name == "xgboost" else None,
        early_stopping_rounds=None,
    )
    production_bundle.fit(X_dev, y_dev)
    production_bundle.training_metrics_ = best_evaluation_bundle.training_metrics_
    joblib.dump(production_bundle, config.model_dir / "production_model.joblib")

    _plot_model_curves(curve_inputs, config.figures_dir)

    best_test_proba = curve_inputs[best_model_name][1]
    best_test_pred = (best_test_proba >= best_evaluation_bundle.threshold).astype(int)
    cm = confusion_matrix(y_test, best_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Retained", "Churn"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    fig.tight_layout()
    fig.savefig(config.figures_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    shap_df = save_global_shap_artifacts(
        bundle=production_bundle,
        X=X_test,
        output_csv=config.reports_dir / "global_shap_importance.csv",
        output_figure=config.figures_dir / "global_shap_importance.png",
        sample_size=config.training.shap_sample_size,
    )

    test_predictions = X_test.copy()
    test_predictions["actual_churn"] = y_test
    test_predictions["predicted_risk_score"] = best_test_proba
    test_predictions["predicted_label"] = best_test_pred
    test_predictions["risk_band"] = pd.cut(
        test_predictions["predicted_risk_score"],
        bins=[-0.01, 0.35, 0.55, 0.75, 1.0],
        labels=["low", "medium", "high", "critical"],
    )
    test_predictions = test_predictions.sort_values("predicted_risk_score", ascending=False)
    save_dataframe(
        test_predictions.head(config.training.test_prediction_export_rows),
        config.reports_dir / "test_predictions_top_risk.csv",
    )

    example_record = test_predictions.head(1)[X_test.columns].reset_index(drop=True)
    local_explanation_df = explanation_frame(production_bundle, example_record)
    save_dataframe(local_explanation_df, config.reports_dir / "sample_local_explanation.csv")
    save_local_explanation_plot(local_explanation_df, config.figures_dir / "sample_local_explanation.png")

    metadata = {
        "project": config.info.name,
        "use_case": config.info.use_case,
        "dataset_name": config.dataset.name,
        "rows": int(len(clean_df)),
        "columns": int(clean_df.shape[1]),
        "split_summary": {
            "development_rows": int(len(X_dev)),
            "validation_rows": int(len(X_valid)),
            "test_rows": int(len(X_test)),
        },
        "class_balance": balance_dev,
        "best_model": best_model_name,
        "model_selection_basis": "highest cross-validated ROC-AUC on development data",
        "threshold_metric": config.training.threshold_metric,
        "selected_threshold": production_threshold,
        "best_model_metrics": best_evaluation_bundle.training_metrics_,
        "best_xgb_params": best_xgb_params,
        "production_xgb_params": production_xgb_params if best_model_name == "xgboost" else None,
        "top_global_drivers": shap_df.head(10).to_dict(orient="records"),
    }
    save_json(metadata, config.model_dir / "model_metadata.json")
    save_json(metadata, config.reports_dir / "training_summary.json")

    print(f"Training complete. Best model: {best_model_name}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
