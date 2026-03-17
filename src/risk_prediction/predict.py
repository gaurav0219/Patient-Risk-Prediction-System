"""Inference helpers shared by API and dashboard layers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .business import recommended_actions, risk_band
from .config import load_config
from .explain import explain_single_prediction, explanation_frame
from .features import normalize_inference_record
from .modeling import RiskModelBundle


@lru_cache(maxsize=1)
def load_bundle(model_path: Path | None = None) -> RiskModelBundle:
    """Load the serialized production bundle."""

    config = load_config()
    path = model_path or (config.model_dir / "production_model.joblib")
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_metadata(metadata_path: Path | None = None) -> dict:
    """Load saved model metadata for dashboard and API display."""

    config = load_config()
    path = metadata_path or (config.model_dir / "model_metadata.json")
    return json.loads(path.read_text(encoding="utf-8"))


def predict_customer_record(bundle: RiskModelBundle, record: dict, top_n: int = 5) -> dict:
    """Predict risk for a single raw record and attach explanations."""

    normalized_record = normalize_inference_record(record)
    frame = pd.DataFrame([normalized_record])
    probability = float(bundle.predict_proba(frame)[0])
    predicted_label = int(probability >= bundle.threshold)
    drivers = explain_single_prediction(bundle, frame, top_n=top_n)
    driver_frame = explanation_frame(bundle, frame).head(top_n)
    return {
        "model_name": bundle.model_name,
        "risk_score": probability,
        "risk_band": risk_band(probability),
        "prediction": predicted_label,
        "prediction_label": "High Risk" if predicted_label == 1 else "Low Risk",
        "decision_threshold": bundle.threshold,
        "top_drivers": drivers,
        "driver_table": driver_frame.to_dict(orient="records"),
        "recommended_actions": recommended_actions(drivers),
        "normalized_input": normalized_record,
    }
