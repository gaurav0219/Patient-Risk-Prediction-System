"""FastAPI service for churn risk prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.risk_prediction.predict import load_bundle, load_metadata, predict_customer_record


class DriverResponse(BaseModel):
    feature: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    model_name: str
    risk_score: float
    risk_band: str
    prediction: int
    prediction_label: str
    decision_threshold: float
    top_drivers: list[DriverResponse]
    recommended_actions: list[str]
    normalized_input: dict


class CustomerInput(BaseModel):
    customerID: str = Field(default="NEW-0001")
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=12, ge=0, le=72)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "No"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=79.9, ge=0)
    TotalCharges: float | None = Field(default=950.0, ge=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    app.state.metadata = load_metadata()
    yield


app = FastAPI(
    title="Risk Prediction API",
    version="2.0.0",
    description="Production-style API for customer/patient risk scoring and explanation.",
    lifespan=lifespan,
)


def _bundle(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded.")
    return bundle


@app.get("/health")
def health(request: Request) -> dict:
    metadata = getattr(request.app.state, "metadata", {})
    return {
        "status": "ok",
        "model_name": request.app.state.bundle.model_name,
        "best_model": metadata.get("best_model"),
    }


@app.get("/metadata")
def metadata(request: Request) -> dict:
    return dict(request.app.state.metadata)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerInput, request: Request) -> PredictionResponse:
    result = predict_customer_record(_bundle(request), payload.model_dump())
    return PredictionResponse(**result)
