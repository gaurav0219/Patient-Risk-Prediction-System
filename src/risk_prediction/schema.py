"""Project-wide schema definitions."""

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

BASE_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

BASE_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ENGINEERED_NUMERIC_FEATURES = [
    "services_subscribed",
    "support_services_subscribed",
    "streaming_services_subscribed",
    "charges_per_month_est",
    "monthly_charge_per_service",
    "contract_term_months",
    "is_month_to_month",
    "is_electronic_check",
    "autopay_enabled",
    "is_paperless_and_electronic",
    "is_new_customer",
    "has_fiber_optic",
    "has_dependents_or_partner",
    "total_charges_missing",
    "service_support_gap",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "tenure_bucket",
]

RAW_FEATURES = [ID_COLUMN, *BASE_NUMERIC_FEATURES, *BASE_CATEGORICAL_FEATURES]
MODEL_NUMERIC_FEATURES = [*BASE_NUMERIC_FEATURES, *ENGINEERED_NUMERIC_FEATURES]
MODEL_CATEGORICAL_FEATURES = [*BASE_CATEGORICAL_FEATURES, *ENGINEERED_CATEGORICAL_FEATURES]
ALL_MODEL_FEATURES = [*MODEL_NUMERIC_FEATURES, *MODEL_CATEGORICAL_FEATURES]
