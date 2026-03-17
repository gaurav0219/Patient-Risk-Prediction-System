# Patient Risk Prediction System

An end-to-end, production-style machine learning system for identifying high-risk patients or customers and translating model outputs into actionable intervention plans.

This implementation uses the IBM Telco Customer Churn dataset as a realistic public proxy for patient dropout, non-adherence, or member attrition risk. The architecture is designed so the same pipeline can be adapted to real healthcare retention and adherence workflows.

## Repository About

Production-ready patient risk prediction system with an end-to-end ML pipeline, SHAP explainability, FastAPI inference API, and Streamlit dashboard for operational decision support.

Suggested GitHub topics:

- `machine-learning`
- `patient-risk-prediction`
- `healthcare-analytics`
- `xgboost`
- `fastapi`
- `streamlit`
- `shap`
- `predictive-modeling`
- `mlops`
- `data-science`

## Demo Preview

### Dashboard / Explainability

![Global SHAP Importance](docs/assets/global_shap_importance.png)

![Local Risk Explanation](docs/assets/sample_local_explanation.png)

### Model Performance / EDA

![Confusion Matrix](docs/assets/confusion_matrix.png)

![Contract Churn Risk](docs/assets/contract_churn_rate.png)

## 1. Project Architecture

```text
Patient Risk Prediction System/
├── api/
│   └── app.py
├── configs/
│   └── project_config.yaml
├── dashboard/
│   └── app.py
├── data/
│   ├── processed/
│   │   ├── .gitkeep
│   │   └── cleaned_telco_data.csv
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   ├── model_metadata.json
│   └── production_model.joblib
├── notebooks/
│   └── README.md
├── reports/
│   ├── eda_summary.md
│   ├── eda_top_segments.csv
│   ├── global_shap_importance.csv
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   ├── sample_local_explanation.csv
│   ├── test_predictions_top_risk.csv
│   ├── threshold_tuning_summary.csv
│   ├── training_summary.json
│   └── figures/
│       ├── confusion_matrix.png
│       ├── contract_churn_rate.png
│       ├── global_shap_importance.png
│       ├── monthly_charges_distribution.png
│       ├── numeric_correlation_heatmap.png
│       ├── payment_method_churn_rate.png
│       ├── precision_recall_curves.png
│       ├── roc_curves.png
│       ├── sample_local_explanation.png
│       ├── target_distribution.png
│       ├── tenure_bucket_churn_rate.png
│       └── tenure_vs_monthly_charges.png
├── src/
│   └── risk_prediction/
│       ├── business.py
│       ├── config.py
│       ├── data.py
│       ├── eda.py
│       ├── explain.py
│       ├── features.py
│       ├── modeling.py
│       ├── predict.py
│       ├── schema.py
│       └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 2. Problem Understanding

### Business problem

Customer churn and patient dropout both create direct revenue loss, lower lifetime value, worse care continuity, and avoidable acquisition spend. A risk prediction system lets teams intervene earlier, target the right segment, and explain why an account is at risk.

### Target variable

- `Churn = 1`: high-risk customer who left
- `Churn = 0`: retained customer

### Working assumption

Although the public dataset is telecom, the modeling pattern is directly transferable to healthcare non-adherence or patient attrition because the core signal families are similar:

- tenure / recency
- service engagement
- payment friction
- support usage
- plan or contract structure

## 3. Dataset Acquisition

### Dataset selected

- Name: IBM Telco Customer Churn
- Working dataset link: https://raw.githubusercontent.com/SaeidRostami/Customer_Churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv
- Original IBM sample URL used as primary source in config: https://community.watsonanalytics.com/wp-content/uploads/2015/03/WA_Fn-UseC_-Telco-Customer-Churn.csv

### Why this dataset

- Mixed numeric + categorical schema
- Realistic churn business framing
- Class imbalance present
- Missing values present in `TotalCharges`
- Rich enough for explainability, EDA, API inputs, and dashboard interaction

### Dataset features

Identity and demographics:

- `customerID`
- `gender`
- `SeniorCitizen`
- `Partner`
- `Dependents`

Relationship and billing:

- `tenure`
- `Contract`
- `PaperlessBilling`
- `PaymentMethod`
- `MonthlyCharges`
- `TotalCharges`

Core services:

- `PhoneService`
- `MultipleLines`
- `InternetService`

Support and value-add services:

- `OnlineSecurity`
- `OnlineBackup`
- `DeviceProtection`
- `TechSupport`
- `StreamingTV`
- `StreamingMovies`

Target:

- `Churn`

## 4. Data Preprocessing

The training pipeline performs the following:

- Missing values:
  - Converts blank `TotalCharges` to `NaN`
  - Median imputation for numeric features
  - Most-frequent imputation for categorical features
- Outlier handling:
  - IQR-based clipping on numeric columns through a custom `IQRClipper`
- Encoding:
  - One-hot encoding with `handle_unknown="ignore"`
- Scaling:
  - Standard scaling for logistic regression
  - No scaling for tree-based models
- Class imbalance:
  - `class_weight="balanced"` for logistic regression
  - `class_weight="balanced_subsample"` for random forest
  - `scale_pos_weight` for XGBoost

## 5. Deep EDA Highlights

EDA artifacts are saved under `reports/` and `reports/figures/`.

Key findings from the generated analysis:

- Month-to-month customers are the highest-risk structural segment.
- Early-tenure customers are materially more likely to churn.
- Higher monthly charges combined with short tenure form a high-risk cluster.
- Lower support/security adoption is associated with elevated churn.
- Electronic-check and paperless-heavy cohorts show more billing-friction risk.

Generated outputs:

- `reports/eda_summary.md`
- `reports/eda_top_segments.csv`
- `reports/figures/contract_churn_rate.png`
- `reports/figures/payment_method_churn_rate.png`
- `reports/figures/tenure_bucket_churn_rate.png`
- `reports/figures/monthly_charges_distribution.png`
- `reports/figures/tenure_vs_monthly_charges.png`
- `reports/figures/numeric_correlation_heatmap.png`

## 6. Feature Engineering

The model adds behavioral and lifecycle features:

- `services_subscribed`: total subscribed services
- `support_services_subscribed`: support/security attachment depth
- `streaming_services_subscribed`: entertainment engagement
- `charges_per_month_est`: normalized lifetime spend intensity
- `is_month_to_month`: direct churn-structure flag
- `is_electronic_check`: payment-friction proxy
- `is_paperless_and_electronic`: combined billing-friction signal
- `is_new_customer`: early lifecycle fragility flag
- `has_fiber_optic`: premium/high-cost service flag
- `has_dependents_or_partner`: household stickiness proxy
- `tenure_bucket`: lifecycle segmentation feature

## 7. Model Building

Trained models:

- Logistic Regression baseline
- Random Forest
- XGBoost with Optuna tuning

### Best tuned XGBoost parameters

```json
{
  "n_estimators": 648,
  "learning_rate": 0.037448375016379015,
  "max_depth": 3,
  "min_child_weight": 4,
  "subsample": 0.9996545854634105,
  "colsample_bytree": 0.8056239626685042,
  "gamma": 2.376805748453739,
  "reg_alpha": 4.780854638344632,
  "reg_lambda": 1.4865802481980916
}
```

## 8. Model Evaluation

Final measured performance on the held-out test set after a clean development / validation / test workflow:

| Model | ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.8457 | 0.5896 | 0.6684 | 0.6266 |
| Logistic Regression | 0.8452 | 0.5648 | 0.6872 | 0.6200 |
| Random Forest | 0.8345 | 0.5530 | 0.6551 | 0.5998 |

Cross-validation means:

- XGBoost ROC-AUC: `0.8499`
- Logistic Regression ROC-AUC: `0.8464`
- Random Forest ROC-AUC: `0.8415`

Saved evaluation artifacts:

- `reports/model_comparison.csv`
- `reports/model_comparison.json`
- `reports/threshold_tuning_summary.csv`
- `reports/figures/roc_curves.png`
- `reports/figures/precision_recall_curves.png`
- `reports/figures/confusion_matrix.png`

## 9. Explainability Layer

SHAP is used to explain the XGBoost production model.

Top global risk drivers observed in this trained run:

1. `contract_term_months`
2. `tenure`
3. `OnlineSecurity`
4. `has_fiber_optic`
5. `TechSupport`
6. `is_electronic_check`
7. `charges_per_month_est`
8. `is_month_to_month`

Saved explainability outputs:

- `reports/global_shap_importance.csv`
- `reports/figures/global_shap_importance.png`
- `reports/sample_local_explanation.csv`
- `reports/figures/sample_local_explanation.png`

## 10. Business Insights Layer

The prediction service converts raw scores into:

- `risk_score`
- `risk_band`: low / medium / high / critical
- `top_drivers`: feature-level reasons
- `recommended_actions`: next-best interventions

Example actions automatically generated from model drivers:

- Offer a contract upgrade or loyalty incentive
- Trigger early-tenure onboarding outreach
- Review pricing or bundle fit
- Encourage autopay migration
- Push support/security add-ons for stickier engagement

## 11. Model Saving and Loading

Artifacts:

- Serialized model bundle: `models/production_model.joblib`
- Training metadata: `models/model_metadata.json`

Runtime loader:

- `src/risk_prediction/predict.py`

## 12. API Development

Framework:

- FastAPI

Entry point:

- `api/app.py`

Endpoints:

- `GET /health`
- `POST /predict`

Example run:

```bash
py -m uvicorn api.app:app --reload
```

Example request body:

```json
{
  "customerID": "TEST-1002",
  "gender": "Male",
  "SeniorCitizen": 1,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "Yes",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 99.5,
  "TotalCharges": 199.0
}
```

## 13. Dashboard

Framework:

- Streamlit

Entry point:

- `dashboard/app.py`

Features:

- Raw profile input form
- Risk score display
- Risk band display
- Top drivers display
- Recommended intervention display

Run:

```bash
py -m streamlit run dashboard/app.py
```

## 14. Setup Instructions

Install dependencies:

```bash
py -m pip install -r requirements.txt
```

Train the system:

```bash
py -m src.risk_prediction.train
```

Start the API:

```bash
py -m uvicorn api.app:app --reload
```

Start the dashboard:

```bash
py -m streamlit run dashboard/app.py
```

## 15. Deployment Options

### Render

- Create a web service for FastAPI
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn api.app:app --host 0.0.0.0 --port $PORT`

### Railway

- Deploy the same FastAPI service with the same start command
- Add a separate Streamlit service if a public dashboard is needed

### AWS

- Package FastAPI into a Docker container
- Deploy to ECS/Fargate or App Runner
- Store `production_model.joblib` in the image or in S3 for startup download

## 16. External Sources Used

Dataset:

- IBM sample file: https://community.watsonanalytics.com/wp-content/uploads/2015/03/WA_Fn-UseC_-Telco-Customer-Churn.csv
- Public mirror used in this run: https://raw.githubusercontent.com/SaeidRostami/Customer_Churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv

Technical references:

- Scikit-learn `ColumnTransformer`: https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
- Scikit-learn `OneHotEncoder`: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- Scikit-learn `SimpleImputer`: https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
- Scikit-learn `LogisticRegression`: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
- Scikit-learn `RandomForestClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- XGBoost parameters: https://xgboost.readthedocs.io/en/stable/parameter.html
- SHAP `TreeExplainer`: https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html
- Optuna documentation: https://optuna.readthedocs.io/

Research references:

- XGBoost paper: https://arxiv.org/abs/1603.02754
- Why tree-based models still excel on tabular data: https://arxiv.org/abs/2207.08815

## 17. End-to-End Verification Completed

Verified in this workspace:

- Dataset downloaded successfully
- Training pipeline executed successfully
- EDA and reporting artifacts generated successfully
- Model serialized successfully
- Single-record inference executed successfully
- FastAPI `/health` and `/predict` tested successfully
- Streamlit app booted successfully in headless mode
