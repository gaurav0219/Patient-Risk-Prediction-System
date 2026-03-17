"""Streamlit dashboard for churn risk scoring."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.risk_prediction.config import load_config
from src.risk_prediction.predict import load_bundle, load_metadata, predict_customer_record


st.set_page_config(page_title="Risk Prediction Dashboard", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_metadata():
    return load_metadata()


@st.cache_data
def get_csv(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    return pd.read_csv(file_path)


config = load_config()
bundle = get_bundle()
metadata = get_metadata()
comparison_df = get_csv(str(config.reports_dir / "model_comparison.csv"))
global_shap_df = get_csv(str(config.reports_dir / "global_shap_importance.csv"))
top_segments_df = get_csv(str(config.reports_dir / "eda_top_segments.csv"))
sample_predictions_df = get_csv(str(config.reports_dir / "test_predictions_top_risk.csv"))

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #f7f6f2 0%, #ffffff 35%);
    }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #143642 0%, #1e5f74 48%, #f3b562 100%);
        color: white;
        margin-bottom: 1rem;
    }
    .risk-card {
        padding: 1rem 1.2rem;
        border-radius: 16px;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
        <h1 style="margin:0;">Patient Risk Prediction System</h1>
        <p style="margin:0.5rem 0 0 0;">
            Production dashboard for proactive churn or dropout risk management.
            Current production model: <b>{metadata.get("best_model", bundle.model_name)}</b>
            with cross-validated ROC-AUC <b>{metadata.get("best_model_metrics", {}).get("cv_roc_auc_mean", 0):.3f}</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Profile Input")
    with st.form("scoring_form"):
        customer_id = st.text_input("Customer ID", value="NEW-0001")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], index=0)
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.slider("Monthly Charges", 0.0, 150.0, 79.9)
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=float(max(tenure, 1) * monthly_charges),
        )
        score_button = st.form_submit_button("Score Risk", type="primary")


payload = {
    "customerID": customer_id,
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

if score_button or "last_result" not in st.session_state:
    st.session_state["last_result"] = predict_customer_record(bundle, payload, top_n=8)

result = st.session_state["last_result"]
driver_df = pd.DataFrame(result["driver_table"])

band_colors = {
    "critical": "#b00020",
    "high": "#d65f5f",
    "medium": "#e09f3e",
    "low": "#2a9d8f",
}
risk_color = band_colors.get(result["risk_band"], "#3b6ea8")

tab_score, tab_explain, tab_eda, tab_perf, tab_business = st.tabs(
    ["Risk Scoring", "Explainability", "EDA", "Model Performance", "Business Insights"]
)

with tab_score:
    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown(
            f"""
            <div class="risk-card" style="background:{risk_color};">
                <h2 style="margin:0;">{result["prediction_label"]}</h2>
                <p style="margin:0.3rem 0 0 0; font-size:1.05rem;">
                    Risk score: <b>{result["risk_score"]:.1%}</b><br>
                    Risk band: <b>{result["risk_band"].title()}</b><br>
                    Decision threshold: <b>{result["decision_threshold"]:.2f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Recommended Actions")
        for action in result["recommended_actions"]:
            st.write(f"- {action}")

    with right:
        st.markdown("### Top Local Risk Drivers")
        if not driver_df.empty:
            local_chart = (
                alt.Chart(driver_df.head(8))
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    x=alt.X("contribution:Q", title="SHAP contribution"),
                    y=alt.Y("source_feature:N", sort="-x", title="Feature"),
                    color=alt.condition(
                        alt.datum.contribution > 0,
                        alt.value("#d65f5f"),
                        alt.value("#3b6ea8"),
                    ),
                    tooltip=["source_feature", "contribution", "direction"],
                )
                .properties(height=320)
            )
            st.altair_chart(local_chart, use_container_width=True)
        else:
            st.info("No local explanation available.")

with tab_explain:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Global SHAP Importance")
        shap_chart = (
            alt.Chart(global_shap_df.head(12))
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#1f77b4")
            .encode(
                x=alt.X("mean_abs_shap:Q", title="Mean |SHAP|"),
                y=alt.Y("source_feature:N", sort="-x", title="Feature"),
                tooltip=["source_feature", "mean_abs_shap"],
            )
            .properties(height=360)
        )
        st.altair_chart(shap_chart, use_container_width=True)
    with col2:
        st.markdown("### Example Local Explanation")
        sample_local_path = config.figures_dir / "sample_local_explanation.png"
        if sample_local_path.exists():
            st.image(str(sample_local_path), use_container_width=True)
        else:
            st.info("Sample local explanation artifact not found yet.")

    st.markdown("### Current Profile Explanation Table")
    if not driver_df.empty:
        display_df = driver_df.rename(
            columns={"source_feature": "feature", "contribution": "impact"}
        )[["feature", "impact", "direction"]]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

with tab_eda:
    st.markdown("### Churn EDA Snapshot")
    figures = [
        ("Target Distribution", config.figures_dir / "target_distribution.png"),
        ("Contract Churn Rate", config.figures_dir / "contract_churn_rate.png"),
        ("Payment Method Churn Rate", config.figures_dir / "payment_method_churn_rate.png"),
        ("Tenure Bucket Churn Rate", config.figures_dir / "tenure_bucket_churn_rate.png"),
        ("Monthly Charges Distribution", config.figures_dir / "monthly_charges_distribution.png"),
        ("Correlation Heatmap", config.figures_dir / "numeric_correlation_heatmap.png"),
    ]
    top_row = st.columns(3)
    bottom_row = st.columns(3)
    for (title, image_path), target_col in zip(figures[:3], top_row, strict=False):
        with target_col:
            st.markdown(f"**{title}**")
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
    for (title, image_path), target_col in zip(figures[3:], bottom_row, strict=False):
        with target_col:
            st.markdown(f"**{title}**")
            if image_path.exists():
                st.image(str(image_path), use_container_width=True)

    scatter_path = config.figures_dir / "tenure_vs_monthly_charges.png"
    st.markdown("### Tenure vs Monthly Charges")
    if scatter_path.exists():
        st.image(str(scatter_path), use_container_width=True)

with tab_perf:
    metric_cols = st.columns(4)
    best_metrics = metadata.get("best_model_metrics", {})
    metric_cols[0].metric("ROC-AUC", f"{best_metrics.get('test_roc_auc', 0):.3f}")
    metric_cols[1].metric("Precision", f"{best_metrics.get('test_precision', 0):.3f}")
    metric_cols[2].metric("Recall", f"{best_metrics.get('test_recall', 0):.3f}")
    metric_cols[3].metric("F1", f"{best_metrics.get('test_f1', 0):.3f}")

    st.markdown("### Model Comparison")
    if not comparison_df.empty:
        display_cols = [
            "model",
            "cv_roc_auc_mean",
            "validation_f1",
            "test_roc_auc",
            "test_precision",
            "test_recall",
            "test_f1",
            "selected_threshold",
        ]
        st.dataframe(comparison_df[display_cols], use_container_width=True, hide_index=True)

    perf_col1, perf_col2 = st.columns(2)
    with perf_col1:
        roc_path = config.figures_dir / "roc_curves.png"
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
    with perf_col2:
        cm_path = config.figures_dir / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)

    pr_path = config.figures_dir / "precision_recall_curves.png"
    if pr_path.exists():
        st.image(str(pr_path), use_container_width=True)

with tab_business:
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Top Global Risk Drivers")
        if not global_shap_df.empty:
            st.dataframe(global_shap_df.head(10), use_container_width=True, hide_index=True)
    with right:
        st.markdown("### Highest-Risk Segments")
        if not top_segments_df.empty:
            st.dataframe(top_segments_df.head(10), use_container_width=True, hide_index=True)

    st.markdown("### Highest-Risk Example Accounts")
    if not sample_predictions_df.empty:
        subset_cols = ["customerID", "predicted_risk_score", "risk_band", "actual_churn"]
        st.dataframe(sample_predictions_df[subset_cols].head(15), use_container_width=True, hide_index=True)
