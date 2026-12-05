
import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import os

# =====================================================
# AGS 247 — TACTICAL FLEET READINESS & DEMAND FORECAST
# =====================================================

st.set_page_config(
    page_title="AEGIS 360 - Tactical Fleet Intelligence",
    page_icon="🛡️",
    layout="wide"
)

# Theme Settings
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #f4f6f9;
}
[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #263a55;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ AEGIS 360 / AGS 247")
st.subheader("Military Logistics & Tactical Predictive Engine")
st.caption("Decision-Support Interface | Powered by Saved Model Pipelines")

MODEL_FILE = "AGS_247_models.joblib"
METADATA_FILE = "AGS_247_metadata.json"

# -----------------------------------------------------
# Load Assets Safely
# -----------------------------------------------------
@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_metadata():
    with open(METADATA_FILE, "r") as file:
        return json.load(file)

if not os.path.exists(MODEL_FILE) or not os.path.exists(METADATA_FILE):
    st.error("⚠️ Required files (AGS_247_models.joblib or AGS_247_metadata.json) are missing from the workspace root.")
    st.info("Please run the model training or export cells in your notebook to generate them first.")
    st.stop()

try:
    bundle = load_model_bundle()
    metadata = load_metadata()

    classifier = bundle["readiness_classifier"]
    regressor = bundle["spare_demand_regressor"]

    classifier_features = metadata["classifier_features"]
    regressor_features = metadata["regressor_features"]
except Exception as error:
    st.error(f"❌ Model loading failed: {error}")
    st.stop()

# -----------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------
page = st.sidebar.radio(
    "NAVIGATION PANEL",
    [
        "Operational Dashboard",
        "Manual Prediction",
        "Batch Analysis",
        "Model Performance Profiles",
        "About & Disclosures"
    ]
)

st.sidebar.divider()
st.sidebar.success("✅ Active Model Bundle Loaded Successfully")

# -----------------------------------------------------
# Tab 1: Dashboard Overview
# -----------------------------------------------------
if page == "Operational Dashboard":
    st.header("Fleet Intelligence Overview")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Classification Model", "XGBoost (Binary Target)")
    col2.metric("Regression Model", "Lasso (30-Day Demand)")
    col3.metric("Primary Target Fields", "Readiness Risk / Part Demand")
    
    st.divider()
    st.markdown("### Engine Capabilities")
    left, right = st.columns(2)
    
    with left:
        st.markdown("""
        #### 🚦 Tactical Readiness Risk Alerts
        - Predicts next-day operational readiness categories (Nominal vs. At-Risk).
        - Computes dynamic safety alert classifications to help dispatch maintenance teams.
        """)
    with right:
        st.markdown("""
        #### 📦 Part Inventory Forecasting
        - Estimates continuous spare part consumptions over a 30-day time boundary.
        - Enhances supply chain confidence by matching historical usage logs with procurement targets.
        """)
        
    st.warning("🛑 Disclaimer: This application acts as a decision support prototype utilizing academic synthetic data.")

# -----------------------------------------------------
# Tab 2: Manual Interactive Inference
# -----------------------------------------------------
elif page == "Manual Prediction":
    st.header("Manual Parameter Projections")
    st.write("Adjust parameters below to inspect the predicted risk class and 30-day demand.")
    
    with st.form("manual_inference_form"):
        st.markdown("#### Primary Telemetry Variables")
        col1, col2 = st.columns(2)
        
        with col1:
            holding_size = st.number_input("Holding Size", value=100.0, step=5.0)
            opening_holding = st.number_input("Opening Holding", value=80.0, step=5.0)
            issues_demand = st.number_input("Issues Demand", value=15.0, step=1.0)
            downtime_hours = st.number_input("Downtime Hours", value=5.0, step=0.5)
        with col2:
            closing_holding = st.number_input("Closing Holding", value=75.0, step=5.0)
            condition_score = st.number_input("Condition Score (60-100)", value=85.0, step=1.0)
            utilization_pct = st.slider("Utilization Pct", 0.0, 1.0, 0.75, 0.05)
            failure_count = st.number_input("Failure Count", value=0.0, step=1.0)

        submitted = st.form_submit_button("Run Predictive Pipelines", use_container_width=True)
        
    if submitted:
        # Construct standard row with zeros for unmapped parameters to respect model signature
        raw_inputs = {feat: 0.0 for feat in classifier_features}
        raw_inputs.update({
            'Holding_Size': holding_size,
            'Opening_Holding': opening_holding,
            'Issues_Demand': issues_demand,
            'Downtime_Hours': downtime_hours,
            'Closing_Holding': closing_holding,
            'Condition_Score': condition_score,
            'Utilization_Pct': utilization_pct,
            'Failure_Count': failure_count
        })
        
        input_df = pd.DataFrame([raw_inputs])
        
        try:
            # Classification
            risk_pred = classifier.predict(input_df[classifier_features])[0]
            risk_prob = classifier.predict_proba(input_df[classifier_features])[0][1] if hasattr(classifier, "predict_proba") else 0.5
            
            # Regression
            demand_pred = regressor.predict(input_df[regressor_features])[0]
            
            st.divider()
            st.markdown("### Analytical Outputs")
            
            out_col1, out_col2 = st.columns(2)
            with out_col1:
                if risk_pred == 1:
                    st.error(f"🚨 ALERT: High Risk Detected (Confidence: {risk_prob:.2%})")
                else:
                    st.success(f"✅ Operational State Clear (Confidence: {1-risk_prob:.2%})")
            with out_col2:
                st.metric("Forecasted 30-Day Part Demand", f"{max(0.0, float(demand_pred)):.2f} Units")
                
        except Exception as err:
            st.error(f"Inference Error: {err}")

# -----------------------------------------------------
# Tab 3: Batch Analysis
# -----------------------------------------------------
elif page == "Batch Analysis":
    st.header("Batch Data Prediction")
    st.write("Upload a CSV file containing identical feature columns to run bulk inference.")
    
    uploaded_file = st.file_uploader("Choose CSV File", type=["csv"])
    if uploaded_file:
        try:
            data = pd.read_csv(uploaded_file)
            st.write("**Data Preview:**")
            st.dataframe(data.head(5))
            
            missing_cls = [col for col in classifier_features if col not in data.columns]
            missing_reg = [col for col in regressor_features if col not in data.columns]
            
            if missing_cls or missing_reg:
                st.error("⚠️ Some required features are missing from the uploaded spreadsheet.")
                st.json({"missing_classifier_features": missing_cls, "missing_regressor_features": missing_reg})
            else:
                results_df = data.copy()
                results_df["Readiness_Risk_Prediction"] = classifier.predict(data[classifier_features])
                results_df["Spare_Demand_Forecast_30D"] = regressor.predict(data[regressor_features])
                
                st.success("🎯 Batch Inference Completed Successfully!")
                st.dataframe(results_df, use_container_width=True)
                
                csv_out = results_df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Predictions Spreadsheet", data=csv_out, file_name="AEGIS360_Batch_Predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Failed to process upload: {e}")

# -----------------------------------------------------
# Tab 4: Performance Profile View
# -----------------------------------------------------
elif page == "Model Performance Profiles":
    st.header("Performance Profiles")
    st.markdown("These metrics represent validated scores extracted directly from model comparison logs:")
    
    col_c, col_r = st.columns(2)
    with col_c:
        st.markdown("#### Classification Metrics")
        st.json(metadata['metrics']['classification'])
    with col_r:
        st.markdown("#### Regression Metrics")
        st.json(metadata['metrics']['regression'])

# -----------------------------------------------------
# Tab 5: About & Disclosures
# -----------------------------------------------------
elif page == "About & Disclosures":
    st.header("System Configuration Details")
    st.write(metadata["project_description"])
    st.info(metadata["dataset_disclosure"])
    st.markdown("#### Current Software Stack Versions")
    st.json(metadata["software_versions"])

# Footer
st.divider()
st.caption("AEGIS 360 System Framework. Developed for Predictive Maintenance Operations.")
