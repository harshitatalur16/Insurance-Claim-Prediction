"""
app.py
------
Streamlit web app for Insurance Claim Risk Prediction.

Run: streamlit run app.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Claim Predictor",
    page_icon="🛡️",
    layout="centered",
)

# ─────────────────────────────────────────────────────────────────────────────
# Auto-generate dataset & train model if artefacts are missing
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join("model", "random_forest.pkl")
SCALER_PATH  = os.path.join("model", "scaler.pkl")
ENCODER_PATH = os.path.join("model", "encoders.pkl")

if not all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH]):
    with st.spinner("🔧 First launch: generating data & training model (≈15 sec) …"):
        import generate_dataset   # creates data/insurance_claims.csv
        import train_model        # trains & saves model artefacts
    st.success("✅ Model ready! Refresh the page if needed.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Load artefacts
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    model    = joblib.load(MODEL_PATH)
    scaler   = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODER_PATH)
    return model, scaler, encoders

model, scaler, encoders = load_artefacts()

# ─────────────────────────────────────────────────────────────────────────────
# UI — Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("🛡️ Insurance Claim Risk Predictor")
st.markdown(
    "Fill in the driver & policy details below to find out whether this "
    "policyholder is at **High Risk** or **Low Risk** of filing an insurance claim."
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# UI — Input form
# ─────────────────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "👤 Age",
        min_value=18, max_value=69, value=35, step=1,
        help="Driver's age in years (18–69)."
    )
    gender = st.selectbox(
        "⚧ Gender",
        options=["Male", "Female"],
        help="Driver's gender."
    )
    vehicle_type = st.selectbox(
        "🚗 Vehicle Type",
        options=["Sedan", "SUV", "Truck", "Motorcycle"],
        help="Type of insured vehicle."
    )

with col2:
    driving_score = st.slider(
        "🎯 Driving Score",
        min_value=20, max_value=99, value=70, step=1,
        help="Telematics-based driving score (20 = poor, 99 = excellent)."
    )
    previous_claims = st.number_input(
        "📋 Previous Claims",
        min_value=0, max_value=5, value=0, step=1,
        help="Number of insurance claims filed in the past."
    )
    accident_history = st.number_input(
        "⚠️ Accident History",
        min_value=0, max_value=3, value=0, step=1,
        help="Number of recorded accidents."
    )

policy_type = st.selectbox(
    "📄 Policy Type",
    options=["Basic", "Standard", "Premium"],
    help="Current insurance policy tier."
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────
def predict(age, gender, vehicle_type, driving_score,
            previous_claims, accident_history, policy_type):
    """
    Encodes inputs the same way as training, scales numerics,
    and returns (label, probability_of_claim).
    """
    # --- encode categoricals ---
    gender_enc       = encoders["Gender"].transform([gender])[0]
    vehicle_enc      = encoders["VehicleType"].transform([vehicle_type])[0]
    policy_enc       = encoders["PolicyType"].transform([policy_type])[0]

    # --- build raw feature row (same column order as training) ---
    num_features = np.array([[age, driving_score, previous_claims, accident_history]],
                            dtype=float)
    num_scaled   = scaler.transform(num_features)[0]   # scale numeric cols

    # Column order: Age, Gender, VehicleType, DrivingScore, PreviousClaims, AccidentHistory, PolicyType
    row = np.array([[
        num_scaled[0],    # Age (scaled)
        gender_enc,       # Gender (encoded)
        vehicle_enc,      # VehicleType (encoded)
        num_scaled[1],    # DrivingScore (scaled)
        num_scaled[2],    # PreviousClaims (scaled)
        num_scaled[3],    # AccidentHistory (scaled)
        policy_enc,       # PolicyType (encoded)
    ]])

    prob  = model.predict_proba(row)[0]   # [P(No), P(Yes)]
    label = model.predict(row)[0]         # 0 or 1
    label_str = encoders["Claim"].inverse_transform([label])[0]
    return label_str, prob[1]             # label, P(claim=Yes)


if st.button("🔍 Predict Risk", use_container_width=True, type="primary"):
    label, claim_prob = predict(
        age, gender, vehicle_type, driving_score,
        previous_claims, accident_history, policy_type
    )

    st.divider()

    if label == "Yes":
        st.error("## 🚨 HIGH RISK — Claim Likely")
        st.markdown(
            f"This policyholder has a **{claim_prob*100:.1f}%** estimated probability "
            "of filing a claim. Consider additional underwriting review."
        )
    else:
        st.success("## ✅ LOW RISK — Claim Unlikely")
        st.markdown(
            f"This policyholder has a **{claim_prob*100:.1f}%** estimated probability "
            "of filing a claim. Standard policy terms apply."
        )

    # ── Risk gauge bar ────────────────────────────────────────────────────────
    st.markdown("**Claim Probability Gauge**")
    st.progress(float(claim_prob))

    # ── Summary table ─────────────────────────────────────────────────────────
    with st.expander("📊 Input Summary"):
        summary = pd.DataFrame({
            "Feature":  ["Age", "Gender", "Vehicle Type", "Driving Score",
                         "Previous Claims", "Accident History", "Policy Type"],
            "Value":    [age, gender, vehicle_type, driving_score,
                         previous_claims, accident_history, policy_type],
        })
        st.table(summary)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Random Forest Classifier | "
    "Data: Synthetic (programmatically generated) | "
    "Built with Streamlit 🎈"
)
