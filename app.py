import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="PV Manual Input Dashboard", layout="wide")
st.title("☀️ PV Manual Input & ML Prediction Dashboard")
st.caption("Set current system values + ML features manually for next-hour prediction")

# -----------------------------
# Load ML models
# -----------------------------
@st.cache_resource
def load_models():
    pr_model = joblib.load("model_pr.pkl")
    power_model = joblib.load("model_power.pkl")
    return pr_model, power_model

model_PR, model_P = load_models()

# -----------------------------
# SIDEBAR: CURRENT SYSTEM INPUTS
# -----------------------------
st.sidebar.header("📡 Current System Inputs")
temperature = st.sidebar.slider("Ambient Temperature (°C)", -20, 60, 25)
irradiance = st.sidebar.slider("Irradiance (W/m²)", 0, 1200, 500)
soiling = st.sidebar.slider("Soiling Level (%)", 0, 50, 10)
wind_speed = st.sidebar.slider("Wind Speed (m/s)", 0.0, 10.0, 2.0)

# -----------------------------
# SIDEBAR: ML FEATURES FOR FUTURE PREDICTION
# -----------------------------
st.sidebar.header("🔮 Features for Next-Hour ML Prediction")
hour = st.sidebar.slider("Hour of Day", 0, 23, 14)
day_of_year = st.sidebar.slider("Day of Year", 1, 365, 180)
is_daylight = st.sidebar.toggle("Daylight Present", value=True)

PR_t1 = st.sidebar.slider("PR (t-1)", 0.0, 1.0, 0.85)
PR_t2 = st.sidebar.slider("PR (t-2)", 0.0, 1.0, 0.84)
EArray_t1 = st.sidebar.slider("Power (t-1) [kW]", 0.0, 15.0, 3.5)
EArray_t2 = st.sidebar.slider("Power (t-2) [kW]", 0.0, 15.0, 3.4)
GlobInc_roll3 = st.sidebar.slider("3-hr Avg Irradiance (W/m²)", 0.0, 1200.0, 450.0)
PR_roll3 = st.sidebar.slider("3-hr Avg PR", 0.0, 1.0, 0.84)

# Compute cyclical time features
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)

# -----------------------------
# CURRENT SYSTEM METRICS
# -----------------------------
live_power = max(0, irradiance * 0.085 * (1 - soiling / 100))
live_pr = np.clip(0.90 - soiling*0.004, 0.65, 0.95)

st.subheader("📡 Current System Metrics")
c1, c2, c3 = st.columns(3)
c1.metric("🔋 Current Power (kW)", f"{live_power:.2f}")
c2.metric("⚙️ Current PR (%)", f"{live_pr*100:.1f}")
c3.metric("🌡️ Ambient Temperature (°C)", f"{temperature:.1f}")

st.progress(int(live_pr*100))
st.divider()

# -----------------------------
# BUILD FEATURE VECTOR FOR ML
# -----------------------------
input_df = pd.DataFrame([{
    "GlobInc": irradiance,
    "T_Amb": temperature,
    "WindVel": wind_speed,
    "PR_t1": PR_t1,
    "PR_t2": PR_t2,
    "EArray_t1": EArray_t1,
    "EArray_t2": EArray_t2,
    "GlobInc_roll3": GlobInc_roll3,
    "PR_roll3": PR_roll3,
    "hour_sin": hour_sin,
    "hour_cos": hour_cos,
    "day_of_year": day_of_year,
    "is_daylight": int(is_daylight)
}])

# -----------------------------
# NEXT-HOUR ML PREDICTIONS
# -----------------------------
predicted_power = max(0, model_P.predict(input_df)[0])
future_pr = np.clip(model_PR.predict(input_df)[0]*100, 0, 100)

st.subheader("🔮 Next-Hour ML Predictions")
p1, p2 = st.columns(2)
p1.metric("🔋 Predicted Power (kW)", f"{predicted_power:.2f}")
p2.metric("⚙️ Predicted PR (%)", f"{future_pr:.1f}")
st.progress(int(future_pr))

# -----------------------------
# SHOW ML INPUT FEATURES TABLE
# -----------------------------
st.subheader("📋 ML Model Input Features")
st.dataframe(input_df, use_container_width=True)

st.info("⚙️ All values above are manually entered. Adjust current system and ML features to see next-hour prediction changes.")
