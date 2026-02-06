# =========================
# IMPORTS
# =========================
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🔐",
    layout="wide"
)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "model")  # Ensure folder matches saved joblib path

MODEL_PATH = os.path.join(MODEL_DIR, "rf_nids_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# =========================
# LOAD MODEL & SCALER
# =========================
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    st.success("✅ Model and Scaler loaded successfully")

except Exception as e:
    st.error(f"❌ Failed to load model or scaler: {e}")
    st.stop()

# =========================
# TITLE
# =========================
st.title("🔐 Network Intrusion Detection System")
st.caption("AI-based Anomaly Detection using NSL-KDD style data")

# =========================
# LABEL MAP
# =========================
LABEL_MAP = {
    0: "Normal Traffic",
    1: "DoS Attack"
}

# =========================
# SIDEBAR
# =========================
mode = st.sidebar.radio(
    "Select Mode",
    ["Manual Prediction", "CSV Prediction"]
)

# =====================================================
# MANUAL PREDICTION
# =====================================================
if mode == "Manual Prediction":

    st.subheader("✍️ Manual Traffic Input")

    col1, col2 = st.columns(2)

    with col1:
        duration = st.number_input("Duration", 0, 100000, 2)
        src_bytes = st.number_input("Source Bytes", 0, 1000000, 150)
        dst_bytes = st.number_input("Destination Bytes", 0, 1000000, 80)

    with col2:
        wrong_fragment = st.number_input("Wrong Fragment", 0, 100, 0)
        urgent = st.number_input("Urgent Packets", 0, 100, 0)

    if st.button("🔍 Predict Intrusion"):
        X = np.array([[duration, src_bytes, dst_bytes, wrong_fragment, urgent]])
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]

        attack_type = LABEL_MAP.get(int(pred), "Unknown")

        if attack_type == "Normal Traffic":
            st.success(f"✅ {attack_type}")
        else:
            st.error(f"🚨 Intrusion Detected: {attack_type}")

# =====================================================
# CSV PREDICTION
# =====================================================
elif mode == "CSV Prediction":

    st.subheader("📂 Upload CSV File")

    uploaded_file = st.file_uploader(
        "Upload CSV with 5 columns: duration, src_bytes, dst_bytes, wrong_fragment, urgent",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.subheader("📊 Uploaded Data Preview")
            st.dataframe(df.head())

            expected_cols = ["duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent"]

            if not all(col in df.columns for col in expected_cols):
                st.error("❌ CSV must contain these columns exactly:")
                st.write(expected_cols)
                st.stop()

            if st.button("📊 Analyze Traffic"):
                X = df[expected_cols]
                X_scaled = scaler.transform(X)
                preds = model.predict(X_scaled)

                df["Prediction"] = [LABEL_MAP[int(p)] for p in preds]

                st.success("✅ Analysis Completed")

                st.subheader("📈 Prediction Summary")
                st.dataframe(df["Prediction"].value_counts())

                st.subheader("🧾 Full Results")
                st.dataframe(df)

        except Exception as e:
            st.error(f"❌ Error processing CSV: {e}")

# =========================
# FOOTER
# =========================
st.divider()
st.caption("🎓 AI Project | Network Intrusion Detection System")
