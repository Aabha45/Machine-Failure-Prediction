import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np

from src.model import load_model, predict_proba
from src.constants import NUM_COLS, CAT_COLS

st.set_page_config(page_title="Predict · Machine Failure", page_icon="🔮", layout="wide")
st.title("🔮 Predict")

model_path = Path("models/model.joblib")
if not model_path.exists():
    st.warning("No saved model found. Go to **🧠 Train Model** first and save one.")
    st.stop()

pipe = load_model(str(model_path))

st.subheader("Single Machine (Manual Input)")
with st.form("single_form"):
    c1, c2, c3 = st.columns(3)
    air = c1.number_input("Air temperature [K]", min_value=250.0, max_value=400.0, value=298.1, step=0.1)
    proc = c2.number_input("Process temperature [K]", min_value=250.0, max_value=500.0, value=308.6, step=0.1)
    speed = c3.number_input("Rotational speed [rpm]", min_value=0, max_value=3000, value=1550, step=1)
    torque = c1.number_input("Torque [Nm]", min_value=0.0, max_value=100.0, value=42.0, step=0.1)
    wear = c2.number_input("Tool wear [min]", min_value=0, max_value=300, value=0, step=1)
    mtype = c3.selectbox("Type", options=["L","M","H"], index=1)
    thresh = st.slider("Alert threshold (risk ≥ threshold → Failure)", 0.05, 0.95, 0.50, 0.05)
    submitted = st.form_submit_button("Predict Risk")

if submitted:
    X = pd.DataFrame([{
        "Type": mtype,
        "Air temperature [K]": air,
        "Process temperature [K]": proc,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    proba = float(predict_proba(pipe, X)[0])
    pred = int(proba >= thresh)
    st.metric("Failure Risk (Probability)", f"{proba:.1%}")
    if pred == 1:
        st.markdown(f"**Decision:** 🚨 Failure expected (≥ {thresh:.0%}). Schedule maintenance.", unsafe_allow_html=True)
    else:
        st.markdown(f"**Decision:** ✅ Low risk (< {thresh:.0%}).")

st.markdown("""
<div class='warning'>
<b>Safety note:</b> This tool is for decision support. Always combine with expert judgment and safety protocols.
</div>
""", unsafe_allow_html=True)

st.subheader("Batch Predict from CSV")
uploaded = st.file_uploader("Upload a CSV with the following columns: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]")
if uploaded is not None:
    try:
        batch = pd.read_csv(uploaded)
        probas = predict_proba(pipe, batch)
        preds = (probas >= 0.5).astype(int)
        out = batch.copy()
        out["failure_risk"] = probas
        out["predicted_failure"] = preds
        st.dataframe(out.head(100), use_container_width=True)
        st.download_button("Download predictions CSV", data=out.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Error reading or scoring CSV: {e}")
