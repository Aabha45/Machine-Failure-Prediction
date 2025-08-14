import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import os
from src.data import load_dataset
from src.model import train_evaluate, save_model
from src.constants import TARGET_COL

st.set_page_config(page_title="Train Model · Machine Failure", page_icon="🧠", layout="wide")
st.title("🧠 Train Model")

data_path = Path("data/ai4i2020.csv")
if not data_path.exists():
    st.error("Dataset not found. Place `ai4i2020.csv` in the `data/` folder.")
    st.stop()

df = load_dataset(data_path)

# Path to save the model
save_path = Path("models/model.joblib")
# Ensure models folder exists
if not save_path.parent.exists():
    os.makedirs(save_path.parent)
    st.info(f"Created folder: {save_path.parent}")

# Auto-train if model doesn't exist
if not save_path.exists():
    st.warning("No saved model found. Training a default model automatically...")
    with st.spinner("Training default model..."):
        res = train_evaluate(df, test_size=0.2, n_estimators=300, max_depth=None)
        save_model(res.pipeline, str(save_path))
    st.success(f"✅ Default model trained and saved at {save_path}")
else:
    st.success(f"✅ Found existing model at {save_path}")

# Training form for user-defined hyperparameters
with st.form("train_form"):
    st.subheader("Hyperparameters")
    c1, c2, c3 = st.columns(3)
    test_size = c1.slider("Test Size", min_value=0.1, max_value=0.4, step=0.05, value=0.2)
    n_estimators = c2.slider("n_estimators", min_value=100, max_value=800, step=50, value=300)
    max_depth_opt = c3.selectbox("max_depth (None for unlimited)", options=[None, 5, 10, 15, 20], index=0)
    submitted = st.form_submit_button("Train 🚀")

if submitted:
    with st.spinner("Training model..."):
        res = train_evaluate(df, test_size=float(test_size), n_estimators=int(n_estimators), max_depth=max_depth_opt)

    st.success("Training complete!")
    st.metric("ROC AUC", f"{res.metrics['roc_auc']:.3f}")
    st.metric("PR AUC", f"{res.metrics['pr_auc']:.3f}")

    st.subheader("Feature Importance")
    st.dataframe(res.feature_importances_, use_container_width=True)
    st.plotly_chart(px.bar(res.feature_importances_.sort_values('importance', ascending=True),
                           x='importance', y='feature', orientation='h',
                           title="Feature Importance (Random Forest)"),
                    use_container_width=True)

    st.subheader("Save Model")
    if st.button(f"Save to {save_path}"):
        save_model(res.pipeline, str(save_path))
        st.success(f"Saved ✅ {save_path}")
        st.balloons()
