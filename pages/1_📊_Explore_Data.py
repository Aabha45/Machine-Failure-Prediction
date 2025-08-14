import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import numpy as np

from src.data import load_dataset
from src.constants import TARGET_COL, NUM_COLS, CAT_COLS

st.set_page_config(page_title="Explore Data · Machine Failure", page_icon="📊", layout="wide")

st.title("📊 Explore Data")
data_path = Path("data/ai4i2020.csv")

if not data_path.exists():
    st.error("Dataset not found. Place `ai4i2020.csv` in the `data/` folder.")
    st.stop()

df = load_dataset(data_path)

st.subheader("Preview")
st.dataframe(df.head(50), use_container_width=True)

st.subheader("Target Distribution")
vc = df[TARGET_COL].value_counts().rename({0:"No Failure", 1:"Failure"})
st.plotly_chart(px.bar(vc, title="Class Balance", labels={'value':'Count', 'index':'Class'}), use_container_width=True)

st.subheader("Numeric Feature Distributions")
for col in NUM_COLS:
    fig = px.histogram(df, x=col, color=df[TARGET_COL].astype(str).map({'0':'No Failure','1':'Failure'}),
                       nbins=40, opacity=0.8, title=f"Distribution: {col}")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Correlation (numeric only)")
corr = df[NUM_COLS + [TARGET_COL]].corr(numeric_only=True)
fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap")
st.plotly_chart(fig, use_container_width=True)
