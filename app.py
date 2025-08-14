import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit.components.v1 as components

from src.data import load_dataset
from src.constants import TARGET_COL

st.set_page_config(page_title="AI Machine Failure Prediction", page_icon="🏭", layout="wide")

# Load custom styles
with open("assets/styles.css", "r", encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.sidebar.title("🏭 Navigation")
st.sidebar.markdown("""
- 📊 **Explore Data**
- 🧠 **Train Model**
- 🔮 **Predict**
""")
st.sidebar.info("Tip: Use the pages on the left sidebar to navigate.")

st.title("AI‑Powered Machine Failure Prediction")
st.caption("Predict failures early, cut downtime, and keep your line safe and efficient.")

colA, colB, colC = st.columns(3)
colA.markdown('<div class="card"><div class="tag">Goal</div><h3>Predict Machine Failure</h3><p>Binary classifier (Yes/No)</p></div>', unsafe_allow_html=True)
colB.markdown('<div class="card"><div class="tag">Data</div><h3>AI4I 2020</h3><p>Sensor & process telemetry</p></div>', unsafe_allow_html=True)
colC.markdown('<div class="card"><div class="tag">Stack</div><h3>Python + Streamlit</h3><p>sklearn · plotly</p></div>', unsafe_allow_html=True)

st.subheader("Your Dataset")
data_path = Path("data/ai4i2020.csv")
if data_path.exists():
    df = load_dataset(data_path)
    st.write(df.head())
    pos_rate = df[TARGET_COL].mean()
    st.markdown(f"""
    **Rows:** {len(df):,} &nbsp; • &nbsp; **Positive (failure) rate:** <span class='big-number'>{pos_rate:.2%}</span>
    """, unsafe_allow_html=True)

    # Quick class balance chart
    st.plotly_chart(px.bar(df[TARGET_COL].value_counts().rename({0:"No Failure", 1:"Failure"}), 
                           title="Class Balance (Target)",
                           labels={'value':'Count','index':'Class'}), use_container_width=True)
else:
    st.error("Dataset not found. Place `ai4i2020.csv` in the `data/` folder.")

st.markdown("""
---
### How this app addresses real‑world problems
- **Unexpected Failures:** Early warnings via probabilities → schedule maintenance.
- **High Maintenance Costs:** Shift to **condition‑based** servicing.
- **Real‑time Monitoring:** Live form + batch CSV predictions.
- **Root Cause:** Feature importance points to key drivers (e.g., torque, speed).
- **Safety:** Alerts reduce risky breakdowns.
""")

# Tiny HTML/CSS/JS demo (runs in an iframe)
try:
    js = Path("assets/script.js").read_text(encoding="utf-8")
    components.html(f"""
    <div id="root"></div>
    <script>{js}</script>
    """, height=32)
except Exception:
    pass

st.markdown("""
<div class='footer'>Built with ❤️ in Streamlit. Use the left **Pages** to continue.</div>
""", unsafe_allow_html=True)
