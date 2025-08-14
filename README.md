# 🏭 AI‑Powered Machine Failure Prediction (Streamlit)

This beginner‑friendly project predicts whether a machine will **fail soon** using the **AI4I 2020** dataset.  
It includes a polished **Streamlit** app with pages to **explore data**, **train a model**, and **predict** risk in real time or from a CSV.

## ✅ What you’ll build
- Data exploration dashboard
- Random Forest model with class imbalance handling
- Feature importance to explain *why*
- Real‑time form for single predictions + batch CSV predictions
- Save/Load trained model
- (Bonus) A tiny HTML/CSS/JS widget inside Streamlit

---

## 🧰 Prerequisites
- **Python 3.11** (recommended). If you’re on 3.13 and see install errors, install Python **3.11**.
- **VS Code** with the “Python” and “Pylance” extensions.

## 📦 Setup (step‑by‑step in VS Code)
1. **Open folder** in VS Code: `machine_failure_prediction_app`
2. **Create virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the app**
   ```bash
   streamlit run app.py
   ```
5. **(If needed) Put your dataset**
   Ensure `data/ai4i2020.csv` exists. This zip already includes it.

## 🚀 Deploy on Streamlit Community Cloud
1. Push this folder to a **GitHub** repo.
2. Go to **share.streamlit.io** → **New app** → point to your repo → file path: `app.py`
3. Click **Deploy**. That’s it.

---

## 🗂️ Project structure
```
machine_failure_prediction_app/
├─ app.py
├─ pages/
│  ├─ 1_📊_Explore_Data.py
│  ├─ 2_🧠_Train_Model.py
│  └─ 3_🔮_Predict.py
├─ src/
│  ├─ __init__.py
│  ├─ constants.py
│  ├─ data.py
│  └─ model.py
├─ data/ai4i2020.csv
├─ models/ (saved models)
├─ assets/
│  ├─ styles.css
│  └─ script.js
├─ .streamlit/config.toml
├─ requirements.txt
└─ README.md
```

> **Tip:** Always run commands from the project root (where `app.py` lives) to avoid import errors like `ModuleNotFoundError`.

---

## 🧪 What problems this solves (real world)
- **Unexpected failures** → Predict risk ahead of time and schedule maintenance.
- **High maintenance cost** → Maintain only when risk rises (condition‑based).
- **No real‑time monitoring** → Live prediction form + CSV batch scoring.
- **No root cause** → Feature importance reveals drivers (e.g., torque, speed).
- **Worker safety** → Early alerts reduce dangerous breakdowns.

Have fun building! 💙
