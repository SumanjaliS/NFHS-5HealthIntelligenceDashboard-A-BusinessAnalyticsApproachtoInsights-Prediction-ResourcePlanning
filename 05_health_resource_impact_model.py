# ------------------------------------------------------------
# 05_health_resource_impact_model.py  (Streamlit GUI Version - Robust File Detection)
# ------------------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(page_title="Healthcare Resource Impact Dashboard", layout="wide")
st.title("🏥 Healthcare Resource Impact Analysis (NFHS-5 Data)")

# ------------------------------------------------------------
# ROBUST DATA DETECTION (from 04_health_opportunity_model.py)
# ------------------------------------------------------------
def find_candidate_files():
    roots = []
    try:
        script_dir = os.path.dirname(__file__)
    except NameError:
        script_dir = None

    if script_dir:
        roots.append(os.path.abspath(os.path.join(script_dir, "..", "data")))
        roots.append(os.path.abspath(os.path.join(script_dir, "data")))
        roots.append(os.path.abspath(os.path.join(script_dir, "..")))
    roots.append(os.path.abspath(os.path.join(os.getcwd(), "data")))
    roots.append(os.path.abspath(os.getcwd()))

    roots = [r for i, r in enumerate(roots) if r and r not in roots[:i]]

    patterns = ["*.csv", "*.xls", "*.xlsx"]
    found = []
    for r in roots:
        if not os.path.exists(r):
            continue
        for pat in patterns:
            found += glob.glob(os.path.join(r, pat))
    seen = set()
    res = []
    for f in found:
        if f not in seen:
            res.append(f)
            seen.add(f)
    return roots, res

st.sidebar.header("🔎 File detection debug")
roots, candidates = find_candidate_files()
st.sidebar.write("Searched directories (in order):")
for d in roots:
    st.sidebar.write("-", d)

if len(candidates) == 0:
    st.error("❌ No CSV/XLS files detected in the usual locations.")
    st.info("Please either (A) place your dataset inside a `data/` folder in the project root, or (B) upload it using the uploader below.")
    uploaded = st.file_uploader("Upload your cleaned dataset (CSV or Excel). Recommended: NFHS5_cleaned_preview.csv", type=["csv","xls","xlsx"])
    if uploaded is None:
        st.stop()
    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded, sheet_name=0)
        st.success(f"✅ Loaded uploaded file: {uploaded.name} (shape {df.shape})")
    except Exception as e:
        st.error(f"❌ Failed to read uploaded file: {e}")
        st.stop()
else:
    st.sidebar.subheader("Detected candidate files")
    for i,f in enumerate(candidates):
        st.sidebar.write(f"{i+1}. {os.path.basename(f)}  —  {os.path.dirname(f)}")

    preferred = None
    for name in ["clean", "preview", "factsheet", "nfhs5", "nfhs_5", "nfhs"]:
        for f in candidates:
            if name in os.path.basename(f).lower():
                preferred = f
                break
        if preferred:
            break
    if preferred is None:
        preferred = candidates[0]

    chosen = st.sidebar.selectbox("Choose dataset to use", candidates, index=candidates.index(preferred))
    st.write(f"Using file: **{os.path.basename(chosen)}** (path: {chosen})")

    try:
        if chosen.lower().endswith(".csv"):
            df = pd.read_csv(chosen)
        else:
            df = pd.read_excel(chosen, sheet_name=0)
        st.success(f"✅ Loaded `{os.path.basename(chosen)}` — shape {df.shape}")
    except Exception as e:
        st.error(f"❌ Failed to read chosen file: {e}")
        st.stop()

st.write("### Sample Data Preview:")
st.dataframe(df.head())

# ------------------------------------------------------------
# CLEAN DATA
# ------------------------------------------------------------
df.replace('*', np.nan, inplace=True)
df.dropna(inplace=True)

# Detect target column automatically (Infant Mortality)
target_col = None
for col in df.columns:
    if 'infant' in col.lower() and 'mortality' in col.lower():
        target_col = col
        break

if not target_col:
    st.error("❌ Could not find Infant Mortality Rate column automatically.")
    st.stop()

st.info(f"🎯 Target variable identified as: **{target_col}**")

# ------------------------------------------------------------
# FEATURE SELECTION
# ------------------------------------------------------------
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != target_col]

if len(numeric_cols) < 3:
    st.error("⚠️ Not enough numeric features for modeling!")
    st.stop()

X = df[numeric_cols]
y = df[target_col]

# ------------------------------------------------------------
# TRAIN MODELS
# ------------------------------------------------------------
st.header("⚙️ Model Training and Evaluation")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(random_state=42, n_estimators=200)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------
st.subheader("📊 Model Performance Comparison")

col1, col2 = st.columns(2)
with col1:
    st.metric("Linear Regression R²", f"{r2_score(y_test, lr_preds):.3f}")
with col2:
    st.metric("Random Forest R²", f"{r2_score(y_test, rf_preds):.3f}")

st.write(f"**Random Forest RMSE:** {np.sqrt(mean_squared_error(y_test, rf_preds)):.3f}")

# ------------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------------
importances = pd.DataFrame({
    'Feature': numeric_cols,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

st.header("🏆 Top Influential Features")
st.dataframe(importances.head(10))

fig1, ax1 = plt.subplots(figsize=(10, 6))
sns.barplot(data=importances.head(10), x='Importance', y='Feature', palette='Blues_d', ax=ax1)
ax1.set_title("Top 10 Feature Importances (Random Forest)", fontsize=14, weight='bold')
st.pyplot(fig1)

# ------------------------------------------------------------
# PREDICTED vs ACTUAL
# ------------------------------------------------------------
st.header("📈 Predicted vs Actual Comparison")

fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.scatter(y_test, rf_preds, alpha=0.7, color='royalblue')
ax2.set_xlabel("Actual Infant Mortality Rate")
ax2.set_ylabel("Predicted Infant Mortality Rate")
ax2.set_title("Predicted vs Actual - Random Forest", weight='bold')
ax2.grid(True)
st.pyplot(fig2)

# ------------------------------------------------------------
# SIMULATION: What-if Analysis
# ------------------------------------------------------------
st.header("🧠 What-if Scenario Simulator")

selected_feature = st.selectbox("Select a resource feature to simulate:", numeric_cols)
increase_percent = st.slider("Increase selected feature by (%)", 0, 100, 10)

sim_data = X_test.copy()
sim_data[selected_feature] = sim_data[selected_feature] * (1 + increase_percent / 100)

sim_preds = rf.predict(sim_data)
improvement = (rf_preds.mean() - sim_preds.mean())

st.write(f"### 📊 If **{selected_feature}** increases by {increase_percent}%,")
st.write(f"Predicted Infant Mortality Rate decreases by **{improvement:.2f} points** on average.")

st.success("✅ Analysis complete! You can try adjusting the simulation parameters above.")


