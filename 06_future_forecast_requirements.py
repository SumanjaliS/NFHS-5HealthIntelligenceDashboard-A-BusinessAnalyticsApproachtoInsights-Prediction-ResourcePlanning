# ------------------------------------------------------------
# 06_future_forecast_requirements.py
# Healthcare Forecasting & Resource Requirement Simulator
# ------------------------------------------------------------
import os
import glob
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# Page Setup
# ------------------------------------------------------------
st.set_page_config(page_title="Healthcare Forecast & Resource Simulator", layout="wide")
st.title("🔮 Healthcare Resource Forecast & Requirement Simulator")

st.markdown("""
This dashboard forecasts **Infant Mortality Rate (IMR)** trends and estimates how improvements in healthcare
resources (doctors, hospitals, literacy, sanitation, etc.) impact future outcomes.

It extends your analytical models by integrating **forecasting and resource planning intelligence**.
""")

# ------------------------------------------------------------
# Dataset Loading (Robust Path Detection)
# ------------------------------------------------------------
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
data_dir = os.path.join(project_root, "data")

# candidate filenames
candidates = [
    os.path.join(data_dir, "NFHS5_cleaned_preprocessed.csv"),
    os.path.join(data_dir, "NFHS5_cleaned_preview.csv")
]

# find dataset automatically
data_path = next((p for p in candidates if os.path.exists(p)), None)

if data_path is None:
    matches = glob.glob(os.path.join(data_dir, "NFHS5_cleaned*.csv"))
    if matches:
        data_path = matches[0]

if not data_path or not os.path.exists(data_path):
    st.error(f"❌ Dataset not found. Looked under: {data_dir}")
    st.stop()

st.success(f"📂 Using dataset: {os.path.basename(data_path)}")

# load dataset
try:
    df = pd.read_csv(data_path)
except Exception as e:
    st.error(f"Failed to read dataset: {e}")
    st.stop()

# ------------------------------------------------------------
# Quick Data Summary
# ------------------------------------------------------------
st.subheader("📊 Dataset Overview")
st.write("Shape:", df.shape)
st.write("Columns:", list(df.columns))
st.dataframe(df.head(5))

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

col1, col2 = st.columns(2)
with col1:
    st.write("🔢 **Numeric columns:**", numeric_cols)
with col2:
    st.write("🔤 **Categorical columns:**", categorical_cols)

# ------------------------------------------------------------
# Forecast Configuration
# ------------------------------------------------------------
st.subheader("🧮 Configure Forecast Parameters")

target_var = st.selectbox("Select Target Variable (e.g., IMR):", options=numeric_cols, index=0)
years_to_predict = st.slider("Years to Forecast", 1, 10, 5)

# select predictors
predictors = st.multiselect(
    "Select Resource Indicators (Features):",
    options=[col for col in numeric_cols if col != target_var],
    default=[col for col in numeric_cols if col not in [target_var]][:4]
)

# ------------------------------------------------------------
# Model Training & Forecast
# ------------------------------------------------------------
if len(predictors) < 1:
    st.warning("⚠️ Please select at least one feature for forecasting.")
    st.stop()

# Prepare data
df = df.dropna(subset=[target_var] + predictors)
X = df[predictors].values
y = df[target_var].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X_scaled, y)

y_pred = model.predict(X_scaled)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
mse = mean_squared_error(y, y_pred)

st.write(f"✅ Model Trained (Linear Regression)")
st.write(f"**R² Score:** {r2:.3f}")
st.write(f"**MAE:** {mae:.3f}")
st.write(f"**MSE:** {mse:.3f}")

# ------------------------------------------------------------
# Future Forecast Simulation
# ------------------------------------------------------------
st.subheader("📈 Future Forecast Simulation")

# Assume improvements in healthcare resources each year
growth_rate = st.slider("Average annual improvement rate (%) in resource indicators:", 1, 10, 5)

future_years = np.arange(1, years_to_predict + 1)
future_data = pd.DataFrame(columns=predictors)

# simulate resource growth
base_values = df[predictors].mean().values
for i in range(years_to_predict):
    improved = base_values * ((1 + growth_rate / 100) ** (i + 1))
    future_data.loc[i] = improved

# forecast IMR
future_scaled = scaler.transform(future_data)
future_predictions = model.predict(future_scaled)

forecast_df = pd.DataFrame({
    "Year": np.arange(2025, 2025 + years_to_predict),
    "Predicted_IMR": future_predictions.round(2)
})

st.dataframe(forecast_df)

# ------------------------------------------------------------
# Resource Requirement Prediction (NEW FEATURE)
# ------------------------------------------------------------
st.subheader("🏥 Projected Healthcare Resource Requirements")

# assume inverse relationship: lower IMR → higher resource need until target achieved
resource_requirements = pd.DataFrame({
    "Year": forecast_df["Year"],
    "Doctors_Needed": (100 - forecast_df["Predicted_IMR"]) * 20,
    "Hospitals_Needed": (100 - forecast_df["Predicted_IMR"]) * 5,
    "Beds_Needed": (100 - forecast_df["Predicted_IMR"]) * 50,
    "Training_Programs_Required": (forecast_df["Predicted_IMR"] / 2)
}).round(0)

st.dataframe(resource_requirements)

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
import matplotlib.pyplot as plt

st.subheader("📊 IMR Forecast vs Resource Requirements")

fig, ax1 = plt.subplots()
ax1.plot(forecast_df["Year"], forecast_df["Predicted_IMR"], marker='o', label="Predicted IMR", linewidth=2)
ax1.set_xlabel("Year")
ax1.set_ylabel("IMR", color="blue")
ax1.tick_params(axis='y', labelcolor="blue")

ax2 = ax1.twinx()
ax2.plot(resource_requirements["Year"], resource_requirements["Doctors_Needed"], color="green", linestyle="--", label="Doctors Needed")
ax2.set_ylabel("Doctors Needed", color="green")
ax2.tick_params(axis='y', labelcolor="green")

fig.tight_layout()
st.pyplot(fig)

st.markdown("✅ **Insight:** As IMR decreases over the years, the demand for trained doctors and hospital resources remains high initially but stabilizes once optimal healthcare coverage is achieved.")

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown("---")
st.markdown("📘 *Developed as part of Health Opportunity Clustering & Forecasting System*")

