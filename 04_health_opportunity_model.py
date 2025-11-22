# 04_health_opportunity_model.py
# Robust file detection + clustering dashboard
import os
import glob
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="NFHS-5 Health Opportunity (robust)", layout="wide")
st.title("💡 NFHS-5 Health Opportunity Clustering (robust file detection)")

# ---------- Helper: search for files in multiple possible data dirs ----------
def find_candidate_files():
    roots = []

    # 1) data folder relative to this script
    try:
        script_dir = os.path.dirname(__file__)
    except NameError:
        script_dir = None

    if script_dir:
        roots.append(os.path.abspath(os.path.join(script_dir, "..", "data")))
        roots.append(os.path.abspath(os.path.join(script_dir, "data")))
        roots.append(os.path.abspath(os.path.join(script_dir, "..")))
    # 2) current working dir data
    roots.append(os.path.abspath(os.path.join(os.getcwd(), "data")))
    # 3) current working dir
    roots.append(os.path.abspath(os.getcwd()))

    # dedupe
    roots = [r for i, r in enumerate(roots) if r and r not in roots[:i]]

    patterns = ["*.csv", "*.xls", "*.xlsx"]
    found = []
    for r in roots:
        if not os.path.exists(r):
            continue
        for pat in patterns:
            found += glob.glob(os.path.join(r, pat))
    # remove duplicates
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
    st.error("No CSV/XLS files detected in the usual locations.")
    st.info("Please either (A) place your dataset inside a `data/` folder in the project root, or (B) upload it using the uploader below.")
    uploaded = st.file_uploader("Upload your cleaned dataset (CSV or Excel). Recommended: NFHS5_cleaned_preview.csv", type=["csv","xls","xlsx"])
    if uploaded is None:
        st.stop()
    # read uploaded
    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded, sheet_name=0)
        st.success(f"Loaded uploaded file: {uploaded.name} (shape {df.shape})")
    except Exception as e:
        st.error(f"Failed to read uploaded file: {e}")
        st.stop()
else:
    # show candidates and let user choose, but try to smart-select "clean" or "preview" if present
    st.sidebar.subheader("Detected candidate files")
    for i,f in enumerate(candidates):
        st.sidebar.write(f"{i+1}. {os.path.basename(f)}  —  {os.path.dirname(f)}")

    preferred = None
    for name in ["clean", "preview", "factsheet", "factsheets", "nfhs5", "nfhs_5", "nfhs"]:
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

    # try reading chosen file
    try:
        if chosen.lower().endswith(".csv"):
            df = pd.read_csv(chosen)
        else:
            # Excel
            df = pd.read_excel(chosen, sheet_name=0)
        st.success(f"Loaded `{os.path.basename(chosen)}` — shape {df.shape}")
    except Exception as e:
        st.error(f"Failed to read chosen file: {e}")
        st.stop()

# ---------- Basic preview & cleaning ----------
st.header("📁 Data preview & initial cleaning")
st.write("First 5 rows:")
st.dataframe(df.head())

# Trim column names
df.columns = df.columns.str.strip()

# Replace common placeholders with NaN
df.replace({"*": np.nan, "-": np.nan, "": np.nan}, inplace=True)

# Identify numeric columns (try convert some object cols that look numeric)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
obj_cols = df.select_dtypes(include=['object']).columns.tolist()

# quick heuristic convert
for c in obj_cols:
    sample = df[c].dropna().astype(str).head(100).tolist()
    if not sample:
        continue
    numeric_like = sum(1 for s in sample if any(ch.isdigit() for ch in s))
    if numeric_like >= len(sample) * 0.6:
        # try converting
        try:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",","").str.strip(), errors='coerce')
            if c not in numeric_cols:
                numeric_cols.append(c)
        except Exception:
            pass

# final numeric DataFrame
if len(numeric_cols) == 0:
    st.error("No numeric columns detected. Please ensure the cleaned dataset contains numeric indicators.")
    st.stop()

num_df = df[numeric_cols].copy()
st.write(f"Detected {len(numeric_cols)} numeric columns. Sample:")
st.dataframe(num_df.iloc[:5, :10])  # show first 10 cols to avoid huge table

# Fill missing with medians
if num_df.isna().sum().sum() > 0:
    st.write("Filling numeric missing values with column medians (safe default).")
    num_df = num_df.fillna(num_df.median())

# ---------- Clustering configuration ----------
st.sidebar.header("⚙️ Clustering configuration")
k = st.sidebar.slider("Number of clusters (k)", 2, 10, 4)
scale = st.sidebar.checkbox("Standard scale numeric features", value=True)
use_pca = st.sidebar.checkbox("Compute PCA for visualization", value=True)

X = num_df.copy()
if scale:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
else:
    X_scaled = X.values

# ---------- Run KMeans ----------
st.header("🔍 KMeans clustering")
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

df_result = df.copy()
df_result["Cluster"] = labels

st.subheader("Cluster counts")
st.table(df_result["Cluster"].value_counts().sort_index().rename("count").to_frame())

# ---------- PCA projection ----------
if use_pca:
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df_result["PCA1"] = coords[:,0]
    df_result["PCA2"] = coords[:,1]

    hover = []
    if "States/UTs" in df_result.columns:
        hover.append("States/UTs")
    hover += numeric_cols[:3]

    fig = px.scatter(df_result, x="PCA1", y="PCA2", color=df_result["Cluster"].astype(str),
                     hover_data=hover, title="PCA projection colored by cluster",
                     color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=700)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("PCA disabled. Enable it to see 2D projection.")

# ---------- Cluster profiles ----------
st.subheader("Cluster profiles (means of numeric features)")
cluster_profile = df_result.groupby("Cluster")[numeric_cols].mean()
st.dataframe(cluster_profile.round(3))

# heatmap of cluster means
fig2 = px.imshow(cluster_profile.T, labels=dict(x="Cluster", y="Feature"), title="Cluster means (features on rows)")
fig2.update_layout(height=700)
st.plotly_chart(fig2, use_container_width=True)

# ---------- State distribution ----------
if "States/UTs" in df_result.columns:
    st.subheader("State/UT cluster assignment")
    st.dataframe(df_result[["States/UTs", "Cluster"]].sort_values("Cluster").reset_index(drop=True))
    fig3 = px.bar(df_result.sort_values("Cluster"), x="States/UTs", color="Cluster", title="State distribution by cluster")
    fig3.update_layout(xaxis_tickangle=-45, height=600)
    st.plotly_chart(fig3, use_container_width=True)

# ---------- Quick insights ----------
st.header("💡 Auto insights")
primary_metric = numeric_cols[0]
st.write(f"Primary metric for quick inspection: **{primary_metric}**")

cluster_medians = df_result.groupby("Cluster")[primary_metric].median().sort_values(ascending=False)
st.write("Cluster medians for primary metric:")
st.table(cluster_medians.rename("median").to_frame())

if "States/UTs" in df_result.columns:
    st.subheader("Top 5 overall by primary metric")
    st.table(df_result.sort_values(primary_metric, ascending=False)[["States/UTs", primary_metric, "Cluster"]].head(5).reset_index(drop=True))
    st.subheader("Bottom 5 overall by primary metric")
    st.table(df_result.sort_values(primary_metric, ascending=True)[["States/UTs", primary_metric, "Cluster"]].head(5).reset_index(drop=True))

st.markdown("""
**Suggested next steps**
- Use cluster labels to design targeted interventions.
- Create a 'Health Opportunity Index' by combining selected features and re-rank states.
- Export the results (button below) and attach to reports.
""")

if st.button("Export cluster results to CSV"):
    out = os.path.join(os.path.dirname(os.path.abspath(chosen)) if 'chosen' in locals() else DATA_DIR, "nfhs_clusters_output.csv")
    df_result.to_csv(out, index=False)
    st.success(f"Saved: {out}")
