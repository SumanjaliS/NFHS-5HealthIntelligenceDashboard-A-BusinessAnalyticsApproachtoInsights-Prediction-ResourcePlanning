import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import os
import glob

# --------------------------------------------------------
# CONFIG
# --------------------------------------------------------
st.set_page_config(page_title="NFHS-5 Business Analytics Dashboard", layout="wide")
st.title("📊 NFHS-5 Business Analytics & EDA Dashboard")

# --------------------------------------------------------
# ROBUST DATA LOADING
# --------------------------------------------------------
def find_data_file():
    roots = []
    try:
        script_dir = os.path.dirname(__file__)
    except NameError:
        script_dir = None

    if script_dir:
        roots += [
            os.path.abspath(os.path.join(script_dir, "..", "data")),
            os.path.abspath(os.path.join(script_dir, "data")),
            os.path.abspath(os.path.join(script_dir, "..")),
        ]
    roots.append(os.path.abspath(os.path.join(os.getcwd(), "data")))
    roots.append(os.path.abspath(os.getcwd()))

    patterns = ["*.csv", "*.xls", "*.xlsx"]
    found = []
    for r in roots:
        if os.path.exists(r):
            for pat in patterns:
                found += glob.glob(os.path.join(r, pat))
    return found


candidates = find_data_file()
if not candidates:
    st.error("❌ No dataset found in data or working directories.")
    uploaded = st.file_uploader("Upload dataset (CSV or Excel)", type=["csv", "xls", "xlsx"])
    if uploaded is None:
        st.stop()
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_excel(uploaded)
    st.success(f"✅ Uploaded dataset loaded successfully! Shape: {df.shape}")
else:
    preferred = None
    for name in ["clean", "preview", "nfhs"]:
        for f in candidates:
            if name in os.path.basename(f).lower():
                preferred = f
                break
        if preferred:
            break
    if preferred is None:
        preferred = candidates[0]

    st.sidebar.write("📁 Using file:", os.path.basename(preferred))
    df = pd.read_csv(preferred) if preferred.lower().endswith(".csv") else pd.read_excel(preferred)
    st.success(f"✅ Dataset loaded successfully! Shape: {df.shape}")

# --------------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------------
st.sidebar.title("🔍 Explore Data")
section = st.sidebar.radio(
    "Choose an Analysis Section",
    [
        "Overview",
        "Univariate Analysis",
        "Bivariate Analysis",
        "Multivariate Analysis",
        "Correlation Analysis",
        "State Comparisons",
        "Business Insights",
    ],
)

# --------------------------------------------------------
# OVERVIEW
# --------------------------------------------------------
if section == "Overview":
    st.header("📘 Dataset Overview")
    st.dataframe(df.head(10))

    st.subheader("📊 Summary Statistics")
    st.dataframe(df.describe(include="all"))

    st.subheader("🧾 Column Information")
    st.write(df.dtypes)

# --------------------------------------------------------
# UNIVARIATE ANALYSIS
# --------------------------------------------------------
elif section == "Univariate Analysis":
    st.header("📈 Univariate Analysis")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    col_type = st.radio("Select Variable Type", ["Numeric", "Categorical"])

    if col_type == "Numeric" and numeric_cols:
        selected_col = st.selectbox("Select Numeric Column", numeric_cols)
        fig = px.histogram(
            df,
            x=selected_col,
            nbins=30,
            title=f"Distribution of {selected_col}",
            color_discrete_sequence=["#3b82f6"],
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

    elif col_type == "Categorical" and categorical_cols:
        selected_col = st.selectbox("Select Categorical Column", categorical_cols)
        data_counts = df[selected_col].value_counts().reset_index()
        data_counts.columns = ["Category", "Count"]
        fig = px.bar(
            data_counts,
            x="Category",
            y="Count",
            title=f"Category Counts: {selected_col}",
            color="Count",
            color_continuous_scale="Blues",
        )
        fig.update_layout(xaxis_tickangle=-45, height=600)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ No columns available for the selected type.")

# --------------------------------------------------------
# BIVARIATE ANALYSIS
# --------------------------------------------------------
elif section == "Bivariate Analysis":
    st.header("📊 Bivariate Analysis")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) < 2:
        st.warning("Not enough numeric columns for bivariate analysis.")
    else:
        x_col = st.selectbox("Select X-axis variable", numeric_cols)
        y_col = st.selectbox("Select Y-axis variable", numeric_cols)
        chart_type = st.radio("Select Plot Type", ["Scatter Plot", "Box Plot", "Line Chart"])

        df_clean = df[[x_col, y_col]].copy()
        df_clean = df_clean.replace("*", None).dropna()
        df_clean[x_col] = pd.to_numeric(df_clean[x_col], errors="coerce")
        df_clean[y_col] = pd.to_numeric(df_clean[y_col], errors="coerce")
        df_clean = df_clean.dropna()

        if chart_type == "Scatter Plot":
            fig = px.scatter(df_clean, x=x_col, y=y_col, trendline="ols", title=f"{x_col} vs {y_col}")
        elif chart_type == "Box Plot":
            fig = px.box(df_clean, x=x_col, y=y_col, title=f"{x_col} vs {y_col} (Box Plot)")
        else:
            fig = px.line(df_clean, x=x_col, y=y_col, title=f"{x_col} vs {y_col} (Line Chart)")

        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------
# MULTIVARIATE ANALYSIS
# --------------------------------------------------------
elif section == "Multivariate Analysis":
    st.header("🌐 Multivariate Analysis (3 Variables)")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if len(numeric_cols) < 3:
        st.warning("Not enough numeric columns for multivariate analysis.")
    else:
        x_col = st.selectbox("Select X-axis Variable", numeric_cols)
        y_col = st.selectbox("Select Y-axis Variable", numeric_cols)
        z_col = st.selectbox("Select Color/Third Variable", numeric_cols)
        chart_type = st.radio("Select Plot Type", ["3D Scatter", "Bubble Chart", "Pairplot"])

        df_clean = df[[x_col, y_col, z_col]].replace("*", None).dropna()
        for c in [x_col, y_col, z_col]:
            df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")
        df_clean = df_clean.dropna()

        if chart_type == "3D Scatter":
            fig = px.scatter_3d(
                df_clean,
                x=x_col,
                y=y_col,
                z=z_col,
                color=z_col,
                title=f"3D Scatter Plot: {x_col}, {y_col}, {z_col}",
                color_continuous_scale="Viridis",
            )
            fig.update_layout(height=700)
            st.plotly_chart(fig, use_container_width=True)

        elif chart_type == "Bubble Chart":
            fig = px.scatter(
                df_clean,
                x=x_col,
                y=y_col,
                size=z_col,
                color=z_col,
                title=f"Bubble Chart: {x_col}, {y_col}, {z_col}",
                color_continuous_scale="Plasma",
                size_max=50,
            )
            fig.update_layout(height=700)
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.write("Generating Seaborn Pairplot (this may take a few seconds)...")
            sns.set(style="ticks")
            fig = sns.pairplot(df_clean[[x_col, y_col, z_col]], diag_kind="kde", corner=True)
            st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------
# CORRELATION ANALYSIS
# --------------------------------------------------------
elif section == "Correlation Analysis":
    st.header("📈 Correlation Heatmap")
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(16, 12))
    sns.heatmap(corr, annot=True, cmap="YlGnBu", linewidths=0.3, fmt=".2f", cbar=True)
    plt.title("Correlation Matrix", fontsize=18, weight="bold")
    st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------
# STATE COMPARISONS
# --------------------------------------------------------
elif section == "State Comparisons":
    st.header("📊 Statewise Comparisons")
    state_col = "States/UTs" if "States/UTs" in df.columns else df.columns[0]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    metric = st.selectbox("Select Metric", numeric_cols)
    df_state = df.copy()
    df_state = df_state.replace("*", None).dropna(subset=[metric])
    df_state[metric] = pd.to_numeric(df_state[metric], errors="coerce")
    df_state = df_state.dropna(subset=[metric])

    fig = px.bar(
        df_state.sort_values(metric, ascending=False),
        x=state_col,
        y=metric,
        color=metric,
        color_continuous_scale="viridis",
        title=f"{metric} across States/UTs",
    )
    fig.update_layout(xaxis={"categoryorder": "total descending"}, height=700)
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------
# BUSINESS INSIGHTS
# --------------------------------------------------------
elif section == "Business Insights":
    st.header("💼 Business Insights and Policy Recommendations")
    st.markdown(
        """
    ### 🔍 **Key Findings**
    - States with higher literacy show significantly better maternal and child health outcomes.
    - Sanitation and clean water access correlate with reduced disease prevalence.
    - Female education is a strong determinant of healthcare utilization.
    - Regions with urban focus have superior institutional delivery and child immunization.

    ### 🚀 **Actionable Business Insights**
    - **Healthcare Startups:** Target low-performing states for affordable health services.
    - **NGOs:** Focus programs on education-driven health awareness.
    - **Government:** Prioritize infrastructure in sanitation and water safety.
    - **Investors:** Support initiatives linking education and public health improvement.

    ### 🧩 **Next Steps**
    - Use predictive modeling to identify high-risk demographic segments.
    - Develop an interactive policy dashboard.
    - Integrate temporal (time-based) and socioeconomic datasets for richer analytics.
    """
    )
    st.success("✅ End of EDA — Ready for advanced modeling or BI visualization.")
