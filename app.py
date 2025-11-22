import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ------------------------------------------------------------
# GLOBAL PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="NFHS-5 Integrated Health Analytics Suite",
    page_icon="📊",
    layout="wide"
)

# ------------------------------------------------------------
# GLOBAL HELPERS
# ------------------------------------------------------------

@st.cache_data(show_spinner=False)
def find_data_files():
    """
    Locate data directory relative to this app file and return:
    - data_dir: absolute path to ./data
    - files: list of CSV/XLS/XLSX files inside data_dir
    """
    project_root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    patterns = ["*.csv", "*.xls", "*.xlsx"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(data_dir, pat)))

    return data_dir, sorted(files)


@st.cache_data(show_spinner=False)
def load_main_dataframe():
    """
    Load the primary cleaned NFHS-5 dataset.
    Preference order:
    - NFHS5_cleaned_preprocessed.csv
    - NFHS5_cleaned_preview.csv
    - any NFHS5_cleaned*.csv
    - else: first CSV in data dir
    """
    data_dir, files = find_data_files()
    if not files:
        raise FileNotFoundError(f"No files found in data directory: {data_dir}")

    preferred_names = [
        "NFHS5_cleaned_preprocessed.csv",
        "NFHS5_cleaned_preview.csv",
    ]

    chosen_path = None
    for name in preferred_names:
        cand = os.path.join(data_dir, name)
        if os.path.exists(cand):
            chosen_path = cand
            break

    if chosen_path is None:
        matches = glob.glob(os.path.join(data_dir, "NFHS5_cleaned*.csv"))
        if matches:
            chosen_path = matches[0]
        else:
            csvs = [f for f in files if f.lower().endswith(".csv")]
            if csvs:
                chosen_path = csvs[0]
            else:
                chosen_path = files[0]

    if not chosen_path:
        raise FileNotFoundError("Could not resolve a dataset file in data directory.")

    # load
    if chosen_path.lower().endswith(".csv"):
        df = pd.read_csv(chosen_path)
    else:
        df = pd.read_excel(chosen_path)

    # 👉 IMPORTANT FIX: drop duplicate columns so EDA / pairplot / correlation don't crash
    df = df.loc[:, ~df.columns.duplicated()]

    return df, chosen_path


def find_imr_column(columns):
    """
    Try to detect Infant Mortality Rate column by name.
    """
    for col in columns:
        low = col.lower()
        if "infant" in low and "mortality" in low:
            return col
    return None


def compute_metrics(y_true, y_pred):
    """
    Compute R², RMSE, MAE, MAPE for regression.
    Safely coerces to numeric and ignores invalid values.
    """
    y_true = pd.to_numeric(np.array(y_true).ravel(), errors="coerce")
    y_pred = pd.to_numeric(np.array(y_pred).ravel(), errors="coerce")

    valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    if len(y_true) == 0:
        return {"R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan}

    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    mask_nonzero = y_true != 0
    if mask_nonzero.sum() > 0:
        mape = np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100
    else:
        mape = np.nan

    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape
    }

# ------------------------------------------------------------
# PAGE 1: HOME
# ------------------------------------------------------------
def page_home(df, data_path):
    st.title("📊 NFHS-5 Integrated Health Analytics Suite")
    st.markdown("""
    Welcome to the integrated **NFHS-5 Health Analytics Dashboard**.  
    This single app brings together:
    - 📄 Data overview & preprocessing summary  
    - 📊 Exploratory data analysis (EDA)  
    - 💡 Health opportunity clustering  
    - 🏥 Healthcare resource impact modeling  
    - 📊 Model comparison (Linear vs RF vs Gradient Boosting)  
    - 🔮 Future forecasting & resource requirement planning  
    - 📈 Statewise comparison  
    - 💼 Business insights  

    Use the **sidebar** to navigate between different analysis modules.
    """)

    st.subheader("📂 Current Dataset")
    st.write(f"**Path:** `{data_path}`")
    st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")

    col1, col2 = st.columns(2)
    with col1:
        st.write("### 🔢 Numeric columns")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        st.write(num_cols)
    with col2:
        st.write("### 🔤 Non-numeric columns")
        cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        st.write(cat_cols)

    st.markdown("---")
    st.markdown("✅ You can now switch pages from the **sidebar** to explore deeper insights.")

# ------------------------------------------------------------
# PAGE 2: DATA OVERVIEW & PREPROCESSING SUMMARY
# ------------------------------------------------------------
def page_data_overview(df, data_path):
    st.title("📄 Data Overview & Preprocessing Summary")

    st.markdown(f"**Using dataset:** `{os.path.basename(data_path)}`")
    st.write("### 👀 Preview of data")
    st.dataframe(df.head())

    st.write("### 📏 Shape & Info")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        st.metric("Missing cells", int(df.isna().sum().sum()))

    st.write("### 🧱 Column Types")
    st.write(df.dtypes)

    st.write("### 🔍 Missing Values per Column")
    missing = df.isna().sum()
    st.dataframe(missing[missing > 0].sort_values(ascending=False))

    st.write("### 📊 Summary Statistics (Numeric)")
    st.dataframe(df.describe().transpose())

    st.write("### 🧾 Preprocessing Steps (Summary)")
    st.markdown("""
    Based on your preprocessing script, the cleaned dataset generally includes steps like:
    - Reading the original NFHS-5 Excel factsheet file.
    - Renaming messy columns into clean, readable names.
    - Handling symbols like `*` and converting them to proper `NaN`.
    - Converting percentage-like columns into numeric form.
    - Dropping rows or columns with too many missing values.
    - Saving the cleaned snapshot as **`NFHS5_cleaned_preview.csv`** (and/or `NFHS5_cleaned_preprocessed.csv`).

    The current dataset you see here is the **post-processed version**, ready for analytics.
    """)

# ------------------------------------------------------------
# PAGE 3: EDA & VISUAL INSIGHTS
# ------------------------------------------------------------
def page_eda(df, data_path):
    st.title("📊 Exploratory Data Analysis (EDA)")

    df_vis = df.replace("*", np.nan)

    # Tabs
    tab_uni, tab_bi, tab_multi, tab_corr = st.tabs(
        ["Univariate", "Bivariate", "Multivariate", "Correlation"]
    )

    numeric_cols = df_vis.select_dtypes(include="number").columns.tolist()
    categorical_cols = df_vis.select_dtypes(exclude="number").columns.tolist()

    # ---------------- UNIVARIATE ----------------
    with tab_uni:
        st.subheader("📈 Univariate Analysis")
        col_type = st.radio("Select Variable Type", ["Numeric", "Categorical"], horizontal=True)

        if col_type == "Numeric" and numeric_cols:
            selected_col = st.selectbox("Select Numeric Column", numeric_cols)
            fig = px.histogram(
                df_vis, x=selected_col, nbins=30,
                title=f"Distribution of {selected_col}"
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
            st.write(df_vis[selected_col].describe().to_frame())

        elif col_type == "Categorical" and categorical_cols:
            selected_col = st.selectbox("Select Categorical Column", categorical_cols)
            counts = df_vis[selected_col].value_counts().reset_index()
            counts.columns = ["Category", "Count"]
            fig = px.bar(
                counts, x="Category", y="Count",
                color="Count", color_continuous_scale="Blues",
                title=f"Category Counts: {selected_col}"
            )
            fig.update_layout(xaxis_tickangle=-45, height=600)
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("⚠️ No valid columns to display.")

    # ---------------- BIVARIATE ----------------
    with tab_bi:
        st.subheader("📊 Bivariate Analysis")
        if len(numeric_cols) < 2:
            st.warning("Not enough numeric columns.")
        else:
            x_col = st.selectbox("X-axis", numeric_cols, key="biv_x")
            y_col = st.selectbox("Y-axis", numeric_cols, key="biv_y")
            chart_type = st.radio("Chart Type", ["Scatter Plot", "Box Plot", "Line Chart"], horizontal=True)

            df_clean = df_vis[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()

            if df_clean.empty:
                st.warning("⚠️ No valid numeric data after cleaning.")
            else:
                if chart_type == "Scatter Plot":
                    fig = px.scatter(df_clean, x=x_col, y=y_col, trendline="ols",
                                     title=f"{x_col} vs {y_col}")
                elif chart_type == "Box Plot":
                    fig = px.box(df_clean, x=x_col, y=y_col,
                                 title=f"{x_col} vs {y_col} (Box Plot)")
                else:
                    fig = px.line(df_clean, x=x_col, y=y_col,
                                  title=f"{x_col} vs {y_col} (Line Chart)")

                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)

    # ---------------- MULTIVARIATE ----------------
    with tab_multi:
        st.subheader("🌐 Multivariate Analysis (3 Variables)")
        if len(numeric_cols) < 3:
            st.warning("Not enough numeric columns.")
        else:
            x_col = st.selectbox("X Variable", numeric_cols, key="multi_x")
            y_col = st.selectbox("Y Variable", numeric_cols, key="multi_y")
            z_col = st.selectbox("Color/Size Variable", numeric_cols, key="multi_z")

            chart_type = st.radio(
                "Chart Type",
                ["3D Scatter", "Bubble Chart", "Pairplot"],
                horizontal=True
            )

            df_clean = df_vis[[x_col, y_col, z_col]].apply(pd.to_numeric, errors="coerce").dropna()

            if df_clean.empty:
                st.warning("⚠️ No valid rows.")
            else:
                if chart_type == "3D Scatter":
                    fig = px.scatter_3d(
                        df_clean,
                        x=x_col,
                        y=y_col,
                        z=z_col,
                        color=z_col,
                        color_continuous_scale="Viridis",
                        title=f"3D Scatter Plot: {x_col}, {y_col}, {z_col}"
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
                        color_continuous_scale="Plasma",
                        size_max=50,
                        title=f"Bubble Chart: {x_col}, {y_col}, {z_col}"
                    )
                    fig.update_layout(height=700)
                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.write("Generating pairplot…")
                    sns.set(style="ticks")
                    g = sns.pairplot(
                        df_clean[[x_col, y_col, z_col]],
                        diag_kind="kde",
                        corner=True
                    )
                    st.pyplot(g.fig)

    # ---------------- CORRELATION ----------------
    with tab_corr:
        st.subheader("📈 Correlation Heatmap")
        numeric_df = df_vis.select_dtypes(include="number")
        if numeric_df.shape[1] < 2:
            st.warning("Not enough numeric columns.")
        else:
            corr = numeric_df.corr()
            fig, ax = plt.subplots(figsize=(16, 12))
            sns.heatmap(
                corr, annot=True, cmap="YlGnBu",
                linewidths=0.3, fmt=".2f", ax=ax
            )
            ax.set_title("Correlation Matrix", fontsize=18, weight="bold")
            st.pyplot(fig)

# ------------------------------------------------------------
# PAGE 4: HEALTH OPPORTUNITY CLUSTERING
# ------------------------------------------------------------
def page_health_opportunity(df, data_path):
    st.title("💡 Health Opportunity Clustering")

    st.markdown("""
    This module groups states/regions into **clusters** based on healthcare, education, and infrastructure
    indicators to identify **high-opportunity** and **high-need** segments.
    """)

    df_clust = df.copy()
    df_clust = df_clust.replace("*", np.nan)

    numeric_cols = df_clust.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) < 3:
        st.error("Not enough numeric columns for clustering.")
        return

    default_feats = numeric_cols[:6]
    features = st.multiselect(
        "Select features for clustering:",
        options=numeric_cols,
        default=default_feats
    )

    if len(features) < 2:
        st.warning("Select at least two features.")
        return

    k = st.slider("Number of clusters (k)", 2, 8, 4)

    df_feat = df_clust[features].dropna()
    st.write(f"Using {df_feat.shape[0]} rows after dropping missing values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_feat.values)

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    df_result = df_feat.copy()
    df_result["Cluster"] = labels

    st.subheader("📌 Cluster Summary (Feature Means)")
    st.dataframe(df_result.groupby("Cluster").mean().round(2))

    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(X_scaled)
    df_plot = pd.DataFrame(comps, columns=["PC1", "PC2"])
    df_plot["Cluster"] = labels

    fig = px.scatter(
        df_plot,
        x="PC1",
        y="PC2",
        color=df_plot["Cluster"].astype(str),
        title="Clusters in 2D PCA space",
    )
    st.plotly_chart(fig, use_container_width=True)

    if st.button("Export cluster results to CSV"):
        out_path = os.path.join(os.path.dirname(data_path), "nfhs_clusters_output.csv")
        out_df = df_result.reset_index(drop=True)
        out_df.to_csv(out_path, index=False)
        st.success(f"Saved cluster results to: `{out_path}`")

# ------------------------------------------------------------
# PAGE 5: HEALTHCARE RESOURCE IMPACT MODEL
# ------------------------------------------------------------
def page_resource_impact(df, data_path):
    st.title("🏥 Healthcare Resource Impact Analysis")

    st.markdown("""
    This module models how different **healthcare resource indicators** impact the
    **Infant Mortality Rate (IMR)** using machine learning models.
    """)

    df_mod = df.replace("*", np.nan).copy()
    for col in df_mod.columns:
        converted = pd.to_numeric(df_mod[col], errors="coerce")
        if converted.notna().sum() > 0:
            df_mod[col] = converted

    target_col = find_imr_column(df_mod.columns)
    if not target_col:
        st.error("Could not automatically detect Infant Mortality Rate column.")
        return

    df_mod[target_col] = pd.to_numeric(df_mod[target_col], errors="coerce")

    numeric_cols = df_mod.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col]

    if len(numeric_cols) < 3:
        st.error("Not enough numeric features for modeling.")
        return

    df_mod = df_mod.dropna(subset=numeric_cols + [target_col])

    st.info(f"🎯 Target variable identified as: **{target_col}**")

    st.sidebar.markdown("### ⚙️ Resource Impact Settings")
    model_choice = st.sidebar.radio(
        "Model type",
        ["Linear Regression", "Random Forest", "Gradient Boosting"],
        index=1
    )
    test_size = st.sidebar.slider("Test size ratio", 0.1, 0.4, 0.2)
    sim_percent = st.sidebar.slider("Simulation increase (%)", 0, 100, 10)

    X = df_mod[numeric_cols]
    y = df_mod[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if model_choice == "Linear Regression":
        model = LinearRegression()
    elif model_choice == "Random Forest":
        model = RandomForestRegressor(random_state=42, n_estimators=200)
    else:
        model = GradientBoostingRegressor(random_state=42)

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = compute_metrics(y_test, preds)

    st.subheader("📊 Model Performance (Selected Model)")
    metrics_df = pd.DataFrame({
        "Metric": ["R²", "RMSE", "MAE", "MAPE (%)"],
        "Value": [
            f"{metrics['R2']:.3f}" if not np.isnan(metrics['R2']) else "N/A",
            f"{metrics['RMSE']:.3f}" if not np.isnan(metrics['RMSE']) else "N/A",
            f"{metrics['MAE']:.3f}" if not np.isnan(metrics['MAE']) else "N/A",
            f"{metrics['MAPE']:.2f}" if not np.isnan(metrics['MAPE']) else "N/A"
        ]
    })
    st.table(metrics_df)

    st.subheader("📈 Actual vs Predicted IMR")
    fig_cmp, ax_cmp = plt.subplots(figsize=(8, 6))
    ax_cmp.scatter(y_test, preds, alpha=0.7)
    ax_cmp.set_xlabel("Actual IMR")
    ax_cmp.set_ylabel("Predicted IMR")
    ax_cmp.set_title(f"Predicted vs Actual ({model_choice})")
    ax_cmp.grid(True)
    st.pyplot(fig_cmp)

    if model_choice in ["Random Forest", "Gradient Boosting"]:
        st.subheader("🏆 Top Influential Features")
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            "Feature": numeric_cols,
            "Importance": importances
        }).sort_values("Importance", ascending=False)
        st.dataframe(imp_df.head(10))

        fig_imp, ax_imp = plt.subplots(figsize=(9, 5))
        sns.barplot(data=imp_df.head(10), x="Importance", y="Feature", ax=ax_imp)
        ax_imp.set_title(f"Top 10 Features ({model_choice})")
        st.pyplot(fig_imp)

    st.subheader("🧠 What-if Scenario Simulator")
    selected_feature = st.selectbox("Select a resource feature to simulate:", numeric_cols)
    st.write(f"Increase **{selected_feature}** by **{sim_percent}%** in test data and observe IMR change.")

    sim_data = X_test.copy()
    sim_data[selected_feature] = sim_data[selected_feature] * (1 + sim_percent / 100)
    sim_preds = model.predict(sim_data)
    improvement = preds.mean() - sim_preds.mean()

    if improvement > 0:
        st.success(f"✅ Average predicted IMR decreases by **{improvement:.2f}** points.")
    else:
        st.warning("⚠️ No significant improvement in IMR detected for this change.")

# ------------------------------------------------------------
# PAGE 6: MODEL COMPARISON (LR vs RF vs GB)
# ------------------------------------------------------------
def page_model_comparison(df, data_path):
    st.title("📊 Model Comparison: Linear vs Random Forest vs Gradient Boosting")

    df_mod = df.replace("*", np.nan).copy()
    for col in df_mod.columns:
        converted = pd.to_numeric(df_mod[col], errors="coerce")
        if converted.notna().sum() > 0:
            df_mod[col] = converted

    target_col = find_imr_column(df_mod.columns)
    if not target_col:
        st.error("Could not automatically detect Infant Mortality Rate column.")
        return

    df_mod[target_col] = pd.to_numeric(df_mod[target_col], errors="coerce")

    numeric_cols = df_mod.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col]

    if len(numeric_cols) < 3:
        st.error("Not enough numeric features for model comparison.")
        return

    df_mod = df_mod.dropna(subset=numeric_cols + [target_col])

    st.markdown("""
    This page compares **three models** on the same data split:
    - Linear Regression  
    - Random Forest Regressor  
    - Gradient Boosting Regressor  

    using metrics: **R², RMSE, MAE, MAPE**.
    """)

    test_size = st.slider("Test size ratio", 0.1, 0.4, 0.2, key="cmp_test_size")

    features = st.multiselect(
        "Select features to include in comparison:",
        options=numeric_cols,
        default=numeric_cols
    )

    if len(features) < 1:
        st.warning("Please select at least one feature for comparison.")
        return

    X = df_mod[features]
    y = df_mod[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=200),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    trained_models = {}

    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        metrics = compute_metrics(y_test, preds)
        results[name] = metrics
        trained_models[name] = m

    st.subheader("📋 Model Performance Comparison")

    rows = []
    for name, m in results.items():
        rows.append({
            "Model": name,
            "R²": f"{m['R2']:.3f}" if not np.isnan(m['R2']) else "N/A",
            "RMSE": f"{m['RMSE']:.3f}" if not np.isnan(m['RMSE']) else "N/A",
            "MAE": f"{m['MAE']:.3f}" if not np.isnan(m['MAE']) else "N/A",
            "MAPE (%)": f"{m['MAPE']:.2f}" if not np.isnan(m['MAPE']) else "N/A"
        })
    perf_df = pd.DataFrame(rows).set_index("Model")
    st.table(perf_df)

    st.subheader("📌 Feature Importance Comparison (Top Features)")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    lr_scaled = LinearRegression()
    lr_scaled.fit(X_train_scaled, y_train)
    lr_coefs = np.abs(lr_scaled.coef_)

    rf_model = trained_models["Random Forest"]
    gb_model = trained_models["Gradient Boosting"]

    imp_df = pd.DataFrame({
        "Feature": features,
        "Linear_Weight": lr_coefs,
        "RF_Importance": rf_model.feature_importances_,
        "GB_Importance": gb_model.feature_importances_,
    })

    for col in ["Linear_Weight", "RF_Importance", "GB_Importance"]:
        s = imp_df[col].sum()
        if s > 0:
            imp_df[col] = imp_df[col] / s

    imp_df["Average"] = imp_df[["Linear_Weight", "RF_Importance", "GB_Importance"]].mean(axis=1)
    top_n = st.slider("Number of top features to display", 3, min(15, len(features)), 10)
    top_imp = imp_df.sort_values("Average", ascending=False).head(top_n).drop(columns=["Average"])

    st.write("### 📋 Top Features by Importance (Normalized)")
    st.dataframe(top_imp.round(3))

    st.write("### 📊 Feature Importance Bar Chart (Grouped)")

    melted = top_imp.melt(
        id_vars="Feature",
        value_vars=["Linear_Weight", "RF_Importance", "GB_Importance"],
        var_name="Model",
        value_name="Importance"
    )

    fig = px.bar(
        melted,
        x="Feature",
        y="Importance",
        color="Model",
        barmode="group",
        title="Feature Importance Comparison Across Models"
    )
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# PAGE 7: FUTURE FORECAST & REQUIREMENT SIMULATOR
# ------------------------------------------------------------
def page_future_forecast(df, data_path):
    st.title("🔮 Healthcare Resource Forecast & Requirement Simulator")

    st.markdown("""
    This module forecasts **future IMR trends** and estimates how improvements in healthcare
    resources (doctors, hospitals, literacy, sanitation, etc.) may influence outcomes.
    """)

    df_mod = df.replace("*", np.nan).copy()
    for col in df_mod.columns:
        converted = pd.to_numeric(df_mod[col], errors="coerce")
        if converted.notna().sum() > 0:
            df_mod[col] = converted

    numeric_cols = df_mod.select_dtypes(include=np.number).columns.tolist()
    if not numeric_cols:
        st.error("No numeric columns available for forecasting.")
        return

    target_var = st.selectbox("Select target variable (e.g., IMR):", options=numeric_cols)
    feat_candidates = [c for c in numeric_cols if c != target_var]
    if not feat_candidates:
        st.error("Not enough features for forecasting.")
        return

    years_to_predict = st.slider("Years to forecast", 1, 10, 5)
    predictors = st.multiselect("Resource indicators (features)", feat_candidates, default=feat_candidates[:4])

    if len(predictors) < 1:
        st.warning("Select at least one feature.")
        return

    df_clean = df_mod[predictors + [target_var]].dropna()
    if df_clean.shape[0] < 5:
        st.error("Not enough valid rows after cleaning for model training.")
        return

    X = df_clean[predictors].values
    y = df_clean[target_var].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LinearRegression()
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)

    st.subheader("📐 Model Fit on Historical Data")
    col1, col2, col3 = st.columns(3)
    col1.metric("R²", f"{r2:.3f}")
    col2.metric("MAE", f"{mae:.3f}")
    col3.metric("MSE", f"{mse:.3f}")

    st.subheader("📈 Future Forecast Simulation")

    growth_rate = st.slider("Average annual improvement in resource indicators (%)", 1, 15, 5)

    base_values = df_clean[predictors].mean().values
    future_rows = []
    for i in range(1, years_to_predict + 1):
        improved = base_values * ((1 + growth_rate / 100) ** i)
        future_rows.append(improved)

    future_data = pd.DataFrame(future_rows, columns=predictors)
    future_scaled = scaler.transform(future_data.values)
    future_predictions = model.predict(future_scaled)

    start_year = st.number_input("Start forecast year", min_value=2020, max_value=2100, value=2025, step=1)
    years = np.arange(start_year, start_year + years_to_predict)

    forecast_df = pd.DataFrame({
        "Year": years,
        f"Predicted_{target_var}": future_predictions
    })

    st.write("### 📊 Forecasted Values")
    st.dataframe(forecast_df.round(2))

    st.subheader("🏥 Estimated Resource Requirements (Heuristic)")
    req_df = pd.DataFrame({
        "Year": years,
        "Doctors_Needed_Index": (forecast_df[f"Predicted_{target_var}"].max() - forecast_df[f"Predicted_{target_var}"]) * 10,
        "Hospitals_Needed_Index": (forecast_df[f"Predicted_{target_var}"].max() - forecast_df[f"Predicted_{target_var}"]) * 3,
        "Beds_Needed_Index": (forecast_df[f"Predicted_{target_var}"].max() - forecast_df[f"Predicted_{target_var}"]) * 25,
    }).round(1)

    st.dataframe(req_df)

    fig, ax1 = plt.subplots()
    ax1.plot(forecast_df["Year"], forecast_df[f"Predicted_{target_var}"], marker="o")
    ax1.set_xlabel("Year")
    ax1.set_ylabel(target_var)
    ax1.set_title(f"{target_var} Forecast vs Time")
    ax1.grid(True)
    st.pyplot(fig)

    st.markdown("""
    ✅ Interpretation:
    - As healthcare resources improve each year (based on chosen growth rate),
    - The model forecasts how the target indicator (e.g., IMR) may trend,
    - Resource requirement indices provide a **relative signal** of how much effort is needed across years.
    """)

# ------------------------------------------------------------
# PAGE 8: STATEWISE COMPARISON
# ------------------------------------------------------------
def page_state_comparison(df, data_path):
    st.title("📈 Statewise Comparisons")

    state_col = "States/UTs" if "States/UTs" in df.columns else df.columns[0]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if not numeric_cols:
        st.error("No numeric columns available for comparison.")
        return

    metric = st.selectbox("Select Metric", numeric_cols)
    df_state = df.copy()
    df_state = df_state.replace("*", None).dropna(subset=[metric])
    df_state[metric] = pd.to_numeric(df_state[metric], errors="coerce")
    df_state = df_state.dropna(subset=[metric])

    if df_state.empty:
        st.warning("No valid data for selected metric.")
        return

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

# ------------------------------------------------------------
# PAGE 9: BUSINESS INSIGHTS
# ------------------------------------------------------------
def page_business_insights(df, data_path):
    st.title("💼 Business Insights and Policy Recommendations")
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

# ------------------------------------------------------------
# MAIN APP ROUTER
# ------------------------------------------------------------
def main():
    try:
        df, data_path = load_main_dataframe()
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        return

    st.sidebar.title("📌 Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "🏠 Home",
            "📄 Data Overview & Preprocessing",
            "📊 EDA & Visual Insights",
            "💡 Health Opportunity Clustering",
            "🏥 Resource Impact Model",
            "📊 Model Comparison",
            "🔮 Future Forecast & Requirements",
            "📈 Statewise Comparison",
            "💼 Business Insights",
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.write(f"**Dataset:** `{os.path.basename(data_path)}`")

    if page == "🏠 Home":
        page_home(df, data_path)
    elif page == "📄 Data Overview & Preprocessing":
        page_data_overview(df, data_path)
    elif page == "📊 EDA & Visual Insights":
        page_eda(df, data_path)
    elif page == "💡 Health Opportunity Clustering":
        page_health_opportunity(df, data_path)
    elif page == "🏥 Resource Impact Model":
        page_resource_impact(df, data_path)
    elif page == "📊 Model Comparison":
        page_model_comparison(df, data_path)
    elif page == "🔮 Future Forecast & Requirements":
        page_future_forecast(df, data_path)
    elif page == "📈 Statewise Comparison":
        page_state_comparison(df, data_path)
    elif page == "💼 Business Insights":
        page_business_insights(df, data_path)


if __name__ == "__main__":
    main()
