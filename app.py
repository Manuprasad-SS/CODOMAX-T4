import glob
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #EEF3FA 0%, #F7FAFF 55%, #EBF1F8 100%);
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    .glass-card {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 6px 20px rgba(30, 58, 138, 0.06);
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.75rem;
    }
    .hero-price-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F0F6FF 100%);
        border: 1px solid #D6E4FF;
        border-radius: 18px;
        padding: 1.4rem 1.8rem;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .hero-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.2rem;
    }
    .hero-value {
        font-size: 2.7rem;
        font-weight: 800;
        color: #2563EB;
        line-height: 1.1;
    }
    .hero-pill {
        display: inline-block;
        margin-top: 0.5rem;
        background: #DBEAFE;
        color: #1D4ED8;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
    }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1rem;
    }
    .metric-tile {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .metric-tile-label {
        font-size: 0.82rem;
        color: #64748B;
        font-weight: 600;
    }
    .metric-tile-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.2rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%);
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> tuple[pd.DataFrame, str]:
    csv_files = sorted(glob.glob("*.csv"))
    if not csv_files:
        st.error("No CSV dataset found in the project directory.")
        st.stop()
    csv_path = csv_files[0]
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    return df, os.path.basename(csv_path)


@st.cache_resource
def load_model(model_path: str = "house_model.pkl"):
    if not os.path.exists(model_path):
        st.error(
            f"Trained model `{model_path}` not found. Please run `python train_model.py` first."
        )
        st.stop()
    return joblib.load(model_path)


def get_target_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        if col.lower() in {"price", "house_price", "median_house_value", "saleprice"}:
            return col
    return df.columns[0]


@st.cache_data
def evaluate_saved_model(_model, df: pd.DataFrame, target_col: str):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = _model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    return y_test, y_pred, {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def get_feature_importance(_model) -> pd.DataFrame:
    preprocessor = _model.named_steps["preprocessor"]
    regressor = _model.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [name.split("__")[-1].replace("_", " ").title() for name in feature_names]
    coefs = np.abs(regressor.coef_)
    imp_df = pd.DataFrame({"Feature": clean_names, "Importance": coefs})
    return imp_df.sort_values("Importance", ascending=False).head(6)


df, dataset_name = load_dataset()
model = load_model()
target_col = get_target_column(df)
X_all = df.drop(columns=[target_col])
numeric_features = X_all.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_all.select_dtypes(exclude=[np.number]).columns.tolist()
y_test, y_pred, metrics = evaluate_saved_model(model, df, target_col)
importance_df = get_feature_importance(model)

# Top Header
hdr_left, hdr_right = st.columns([3, 1])
with hdr_left:
    st.markdown("## 🏠 House Price Prediction System")
    st.caption(f"Linear Regression Valuation Dashboard • Dataset: `{dataset_name}` ({df.shape[0]} records, {X_all.shape[1]} features)")
with hdr_right:
    st.download_button(
        label="⬇ Export Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=dataset_name,
        mime="text/csv",
        use_container_width=True,
    )

tab_dashboard, tab_analysis, tab_performance = st.tabs(
    ["📊 Prediction Dashboard", "🔍 Data Analysis", "📈 Model Performance"]
)

with tab_dashboard:
    left_col, right_col = st.columns([1.05, 2.15], gap="large")

    with left_col:
        st.markdown('<div class="glass-card"><div class="card-title">Property Details</div>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            input_data = {}
            all_features = list(X_all.columns)
            for col in all_features:
                if col in numeric_features:
                    col_min = int(df[col].min())
                    col_max = int(df[col].max())
                    col_med = int(df[col].median())
                    input_data[col] = st.number_input(
                        label=col.replace("_", " ").title(),
                        min_value=0 if col_min >= 0 else col_min,
                        max_value=max(col_max * 2, col_med + 1),
                        value=col_med,
                        step=1,
                    )
                else:
                    options = sorted(df[col].dropna().unique().tolist())
                    input_data[col] = st.selectbox(
                        label=col.replace("_", " ").title(),
                        options=options,
                    )
            submitted = st.form_submit_button("Predict Price", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Feature Importance Card
        st.markdown('<div class="glass-card"><div class="card-title">Feature Importance</div>', unsafe_allow_html=True)
        fig_imp, ax_imp = plt.subplots(figsize=(4.5, 3.0))
        fig_imp.patch.set_alpha(0.0)
        ax_imp.patch.set_alpha(0.0)
        palette = ["#2563EB", "#0EA5E9", "#14B8A6", "#6366F1", "#F59E0B", "#EC4899"]
        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            palette=palette[: len(importance_df)],
            ax=ax_imp,
        )
        ax_imp.set_xlabel("")
        ax_imp.set_ylabel("")
        ax_imp.spines["top"].set_visible(False)
        ax_imp.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        input_df = pd.DataFrame([input_data])[list(X_all.columns)]
        predicted_price = float(model.predict(input_df)[0])

        st.markdown(
            f"""
            <div class="hero-price-card">
                <div>
                    <div class="hero-label">Predicted House Price</div>
                    <div class="hero-value">{predicted_price:,.0f}</div>
                    <div class="hero-pill">± {metrics['RMSE']:,.0f} RMSE • Linear Regression</div>
                </div>
                <div style="font-size: 3.4rem; opacity: 0.9;">🏡</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="metric-strip">
                <div class="metric-tile">
                    <div class="metric-tile-label">R² Score</div>
                    <div class="metric-tile-value" style="color:#16A34A;">{metrics['R2']:.4f}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-tile-label">MAE</div>
                    <div class="metric-tile-value">{metrics['MAE']:,.0f}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-tile-label">RMSE</div>
                    <div class="metric-tile-value">{metrics['RMSE']:,.0f}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-tile-label">Test Samples</div>
                    <div class="metric-tile-value">{len(y_test)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.markdown('<div class="glass-card"><div class="card-title">Predicted vs Actual Price</div>', unsafe_allow_html=True)
            fig_avp, ax_avp = plt.subplots(figsize=(5, 3.8))
            fig_avp.patch.set_alpha(0.0)
            ax_avp.patch.set_alpha(0.0)
            sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="#2563EB", ax=ax_avp)
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax_avp.plot([min_val, max_val], [min_val, max_val], color="#0EA5E9", linestyle="--", lw=2)
            ax_avp.set_xlabel("Actual Price")
            ax_avp.set_ylabel("Predicted Price")
            ax_avp.spines["top"].set_visible(False)
            ax_avp.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_avp)
            plt.close(fig_avp)
            st.markdown("</div>", unsafe_allow_html=True)

        with c_right:
            st.markdown('<div class="glass-card"><div class="card-title">Residual Analysis</div>', unsafe_allow_html=True)
            residuals = y_test - y_pred
            fig_res, ax_res = plt.subplots(figsize=(5, 3.8))
            fig_res.patch.set_alpha(0.0)
            ax_res.patch.set_alpha(0.0)
            sns.scatterplot(x=y_pred, y=residuals, alpha=0.7, color="#EC4899", ax=ax_res)
            ax_res.axhline(0, color="#64748B", linestyle="--", lw=1.8)
            ax_res.set_xlabel("Predicted Price")
            ax_res.set_ylabel("Residuals")
            ax_res.spines["top"].set_visible(False)
            ax_res.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_res)
            plt.close(fig_res)
            st.markdown("</div>", unsafe_allow_html=True)

with tab_analysis:
    st.markdown('<div class="glass-card"><div class="card-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="glass-card"><div class="card-title">Missing Values</div>', unsafe_allow_html=True)
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Count"]
        st.dataframe(missing_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="glass-card"><div class="card-title">Statistical Summary</div>', unsafe_allow_html=True)
        st.dataframe(df.describe().T, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="glass-card"><div class="card-title">House Price Distribution</div>', unsafe_allow_html=True)
        fig_dist, ax_dist = plt.subplots(figsize=(6, 4))
        sns.histplot(df[target_col], kde=True, bins=30, color="#2563EB", ax=ax_dist)
        ax_dist.set_xlabel(target_col.title())
        ax_dist.set_ylabel("Frequency")
        st.pyplot(fig_dist)
        plt.close(fig_dist)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card"><div class="card-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        corr_matrix = df[numeric_features + [target_col]].corr()
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="Blues", ax=ax_corr)
        st.pyplot(fig_corr)
        plt.close(fig_corr)
        st.markdown("</div>", unsafe_allow_html=True)

with tab_performance:
    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric-tile">
                <div class="metric-tile-label">MAE</div>
                <div class="metric-tile-value">{metrics['MAE']:,.2f}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">MSE</div>
                <div class="metric-tile-value">{metrics['MSE']:,.2f}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">RMSE</div>
                <div class="metric-tile-value">{metrics['RMSE']:,.2f}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">R² Score</div>
                <div class="metric-tile-value" style="color:#16A34A;">{metrics['R2']:.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="glass-card"><div class="card-title">Model Evaluation Summary</div>', unsafe_allow_html=True)
    st.write(
        "The Linear Regression pipeline was trained on 80% of the cleaned dataset and evaluated on the remaining 20% "
        "using `StandardScaler` for numerical features and `OneHotEncoder` for categorical features."
    )
    st.markdown("</div>", unsafe_allow_html=True)
