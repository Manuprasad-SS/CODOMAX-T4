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
        background: linear-gradient(135deg, #EEF3FA 0%, #F8FAFC 55%, #EBF1F8 100%);
        color: #0F172A;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
        margin: 0 auto;
    }
    /* Native bordered containers styled as clean real-estate cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1 !important;
        border-radius: 16px !important;
        padding: 1.1rem 1.25rem !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    }
    /* High-contrast dark labels for all inputs */
    [data-testid="stWidgetLabel"] p,
    .stNumberInput label,
    .stSelectbox label,
    label {
        color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        opacity: 1 !important;
    }
    .stMarkdown p, .stCaption, h1, h2, h3, h4 {
        color: #0F172A;
    }
    .hero-price-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
        border: 1px solid #BFDBFE;
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    .hero-label {
        font-size: 0.92rem;
        font-weight: 600;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    .hero-value {
        font-size: 2.4rem;
        font-weight: 800;
        color: #1D4ED8;
        line-height: 1.15;
    }
    .hero-pill {
        display: inline-block;
        margin-top: 0.5rem;
        background: #DBEAFE;
        color: #1E40AF;
        font-weight: 600;
        font-size: 0.84rem;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
    }
    .metric-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1rem;
    }
    @media (max-width: 768px) {
        .metric-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .metric-tile {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 14px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .metric-tile-label {
        font-size: 0.82rem;
        color: #475569;
        font-weight: 600;
    }
    .metric-tile-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background: linear-gradient(90deg, #1E40AF 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
    }
    [data-baseweb="tab"] {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: #1D4ED8 !important;
    }
    [data-testid="stTooltipIcon"] svg {
        fill: #475569 !important;
        color: #475569 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_inr(amount: float) -> str:
    """Format a numeric amount with Indian Rupee symbol and Indian digit grouping."""
    negative = amount < 0
    amount = abs(round(amount))
    s = str(int(amount))
    if len(s) <= 3:
        formatted = s
    else:
        last_three = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last_three
    return f"-₹{formatted}" if negative else f"₹{formatted}"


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
    clean_names = [
        name.split("__")[-1].replace("_", " ").title() for name in feature_names
    ]
    coefs = np.abs(regressor.coef_)
    imp_df = pd.DataFrame({"Feature": clean_names, "Importance": coefs})
    return imp_df.sort_values("Importance", ascending=False).head(8)


df, dataset_name = load_dataset()
model = load_model()
target_col = get_target_column(df)
X_all = df.drop(columns=[target_col])
numeric_features = X_all.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_all.select_dtypes(exclude=[np.number]).columns.tolist()
y_test, y_pred, metrics = evaluate_saved_model(model, df, target_col)
importance_df = get_feature_importance(model)

# Header
hdr_left, hdr_right = st.columns([3, 1])
with hdr_left:
    st.markdown("## 🏠 House Price Prediction System")
    st.caption(
        f"Linear Regression Valuation Dashboard • Dataset: `{dataset_name}` "
        f"({df.shape[0]} records, {X_all.shape[1]} features)"
    )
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
    left_col, right_col = st.columns([1.1, 1.9], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Property Details")
            with st.form("prediction_form"):
                input_data = {}

                st.markdown("**Numerical Specifications**")
                num_cols = st.columns(2)
                for idx, col in enumerate(numeric_features):
                    col_min = int(df[col].min())
                    col_max = int(df[col].max())
                    col_med = int(df[col].median())
                    with num_cols[idx % 2]:
                        input_data[col] = st.number_input(
                            label=col.replace("_", " ").title(),
                            min_value=0 if col_min >= 0 else col_min,
                            max_value=max(col_max * 2, col_med + 1),
                            value=col_med,
                            step=1,
                            help=f"Range in dataset: {col_min:,} – {col_max:,}",
                        )

                if categorical_features:
                    st.markdown("**Amenities & Furnishing**")
                    cat_cols = st.columns(2)
                    for idx, col in enumerate(categorical_features):
                        options = sorted(df[col].dropna().unique().tolist())
                        with cat_cols[idx % 2]:
                            input_data[col] = st.selectbox(
                                label=col.replace("_", " ").title(),
                                options=options,
                            )

                submitted = st.form_submit_button(
                    "Predict Price", use_container_width=True
                )

        with st.container(border=True):
            st.subheader("Feature Importance")
            st.caption("Based on absolute Linear Regression model coefficients (|coef|)")
            fig_imp, ax_imp = plt.subplots(figsize=(5.5, 3.6))
            fig_imp.patch.set_alpha(0.0)
            ax_imp.patch.set_alpha(0.0)
            palette = [
                "#1D4ED8",
                "#2563EB",
                "#0EA5E9",
                "#14B8A6",
                "#6366F1",
                "#F59E0B",
                "#EC4899",
                "#8B5CF6",
            ]
            sns.barplot(
                data=importance_df,
                x="Importance",
                y="Feature",
                hue="Feature",
                palette=palette[: len(importance_df)],
                legend=False,
                ax=ax_imp,
            )
            ax_imp.set_xlabel("Absolute Coefficient Magnitude")
            ax_imp.set_ylabel("")
            ax_imp.tick_params(colors="#0F172A", labelsize=9)
            ax_imp.spines["top"].set_visible(False)
            ax_imp.spines["right"].set_visible(False)
            fig_imp.tight_layout()
            st.pyplot(fig_imp, use_container_width=True)
            plt.close(fig_imp)

    with right_col:
        try:
            input_df = pd.DataFrame([input_data])[list(X_all.columns)]
            if input_df.isnull().any().any():
                st.error("Please fill in all property details before predicting.")
            else:
                predicted_price = float(model.predict(input_df)[0])
                formatted_price = format_inr(predicted_price)
                formatted_rmse = format_inr(metrics["RMSE"])

                if submitted:
                    st.success(
                        f"Prediction complete! Estimated house price: **{formatted_price}**"
                    )

                st.markdown(
                    f"""
                    <div class="hero-price-card">
                        <div>
                            <div class="hero-label">Predicted House Price</div>
                            <div class="hero-value">{formatted_price}</div>
                            <div class="hero-pill">± {formatted_rmse} RMSE • Linear Regression</div>
                        </div>
                        <div style="font-size: 3.2rem;">🏡</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        except Exception as exc:
            st.error(f"Could not generate prediction: {exc}")

        st.markdown(
            f"""
            <div class="metric-strip">
                <div class="metric-tile">
                    <div class="metric-tile-label">R² Score</div>
                    <div class="metric-tile-value" style="color:#16A34A;">{metrics['R2']:.4f}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-tile-label">MAE</div>
                    <div class="metric-tile-value">{format_inr(metrics['MAE'])}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-tile-label">RMSE</div>
                    <div class="metric-tile-value">{format_inr(metrics['RMSE'])}</div>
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
            with st.container(border=True):
                st.subheader("Predicted vs Actual Price")
                fig_avp, ax_avp = plt.subplots(figsize=(5, 3.8))
                fig_avp.patch.set_alpha(0.0)
                ax_avp.patch.set_alpha(0.0)
                sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="#2563EB", ax=ax_avp)
                min_val = min(y_test.min(), y_pred.min())
                max_val = max(y_test.max(), y_pred.max())
                ax_avp.plot(
                    [min_val, max_val],
                    [min_val, max_val],
                    color="#0EA5E9",
                    linestyle="--",
                    lw=2,
                )
                ax_avp.set_xlabel("Actual Price (₹)")
                ax_avp.set_ylabel("Predicted Price (₹)")
                ax_avp.spines["top"].set_visible(False)
                ax_avp.spines["right"].set_visible(False)
                fig_avp.tight_layout()
                st.pyplot(fig_avp, use_container_width=True)
                plt.close(fig_avp)

        with c_right:
            with st.container(border=True):
                st.subheader("Residual Analysis")
                residuals = y_test - y_pred
                fig_res, ax_res = plt.subplots(figsize=(5, 3.8))
                fig_res.patch.set_alpha(0.0)
                ax_res.patch.set_alpha(0.0)
                sns.scatterplot(
                    x=y_pred, y=residuals, alpha=0.7, color="#EC4899", ax=ax_res
                )
                ax_res.axhline(0, color="#64748B", linestyle="--", lw=1.8)
                ax_res.set_xlabel("Predicted Price (₹)")
                ax_res.set_ylabel("Residuals (₹)")
                ax_res.spines["top"].set_visible(False)
                ax_res.spines["right"].set_visible(False)
                fig_res.tight_layout()
                st.pyplot(fig_res, use_container_width=True)
                plt.close(fig_res)

with tab_analysis:
    with st.container(border=True):
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader("Missing Values")
            missing_df = df.isnull().sum().reset_index()
            missing_df.columns = ["Column", "Missing Count"]
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

    with col_b:
        with st.container(border=True):
            st.subheader("Statistical Summary")
            st.dataframe(df.describe().T, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("House Price Distribution")
            fig_dist, ax_dist = plt.subplots(figsize=(6, 4))
            sns.histplot(df[target_col], kde=True, bins=30, color="#2563EB", ax=ax_dist)
            ax_dist.set_xlabel(f"{target_col.title()} (₹)")
            ax_dist.set_ylabel("Frequency")
            fig_dist.tight_layout()
            st.pyplot(fig_dist, use_container_width=True)
            plt.close(fig_dist)

    with c2:
        with st.container(border=True):
            st.subheader("Feature Correlation Heatmap")
            corr_matrix = df[numeric_features + [target_col]].corr()
            fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
            sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="Blues", ax=ax_corr)
            fig_corr.tight_layout()
            st.pyplot(fig_corr, use_container_width=True)
            plt.close(fig_corr)

with tab_performance:
    st.markdown(
        f"""
        <div class="metric-strip">
            <div class="metric-tile">
                <div class="metric-tile-label">MAE</div>
                <div class="metric-tile-value">{format_inr(metrics['MAE'])}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">MSE</div>
                <div class="metric-tile-value">{metrics['MSE']:,.0f}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">RMSE</div>
                <div class="metric-tile-value">{format_inr(metrics['RMSE'])}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-tile-label">R² Score</div>
                <div class="metric-tile-value" style="color:#16A34A;">{metrics['R2']:.4f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.subheader("Model Evaluation Summary")
        st.write(
            "The Linear Regression pipeline was trained on 80% of the cleaned dataset and evaluated on the remaining 20% "
            "using `StandardScaler` for numerical features and `OneHotEncoder` for categorical features."
        )
