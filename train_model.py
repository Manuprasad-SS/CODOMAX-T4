import glob
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def find_dataset(directory: str = ".") -> str:
    """Automatically locate the first CSV dataset in the project directory."""
    csv_files = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not csv_files:
        raise FileNotFoundError("No CSV dataset found in the project directory.")
    return csv_files[0]


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load the dataset, print overview, and perform basic cleaning."""
    df = pd.read_csv(csv_path)
    print(f"Dataset loaded: {os.path.basename(csv_path)}")
    print(f"Shape: {df.shape}")
    print("\nColumns and Data Types:")
    print(df.dtypes)
    print("\nMissing Values:")
    print(df.isnull().sum())
    dup_count = df.duplicated().sum()
    print(f"\nDuplicate Records: {dup_count}")

    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Dropped {dup_count} duplicate records.")

    print("\nStatistical Summary:")
    print(df.describe(include="all"))
    return df


def select_target_column(df: pd.DataFrame) -> str:
    """Identify the house price target column from the dataset."""
    for col in df.columns:
        if col.lower() in {"price", "house_price", "median_house_value", "saleprice"}:
            return col
    raise ValueError("Could not automatically identify the target price column.")


def build_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Create preprocessing and Linear Regression pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def main() -> None:
    csv_path = find_dataset(".")
    df = load_and_clean_data(csv_path)

    target_col = select_target_column(df)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"\nTarget Column: {target_col}")
    print(f"Numerical Features: {numeric_features}")
    print(f"Categorical Features: {categorical_features}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Evaluation Summary ---")
    print(f"MAE  : {mae:,.2f}")
    print(f"MSE  : {mse:,.2f}")
    print(f"RMSE : {rmse:,.2f}")
    print(f"R2   : {r2:.4f}")

    model_path = "house_model.pkl"
    joblib.dump(pipeline, model_path)
    print(f"\nSaved trained pipeline to {model_path}")

    # Generate evaluation plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=y_test, y=y_pred, ax=axes[0], alpha=0.7, color="#1f4e78")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    axes[0].set_title("Actual vs Predicted House Price")
    axes[0].set_xlabel("Actual Price")
    axes[0].set_ylabel("Predicted Price")

    residuals = y_test - y_pred
    sns.scatterplot(x=y_pred, y=residuals, ax=axes[1], alpha=0.7, color="#2e7d32")
    axes[1].axhline(0, color="r", linestyle="--", lw=2)
    axes[1].set_title("Residual Plot")
    axes[1].set_xlabel("Predicted Price")
    axes[1].set_ylabel("Residuals")

    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
