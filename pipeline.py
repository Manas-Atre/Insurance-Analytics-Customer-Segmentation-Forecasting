"""End-to-end insurance analytics pipeline.

The pipeline keeps the original ForseAI task's main themes:
EDA, feature selection, supervised ML, feature importance, ARIMA forecasting,
K-Means segmentation, and a Plotly/Dash dashboard.

The supervised-learning section uses a meaningful binary target derived from
claim amount (above/below the median) because the source task treated a
continuous claim amount as a classification target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.tsa.arima.model import ARIMA


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "insurance_data_sample.csv"
OUTPUT = ROOT / "outputs"
FIGURES = OUTPUT / "figures"
REPORTS = OUTPUT / "reports"


def prepare_dirs() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = [
        "Customer Name", "Car_id", "Date", "Gender", "Annual Income",
        "Price ($)", "Amount_paid_for_insurance", "Claim amount", "Phone"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=required).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()

    return df


def make_eda(df: pd.DataFrame) -> None:
    numeric = df.select_dtypes(include="number").columns.tolist()

    if numeric:
        df[numeric].hist(figsize=(10, 8))
        plt.tight_layout()
        plt.savefig(FIGURES / "numeric_distributions.png", dpi=150)
        plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Amount_paid_for_insurance",
        y="Claim amount",
        hue="Gender",
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "claim_vs_insurance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Annual Income",
        y="Amount_paid_for_insurance",
        hue="Gender",
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "income_vs_insurance.png", dpi=150)
    plt.close()


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    work = df.copy()

    # Avoid using identifiers/contact fields as predictive features.
    work["date_ordinal"] = work["Date"].map(pd.Timestamp.toordinal)
    work["Gender_code"] = work["Gender"].astype("category").cat.codes

    feature_cols = [
        "Car_id",
        "Annual Income",
        "Price ($)",
        "Amount_paid_for_insurance",
        "date_ordinal",
        "Gender_code",
    ]

    X = work[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # Make the classification objective explicit and reproducible.
    threshold = float(work["Claim amount"].median())
    y = (work["Claim amount"] >= threshold).astype(int)
    return X, y


def train_models(X: pd.DataFrame, y: pd.Series) -> dict:
    selector = SelectKBest(score_func=f_classif, k=min(5, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    selected = X.columns[selector.get_support()].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X[selected],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if y.nunique() > 1 else None,
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=42
        ),
        "SVC": SVC(kernel="rbf", random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, zero_division=0
            ),
        }

    rf = models["Random Forest"]
    importance = pd.DataFrame({
        "feature": selected,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)

    return {"selected_features": selected, "results": results}


def forecast(df: pd.DataFrame) -> pd.Series:
    series = (
        df.set_index("Date")["Amount_paid_for_insurance"]
        .sort_index()
        .resample("D")
        .mean()
        .interpolate()
        .dropna()
    )

    if len(series) < 20:
        return pd.Series(dtype=float)

    fitted = ARIMA(series, order=(2, 1, 1)).fit()
    prediction = fitted.forecast(steps=15)
    prediction.name = "forecast"
    prediction.to_csv(REPORTS / "insurance_payment_forecast.csv")
    return prediction


def cluster_customers(df: pd.DataFrame) -> pd.DataFrame:
    features = df[["Annual Income", "Price ($)", "Amount_paid_for_insurance"]].copy()
    scaled = StandardScaler().fit_transform(features)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    result = df.copy()
    result["cluster"] = model.fit_predict(scaled)

    profiles = (
        result.groupby("cluster")[[
            "Annual Income", "Price ($)", "Amount_paid_for_insurance", "Claim amount"
        ]]
        .mean()
        .round(2)
    )
    profiles.to_csv(REPORTS / "cluster_profiles.csv")

    result.to_csv(REPORTS / "customer_segments.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=result,
        x="Price ($)",
        y="Amount_paid_for_insurance",
        hue="cluster",
        palette="tab10",
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "customer_segments.png", dpi=150)
    plt.close()

    return result


def run(data_path: Path) -> None:
    prepare_dirs()
    df = load_and_clean(data_path)
    make_eda(df)

    X, y = build_features(df)
    ml_results = train_models(X, y)
    forecast_result = forecast(df)
    segmented = cluster_customers(df)

    summary = {
        "rows_after_cleaning": int(len(df)),
        "columns": list(df.columns),
        "selected_features": ml_results["selected_features"],
        "model_accuracy": {
            k: v["accuracy"] for k, v in ml_results["results"].items()
        },
        "forecast_points": int(len(forecast_result)),
        "clusters": int(segmented["cluster"].nunique()),
    }

    (REPORTS / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the insurance analytics pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to insurance_data_sample.csv",
    )
    args = parser.parse_args()
    run(args.data)


if __name__ == "__main__":
    main()
