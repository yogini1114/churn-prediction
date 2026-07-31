"""
train_model.py
---------------
End-to-end training script for the Customer Churn Prediction mini-project.

Steps:
1. Load data/dataset.csv
2. Clean it (handle missing values, fix types)
3. Split into train/test (80/20)
4. Train a Logistic Regression classifier
5. Evaluate (accuracy, precision, recall, confusion matrix)
6. Save the trained pipeline (model + preprocessing) to model.pkl

Run:
    python train_model.py
"""

import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/dataset.csv"
MODEL_PATH = "model.pkl"

NUMERIC_FEATURES = ["age", "tenure_months", "monthly_charges"]
CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "tech_support",
    "payment_method",
]
TARGET = "churn"


def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # --- Basic type conversion ---
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")

    # --- Handle missing values ---
    # Numeric: fill with median (robust to outliers, simple for interns to understand)
    for col in NUMERIC_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Categorical: fill with mode (most frequent value)
    for col in CATEGORICAL_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    # Drop rows with a missing target (can't train/evaluate on those)
    df = df.dropna(subset=[TARGET])

    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    return pipeline


def main():
    print("Loading and cleaning data...")
    df = load_and_clean_data(DATA_PATH)
    print(f"  {len(df)} rows after cleaning")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df[TARGET] == "Yes").astype(int)  # 1 = churn, 0 = no churn

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")

    print("Training Logistic Regression model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"  Accuracy:  {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print("  Confusion matrix (rows=actual, cols=predicted, order=[No, Yes]):")
    print(cm)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm.tolist(),
        "test_size": len(X_test),
    }

    artifact = {
        "pipeline": pipeline,
        "metrics": metrics,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)

    print(f"Saved trained model + metrics to {MODEL_PATH}")


if __name__ == "__main__":
    main()
