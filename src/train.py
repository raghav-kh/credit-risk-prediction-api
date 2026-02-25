import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from data_loader import load_data
from preprocessing import split_data, build_preprocessing_pipeline
from config import TARGET_COLUMN, RANDOM_STATE


# ---------------------------------------------------
# Threshold Optimization (Cost-Based)
# ---------------------------------------------------

def optimize_cost(y_test, y_prob, fn_cost=100000, fp_cost=10000):
    thresholds = np.linspace(0.01, 0.99, 100)

    best_threshold = 0.5
    min_cost = float("inf")

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)

        fp = np.sum((y_test == 0) & (y_pred == 1))
        fn = np.sum((y_test == 1) & (y_pred == 0))

        total_cost = (fn * fn_cost) + (fp * fp_cost)

        if total_cost < min_cost:
            min_cost = total_cost
            best_threshold = t

    return best_threshold, min_cost


# ---------------------------------------------------
# Model Evaluation
# ---------------------------------------------------

def evaluate_model(name, pipeline, X_test, y_test):

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)

    threshold, cost = optimize_cost(y_test, y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n===== {name} =====")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Optimal Threshold: {threshold:.4f}")
    print(f"Minimum Cost: {cost}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return {
        "name": name,
        "pipeline": pipeline,
        "roc_auc": roc_auc,
        "threshold": threshold,
        "cost": cost
    }


# ---------------------------------------------------
# Main Training Function
# ---------------------------------------------------

def train():

    print("Loading dataset...")
    df = load_data("data/raw/credit_risk_dataset.csv")

    numeric_features = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    numeric_features.remove(TARGET_COLUMN)

    categorical_features = df.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor = build_preprocessing_pipeline(
        numeric_features,
        categorical_features
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            random_state=RANDOM_STATE,
            eval_metric="logloss"
        )
    }

    results = []

    for name, model in models.items():

        pipeline = ImbPipeline(steps=[
            ("preprocessing", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        result = evaluate_model(name, pipeline, X_test, y_test)
        results.append(result)

    # ---------------------------------------------------
    # Select Best Model (Highest ROC-AUC)
    # ---------------------------------------------------

    best_model = max(results, key=lambda x: x["roc_auc"])

    print("\n==============================")
    print(" BEST MODEL:", best_model["name"])
    print("ROC-AUC:", best_model["roc_auc"])
    print("Threshold:", best_model["threshold"])
    print("==============================")

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model["pipeline"], "models/best_model.pkl")

    print("\nModel saved to models/best_model.pkl")
    print("Training complete.")


if __name__ == "__main__":
    train()