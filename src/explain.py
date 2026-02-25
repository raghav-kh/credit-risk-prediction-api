import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from data_loader import load_data
from preprocessing import split_data
from config import TARGET_COLUMN


MODEL_PATH = "models/best_model.pkl"


def explain():

    print("Loading dataset...")
    df = load_data("data/raw/credit_risk_dataset.csv")
    X_train, X_test, y_train, y_test = split_data(df)

    print("Loading trained model...")
    pipeline = joblib.load(MODEL_PATH)

    preprocessor = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["classifier"]

    print("Transforming test data...")
    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    X_test_transformed = pd.DataFrame(
        X_test_transformed,
        columns=feature_names
    )

    # -----------------------------------------
    # Get predictions
    # -----------------------------------------
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Find correctly predicted default case
    true_positive_indices = np.where(
        (y_test.values == 1) & (y_pred == 1)
    )[0]

    if len(true_positive_indices) == 0:
        print("No correctly predicted default cases found.")
        return

    idx = true_positive_indices[0]
    print("Selected True Positive index:", idx)

    # -----------------------------------------
    # Choose correct SHAP explainer
    # -----------------------------------------

    if hasattr(model, "get_booster"):  # XGBoost
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.Explainer(model, X_test_transformed)

    print("Computing SHAP values...")
    shap_values = explainer(X_test_transformed)

    single_instance = X_test_transformed.iloc[[idx]]
    single_shap = explainer(single_instance)

    # -----------------------------------------
    # Plots
    # -----------------------------------------

    print("Generating waterfall plot...")
    shap.plots.waterfall(single_shap[0])

    print("Generating summary plot...")
    shap.summary_plot(shap_values, X_test_transformed)

    plt.show()


if __name__ == "__main__":
    explain()