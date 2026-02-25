import joblib
import pandas as pd
import shap
import numpy as np

MODEL_PATH = "models/best_model.pkl"
THRESHOLD = 0.5  # Keep consistent unless you persist optimized threshold

# -----------------------------------------
# Load Pipeline
# -----------------------------------------
pipeline = joblib.load(MODEL_PATH)

model = pipeline.named_steps["classifier"]
preprocessor = pipeline.named_steps["preprocessing"]

# -----------------------------------------
# Choose SHAP Explainer Dynamically
# -----------------------------------------
if hasattr(model, "get_booster"):  # XGBoost
    explainer = shap.TreeExplainer(model)
else:
    explainer = shap.Explainer(model)


# -----------------------------------------
# Feature Explanation Dictionary
# -----------------------------------------
FEATURE_EXPLANATIONS = {
    "num__loan_percent_income": {
        "positive": "High loan-to-income ratio increases repayment risk.",
        "negative": "Low loan-to-income ratio reduces repayment risk."
    },
    "num__loan_int_rate": {
        "positive": "Higher interest rate indicates elevated credit risk.",
        "negative": "Lower interest rate indicates lower credit risk."
    },
    "num__person_income": {
        "positive": "Higher income improves repayment capacity.",
        "negative": "Lower income reduces repayment capacity."
    },
    "cat__person_home_ownership_RENT": {
        "positive": "Renting status slightly increases financial risk.",
        "negative": "Renting status does not increase financial risk."
    },
    "cat__loan_intent_DEBTCONSOLIDATION": {
        "positive": "Debt consolidation may indicate existing financial strain.",
        "negative": "Loan purpose does not indicate financial stress."
    }
}


# -----------------------------------------
# Basic Prediction
# -----------------------------------------
def predict(application_data: dict):

    df = pd.DataFrame([application_data])

    probability = pipeline.predict_proba(df)[0][1]
    prediction = int(probability >= THRESHOLD)

    return {
        "default_probability": float(round(probability, 4)),
        "prediction": "High Risk" if prediction == 1 else "Low Risk"
    }


# -----------------------------------------
# Prediction With SHAP Explanation
# -----------------------------------------
def predict_with_explanation(application_data: dict):

    df = pd.DataFrame([application_data])

    probability = pipeline.predict_proba(df)[0][1]
    prediction = int(probability >= THRESHOLD)

    # Transform data
    X_transformed = preprocessor.transform(df)
    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # Compute SHAP values (new API safe)
    shap_values = explainer(X_transformed)

    contributions = list(zip(feature_names, shap_values.values[0]))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    human_readable_reasons = []

    for feature, value in contributions[:3]:

        if feature in FEATURE_EXPLANATIONS:
            explanation_type = "positive" if value > 0 else "negative"
            sentence = FEATURE_EXPLANATIONS[feature][explanation_type]
        else:
            direction = "increases" if value > 0 else "reduces"
            clean_name = feature.replace("num__", "").replace("cat__", "")
            sentence = f"{clean_name} {direction} predicted default risk."

        human_readable_reasons.append(sentence)

    return {
        "default_probability": float(round(probability, 4)),
        "prediction": "High Risk" if prediction == 1 else "Low Risk",
        "risk_explanation": human_readable_reasons
    }