from fastapi import FastAPI, HTTPException
from schema import LoanApplication
from predictor import predict, predict_with_explanation

app = FastAPI(
    title="Credit Risk Prediction API",
    description="Production-ready ML API for credit default prediction with explainable AI support.",
    version="1.0.0"
)


# -----------------------------------------
# Health Check
# -----------------------------------------
@app.get("/health", tags=["System"])
def health_check():
    return {"status": "API is running"}


# -----------------------------------------
# Basic Prediction Endpoint
# -----------------------------------------
@app.post("/predict", tags=["Prediction"])
def predict_risk(application: LoanApplication):
    try:
        result = predict(application.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -----------------------------------------
# Prediction With Explanation Endpoint
# -----------------------------------------
@app.post("/predict-with-explanation", tags=["Explainability"])
def predict_risk_explain(application: LoanApplication):
    try:
        result = predict_with_explanation(application.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))