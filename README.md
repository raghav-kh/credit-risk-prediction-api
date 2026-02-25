#  Credit Risk Prediction API

Production-ready machine learning API for credit default prediction with cost-sensitive threshold optimization and SHAP-based explainability.

## Data Available at: https://www.kaggle.com/datasets/laotse/credit-risk-dataset
---


##  Overview

This project implements an end-to-end credit risk scoring system:

- Multi-model training (Logistic Regression, Random Forest, XGBoost)
- Cost-sensitive threshold optimization
- Automated best model selection (ROC-AUC based)
- SHAP explainability for individual predictions
- FastAPI-based inference service
- Dockerized for reproducible deployment

The system predicts whether a loan applicant is **High Risk** or **Low Risk** and provides human-readable explanations for risk drivers.

---

##  Architecture


Client (Postman / Swagger)
↓
FastAPI (api.py)
↓
Prediction Service (predictor.py)
↓
Sklearn Pipeline (Preprocessing + SMOTE)
↓
Best ML Model (Auto-selected)
↓
SHAP Explainability
↓
JSON Response


---

##  Project Structure


credit-risk-api/
│
├── src/
│ ├── api.py # FastAPI app
│ ├── config.py # Separating columns in data
│ ├── data_loader.py # raw data to data frame 
│ ├── preprocessing.py # split data + pipeline logic
│ ├── predictor.py # Inference + SHAP logic
│ ├── schema.py # Pydantic request schema
│ ├── train.py # Model training pipeline
│ ├── explain.py # Model explainability script
│
├── models/
│ └── best_model.pkl # Saved best model
│
├── data/
│ └── raw/
│
├── Dockerfile
├── requirements.txt
└── README.md


---

##  Machine Learning Pipeline

### Models Evaluated
- Logistic Regression
- Random Forest
- XGBoost

### Techniques Used
- SMOTE for class imbalance
- Cost-based threshold optimization
- ROC-AUC model selection
- SHAP explainability

The best-performing model is automatically selected and saved.

---

### Health Check

GET /health

### Basic Prediction

POST /predict

### Prediction with Explainability

POST /predict-with-explanation

### Example Request

```json
{
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "loan_intent": "DEBTCONSOLIDATION",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.25,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 5
}

Example Response
{
  "default_probability": 0.73,
  "prediction": "High Risk",
  "risk_explanation": [
    "High loan-to-income ratio increases repayment risk.",
    "Higher interest rate indicates elevated credit risk.",
    "Debt consolidation may indicate existing financial strain."
  ]
}
@ Docker Setup
Build Image
docker build -t credit-risk-api .
Run Container
docker run -p 8000:8000 credit-risk-api

API available at:
http://localhost:8000/docs

## Local Setup
1 Create Virtual Environment
python -m venv venv
source venv/bin/activate  (Linux/Mac)
venv\Scripts\activate     (Windows)

2 Install Dependencies
pip install -r requirements.txt

3 Train Model
python src/train.py

4 Run API
uvicorn src.api:app --reload

# Key Features
Cost-sensitive classification
Model-agnostic SHAP explainability
Human-readable risk explanations
Production-ready API structure
Dockerized deployment
Clean modular architecture