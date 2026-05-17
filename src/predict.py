from fastapi import FastAPI
from pydantic import BaseModel
import mlflow.sklearn
import pandas as pd
import joblib

model = joblib.load("model.pkl")

app = FastAPI(title="Churn Prediction API")

class CustomerData(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: int
    PhoneService: int
    MultipleLines: int
    InternetService: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    Contract: int
    PaperlessBilling: int
    PaymentMethod: int
    MonthlyCharges: float
    TotalCharges: float

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: CustomerData):
    df = pd.DataFrame([customer.model_dump()])
    prediction = model.predict(df)[0]
    probas = model.predict_proba(df)
    proba = probas[0][1] if probas.shape[1] > 1 else probas[0][0]
    
    return {
        "churn": bool(prediction),
        "churn_probability": round(float(proba), 4)
    }