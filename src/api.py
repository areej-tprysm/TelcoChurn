
import json
import pandas as pd

from pathlib import Path
from typing import Union
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "models" / "best_model_config.json"

# Load the exported model from the project folder
MODEL_PATH = BASE_DIR / "models" / "docker_model"

import joblib

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
model = joblib.load(MODEL_PATH)

# Load selected threshold
with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

THRESHOLD = config["threshold"]

app = FastAPI(title="Telco Churn Prediction API")


# Customer input fields
class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    SeniorCitizen: int

    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


class BatchInput(BaseModel):
    customers: list[CustomerInput]


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "TelcoChurnBestModel"
    }


@app.post("/predict")
def predict(data: Union[CustomerInput, BatchInput]):

    # Handle single customer or batch
    if isinstance(data, CustomerInput):
        customers = [data]
    else:
        customers = data.customers

    # Convert inputs into DataFrame
    df = pd.DataFrame([
        customer.model_dump()
        for customer in customers
    ])

    # Get churn probabilities
    probabilities = model.predict_proba(df)[:, 1]

    results = []

    for probability in probabilities:
        results.append({
            "churn_probability": round(float(probability), 4),
            "predicted_churn": int(probability >= THRESHOLD)
        })

    return {"predictions": results}

