from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="API to predict customer churn using Random Forest",
    version="1.0"
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "random_forest_churn.pkl")


class Customer(BaseModel):
    tenure: int = Field(ge=0, le=100)


@app.get("/")
def home():
    return {
        "message": "Telco Customer Churn Prediction API is running"
    }


@app.get("/predict/{tenure}")
def predict_churn(tenure: int):

    if tenure < 0 or tenure > 100:
        raise HTTPException(
            status_code=400,
            detail="Tenure must be between 0 and 100 months"
        )

    return generate_prediction(tenure)


@app.post("/predict")
def predict_customer(customer: Customer):

    result = generate_prediction(customer.tenure)

    return {
        "message": "Prediction generated successfully",
        **result
    }


def generate_prediction(tenure):

    input_data = pd.DataFrame({
        "tenure": [tenure]
    })

    prediction = model.predict(input_data)

    probabilities = model.predict_proba(input_data)

    churn_index = list(model.classes_).index("Yes")

    churn_probability = probabilities[0][churn_index]

    return {
        "tenure": tenure,
        "prediction": str(prediction[0]),
        "churn_probability": round(float(churn_probability), 3)
    }