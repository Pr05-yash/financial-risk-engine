from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

# 1. Initialize FastAPI App
app = FastAPI(
    title="JP Morgan Grade - Credit Risk & Fraud Analytics API",
    description="Real-time Financial Fraud Detection API using Graph ML & LightGBM",
    version="1.0"
)

# 2. Load the trained model
MODEL_PATH = "fraud_model.pkl"
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully into API!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# 3. Define Input Schema (Pydantic Model)
# Yeh wahi columns hain jo processed dataset me training ke waqt the
class TransactionInput(BaseModel):
    step: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    errorBalanceOrig: float
    errorBalanceDest: float
    source_out_degree: float
    source_in_degree: float
    dest_out_degree: float
    dest_in_degree: float
    type_CASH_OUT: int
    type_DEBIT: int
    type_PAYMENT: int
    type_TRANSFER: int

# 4. Root Endpoint
@app.get("/")
def read_root():
    return {"status": "Healthy", "message": "Financial Fraud Risk Engine is running."}

# 5. Prediction Endpoint
@app.post("/predict")
def predict_fraud(data: TransactionInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded or unavailable.")
    
    try:
        # Input data ko dictionary se DataFrame me convert karein
        input_dict = data.dict()
        input_df = pd.DataFrame([input_dict])
        
        # Make Prediction
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        
        # Risk Category define karein
        risk_category = "LOW"
        if probability > 0.7:
            risk_category = "HIGH"
        elif probability > 0.3:
            risk_category = "MEDIUM"
            
        return {
            "is_fraud_predicted": prediction,
            "fraud_probability": round(probability, 4),
            "risk_level": risk_category,
            "message": "Transaction analyzed successfully."
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction Error: {str(e)}")