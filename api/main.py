from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import pandas as pd
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from src.data_prep import PRODUCT_COLS
from src.inference import predict_for_customers
from src.config import MODEL_DIR

API_TOKEN = "ZIMNAT_SECRET_2026"

app = FastAPI(
    title="Zimnat Insurance Recommender API",
    version="0.1.0",
)

class CustomerRequest(BaseModel):
    ID: str
    join_date: str
    sex: str
    marital_status: str
    birth_year: int
    branch_code: str
    occupation_code: str
    occupation_category_code: str
    products_owned: Dict[str, int]

class PredictRequest(BaseModel):
    customers: List[CustomerRequest]
    top_k: int = 5

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest, authorization: str = Header(None)):
    if authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    records = []
    for cust in req.customers:
        row = {
            "ID": cust.ID,
            "join_date": cust.join_date,
            "sex": cust.sex,
            "marital_status": cust.marital_status,
            "birth_year": cust.birth_year,
            "branch_code": cust.branch_code,
            "occupation_code": cust.occupation_code,
            "occupation_category_code": cust.occupation_category_code,
        }
        for p in PRODUCT_COLS:
            row[p] = cust.products_owned.get(p, 0)
        records.append(row)

    df = pd.DataFrame(records)
    preds = predict_for_customers(df, top_k=req.top_k)
    return {"recommendations": preds}