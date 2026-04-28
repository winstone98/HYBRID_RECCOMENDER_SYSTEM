import pytest
from fastapi.testclient import TestClient
from api.main import app, API_TOKEN

client = TestClient(app)

def test_a01_recommend():
    req_data = {
        "customers": [{
            "ID": "TEST1",
            "join_date": "01/01/2020",
            "sex": "M",
            "marital_status": "M",
            "birth_year": 1980,
            "branch_code": "001",
            "occupation_code": "001",
            "occupation_category_code": "001",
            "products_owned": {"P5DA": 1}
        }],
        "top_k": 3
    }
    resp = client.post("/predict", json=req_data, headers={"Authorization": f"Bearer {API_TOKEN}"})
    assert resp.status_code == 200
    assert "recommendations" in resp.json()

def test_a02_invalid_auth():
    req_data = {
        "customers": [],
        "top_k": 3
    }
    resp = client.post("/predict", json=req_data, headers={"Authorization": "Bearer WRONG"})
    assert resp.status_code == 401

def test_a03_invalid_schema():
    # Missing required fields
    req_data = {
        "customers": [{
            "ID": "TEST1"
        }]
    }
    resp = client.post("/predict", json=req_data, headers={"Authorization": f"Bearer {API_TOKEN}"})
    assert resp.status_code == 422 # Unprocessable Entity

def test_a06_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
