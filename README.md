# Zimnat Insurance Hybrid Recommender System

This repository contains the codebase for the hybrid recommender system designed for Zimnat Insurance Limited in Zimbabwe. It combines an **Alternating Least Squares (ALS)** collaborative filtering module with a **LightGBM** content-based filtering module to provide personalized insurance product recommendations.

## Project Structure

- `api/`: FastAPI application exposing the RESTful recommendation endpoint.
- `dashboard/`: Streamlit interactive dashboard for monitoring recommendations and model explainability.
- `data/`: Preprocessed dataset and feature matrices.
- `models/`: Serialized model artifacts (`user_factors.npz`, `item_factors.npz`, `lgbm_model.pkl`).
- `notebooks/`: Jupyter notebooks for exploratory data analysis (EDA) and experimental modeling.
- `src/`: Core Python modules for data preparation, model training, hybrid blending, and evaluation.
- `tests/`: Automated test suite (unit, integration, and API tests).

## Setup Instructions

### 1. Create a Virtual Environment

It is recommended to use Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Models

Run the training pipeline to parse the dataset, split the validation set, and train both the ALS and LightGBM models. This will generate the `.pkl` model artifacts inside the `models/` directory.

```bash
python -m src.train_pipeline
```

### 4. Start the API Server

The FastAPI backend handles the scoring and recommendation logic via the `/predict` endpoint.

```bash
uvicorn api.main:app --reload --port 8000
```
API Documentation will be available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 5. Start the Streamlit Dashboard

In a separate terminal (with the virtual environment activated), launch the monitoring dashboard:

```bash
streamlit run dashboard/streamlit_app.py
```
The dashboard will be available at [http://localhost:8501](http://localhost:8501).

## Testing

To verify the integrity of the models and API:

```bash
pytest tests/
```

This will run the unit tests, integration tests, and API validation tests.
