import pytest
import pandas as pd
import numpy as np
from src.data_prep import preprocess, load_data, PRODUCT_COLS
from src.models_cf import CFRecommender
from src.models_content import ContentModel
from src.hybrid_model import HybridRecommender
from src.metrics import evaluate_ranking

@pytest.fixture(scope="module")
def sample_data():
    train, _ = load_data()
    return train.head(100).copy()

def test_u01_missing_value_imputation(sample_data):
    df = preprocess(sample_data)
    assert df.isnull().sum().sum() == 0

def test_u02_encoding_columns(sample_data):
    df = preprocess(sample_data)
    assert "age_at_join" in df.columns
    for p in PRODUCT_COLS:
        assert df[p].dtype in [int, np.int32, np.int64]

def test_u03_u04_als_factors_shape(sample_data):
    cf = CFRecommender(factors=32, iterations=2)
    df = preprocess(sample_data)
    cf.fit(df)
    users_count = len(df["ID"].unique())
    items_count = len(PRODUCT_COLS)
    assert cf.model.user_factors.shape == (users_count, 32)
    assert cf.model.item_factors.shape == (items_count, 32)

def test_u05_lightgbm_output(sample_data):
    content = ContentModel()
    df = preprocess(sample_data)
    # Make sure we have both classes (0 and 1) for each product to avoid LightGBM errors in tests
    for p in PRODUCT_COLS:
        df.loc[0, p] = 1
        df.loc[1, p] = 0
        df.loc[2, p] = 1
        df.loc[3, p] = 0
    content.fit(df)
    scores = content.predict_proba(df)
    assert scores.shape == (len(df), len(PRODUCT_COLS))

def test_u06_hybrid_blending(sample_data):
    df = preprocess(sample_data)
    for p in PRODUCT_COLS:
        df.loc[0, p] = 1
        df.loc[1, p] = 0
        df.loc[2, p] = 1
        df.loc[3, p] = 0
        
    cf = CFRecommender(factors=32, iterations=2)
    cf.fit(df)
    content = ContentModel()
    content.fit(df)
    
    hybrid = HybridRecommender(cf, content, alpha=0.5)
    scores = hybrid.recommend_for_df(df)
    assert (scores >= 0).all().all() and (scores <= 1).all().all()

def test_u08_metrics_computation():
    score_df = pd.DataFrame({"P1": [0.9], "P2": [0.1]})
    targets = pd.DataFrame({"ID": ["U1"], "target_product": ["P1"]})
    score_df.index = ["U1"]
    metrics = evaluate_ranking(score_df, targets, k_list=[1])
    assert metrics["nDCG"].values[0] == 1.0
