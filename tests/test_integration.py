import pytest
from src.data_prep import preprocess, load_data
from src.models_cf import CFRecommender
from src.models_content import ContentModel
from src.hybrid_model import HybridRecommender

def test_i01_preprocessing_to_als():
    train, _ = load_data()
    df = preprocess(train.head(50))
    cf = CFRecommender(factors=8, iterations=2)
    cf.fit(df)
    assert cf.model.user_factors is not None

def test_i02_preprocessing_to_lightgbm():
    train, _ = load_data()
    df = preprocess(train.head(50))
    from src.data_prep import PRODUCT_COLS
    for p in PRODUCT_COLS: # dummy variance
        df.loc[0, p] = 1
        df.loc[1, p] = 0
        df.loc[2, p] = 1
        df.loc[3, p] = 0
    content = ContentModel()
    content.fit(df)
    assert len(content.models) > 0

def test_i03_hybrid_pipeline():
    train, _ = load_data()
    df = preprocess(train.head(50))
    # dummy variance
    from src.data_prep import PRODUCT_COLS
    for p in PRODUCT_COLS:
        df.loc[0, p] = 1
        df.loc[1, p] = 0
        df.loc[2, p] = 1
        df.loc[3, p] = 0
        df.loc[2, p] = 1
        df.loc[3, p] = 0
        
    cf = CFRecommender(factors=8, iterations=2)
    cf.fit(df)
    content = ContentModel()
    content.fit(df)
    
    hybrid = HybridRecommender(cf, content, alpha=0.5)
    scores = hybrid.recommend_for_df(df)
    assert scores.shape == (50, 21)
