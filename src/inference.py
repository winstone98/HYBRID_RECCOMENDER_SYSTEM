import joblib
import pandas as pd
from .config import MODEL_DIR
from .data_prep import PRODUCT_COLS, preprocess
from .models_cf import CFRecommender
from .models_content import ContentModel
from .hybrid_model import HybridRecommender

def load_hybrid():
    cf = joblib.load(MODEL_DIR / "cf_model.pkl")
    content = ContentModel.load(MODEL_DIR / "content_model.pkl")
    cfg = joblib.load(MODEL_DIR / "hybrid_config.pkl")
    return HybridRecommender(cf_model=cf, content_model=content, alpha=cfg["alpha"])

def predict_for_customers(df: pd.DataFrame, top_k: int = 5):
    hybrid = load_hybrid()
    df_proc = preprocess(df)
    scores = hybrid.recommend_for_df(df_proc)
    results = {}
    for cid, row in scores.iterrows():
        ranked = row.sort_values(ascending=False).head(top_k)
        results[cid] = ranked.to_dict()
    return results