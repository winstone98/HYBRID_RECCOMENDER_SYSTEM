import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR
from .data_prep import load_data, preprocess, create_masked_validation_split
from .models_cf import CFRecommender
from .models_content import ContentModel
from .hybrid_model import HybridRecommender
from .metrics import evaluate_ranking
from .data_prep import PRODUCT_COLS


def main():
    print("Loading data...")
    train, _ = load_data()

    # ------------------------------------------------------
    # CREATE MASKED VALIDATION SPLIT FOR RANKING METRICS
    # ------------------------------------------------------
    print("Preparing masked validation split...")
    train_visible, val_visible, val_targets = create_masked_validation_split(train)

    # ------------------------------------------------------
    # TRAIN CF MODEL
    # ------------------------------------------------------
    print("Training Collaborative Filtering model...")
    # To score validation users, ALS needs to see their unmasked items during training
    full_train_for_cf = pd.concat([train_visible, val_visible], ignore_index=True)
    train_proc = preprocess(full_train_for_cf)
    cf = CFRecommender(factors=32)
    cf.fit(train_proc)
    joblib.dump(cf, MODEL_DIR / "cf_model.pkl")

    # ------------------------------------------------------
    # TRAIN CONTENT-BASED MODEL
    # ------------------------------------------------------
    print("Training Content-Based LightGBM models...")
    content = ContentModel()
    content.fit(train_visible)
    content.save(MODEL_DIR / "content_model.pkl")

    # ------------------------------------------------------
    # HYBRID TUNING ON VALIDATION SPLIT
    # ------------------------------------------------------
    print("Tuning hybrid alpha using ranking metrics...")

    # Generate content-based probabilities on validation
    content_loaded = ContentModel.load(MODEL_DIR / "content_model.pkl")
    content_scores = content_loaded.predict_proba(val_visible)

    # Generate CF scores for validation users
    cf_loaded = joblib.load(MODEL_DIR / "cf_model.pkl")
    cf_list = []
    for cid in val_visible["ID"]:
        cf_list.append(cf_loaded.recommend_scores(cid))
    cf_scores = pd.DataFrame(cf_list, index=val_visible["ID"])[PRODUCT_COLS]

    # Normalize CF scores to 0–1
    cf_norm = cf_scores.sub(cf_scores.min(axis=1), axis=0)
    cf_norm = cf_norm.div(cf_norm.max(axis=1) + 1e-6, axis=0)

    # Try multiple alphas
    alphas = np.linspace(0, 1, 6)
    best_alpha = 0
    best_ndcg = -1
    best_metrics = None

    for alpha in alphas:
        hybrid_scores = alpha * cf_norm + (1 - alpha) * content_scores
        metrics_df = evaluate_ranking(
            score_df=hybrid_scores,
            targets=val_targets,
            k_list=[1, 3, 5]
        )
        ndcg5 = metrics_df.loc[metrics_df["k"] == 5, "nDCG"].values[0]

        print(f"alpha={alpha:.2f} → nDCG@5={ndcg5:.4f}")

        if ndcg5 > best_ndcg:
            best_ndcg = ndcg5
            best_alpha = alpha
            best_metrics = metrics_df.copy()

    print(f"\n🔥 Best alpha={best_alpha:.2f} with nDCG@5={best_ndcg:.4f}")

    # Save hybrid config
    joblib.dump({"alpha": float(best_alpha)}, MODEL_DIR / "hybrid_config.pkl")

    # ------------------------------------------------------
    # SAVE ranking_metrics.csv 
    # ------------------------------------------------------
    metrics_path = MODEL_DIR / "ranking_metrics.csv"
    best_metrics.to_csv(metrics_path, index=False)

    print(f"Saved ranking metrics → {metrics_path}")


if __name__ == "__main__":
    main()