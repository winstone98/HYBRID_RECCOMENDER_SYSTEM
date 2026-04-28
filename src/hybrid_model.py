import pandas as pd
from dataclasses import dataclass
from .data_prep import PRODUCT_COLS

@dataclass
class HybridRecommender:
    cf_model: object
    content_model: object
    alpha: float = 0.6  # weight for CF score

    def recommend_for_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        df: dataframe with at least ID + features + product flags
        Returns: DataFrame indexed by ID with hybrid scores per product.
        """
        # content-based probabilities
        content_probs = self.content_model.predict_proba(df)

        # CF scores per user
        cf_scores_list = []
        for cid in df["ID"]:
            scores = self.cf_model.recommend_scores(cid)
            cf_scores_list.append(scores)
        cf_scores = pd.DataFrame(cf_scores_list, index=df["ID"])[PRODUCT_COLS]

        # Normalize CF scores to [0,1] (per user)
        cf_norm = cf_scores.sub(cf_scores.min(axis=1), axis=0)
        denom = (cf_norm.max(axis=1) + 1e-6)
        cf_norm = cf_norm.div(denom, axis=0)

        hybrid = self.alpha * cf_norm + (1 - self.alpha) * content_probs
        return hybrid[PRODUCT_COLS]