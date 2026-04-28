import numpy as np
import pandas as pd
from typing import List


def precision_at_k(recommended: List[str], true_item: str, k: int) -> float:
    """
    Precision@K for a single user (single relevant item).
    """
    return 1.0 if true_item in recommended[:k] else 0.0


def recall_at_k(recommended: List[str], true_item: str, k: int) -> float:
    """
    Recall@K for a single relevant item is the same as precision@K.
    """
    return precision_at_k(recommended, true_item, k)


def ndcg_at_k(recommended: List[str], true_item: str, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ K.
    For one relevant item, nDCG = 1/log2(rank+1) if item appears in top K, else 0.
    """
    for i, item in enumerate(recommended[:k]):
        if item == true_item:
            return 1.0 / np.log2(i + 2)
    return 0.0


def evaluate_ranking(score_df: pd.DataFrame,
                     targets: pd.DataFrame,
                     k_list: List[int]) -> pd.DataFrame:
    """
    Evaluate ranking metrics (Precision@K, Recall@K, nDCG@K).

    score_df: DataFrame where index=ID, columns=products, values=scores
    targets:  DataFrame with columns ["ID", "target_product"]
    """
    results = []
    target_map = dict(zip(targets["ID"], targets["target_product"]))

    for k in k_list:
        p_list, r_list, ndcg_list = [], [], []

        for cid, row in score_df.iterrows():
            if cid not in target_map:
                continue

            true_item = target_map[cid]
            ranked_products = row.sort_values(ascending=False).index.tolist()

            p_list.append(precision_at_k(ranked_products, true_item, k))
            r_list.append(recall_at_k(ranked_products, true_item, k))
            ndcg_list.append(ndcg_at_k(ranked_products, true_item, k))

        results.append({
            "k": k,
            "precision": float(np.mean(p_list)),
            "recall": float(np.mean(r_list)),
            "nDCG": float(np.mean(ndcg_list)),
            "n_users": len(p_list),
        })

    return pd.DataFrame(results)