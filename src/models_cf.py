import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares

from .data_prep import PRODUCT_COLS

class CFRecommender:
    def __init__(self, factors=32, regularization=0.1, iterations=20):
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations
        )
        self.user_mapping = {}
        self.product_mapping = {}
        self.product_mapping_inv = {}

    def _build_mappings(self, df: pd.DataFrame):
        self.user_mapping = {uid: i for i, uid in enumerate(df["ID"].unique())}
        self.product_mapping = {p: i for i, p in enumerate(PRODUCT_COLS)}
        self.product_mapping_inv = {i: p for p, i in self.product_mapping.items()}

    def _build_sparse_matrix(self, df: pd.DataFrame):
        self._build_mappings(df)
        rows, cols, data = [], [], []
        for _, row in df.iterrows():
            uidx = self.user_mapping[row["ID"]]
            for p in PRODUCT_COLS:
                if row[p] == 1:
                    rows.append(uidx)
                    cols.append(self.product_mapping[p])
                    data.append(1.0)
        return csr_matrix((data, (rows, cols)),
                          shape=(len(self.user_mapping), len(self.product_mapping)))

    def fit(self, df: pd.DataFrame):
        interactions = self._build_sparse_matrix(df)
        # implicit ALS expects user-item matrix
        self.model.fit(interactions)

    def recommend_scores(self, user_id: str, owned_products=None):
        """
        Return a dict: {product_code: score}
        """
        if user_id not in self.user_mapping:
            # cold-start: return zeros
            return {p: 0.0 for p in PRODUCT_COLS}

        user_idx = self.user_mapping[user_id]
        scores = self.model.user_factors[user_idx] @ self.model.item_factors.T
        scores = np.array(scores).flatten()
        return {self.product_mapping_inv[i]: float(scores[i])
                for i in range(len(PRODUCT_COLS))}
