from dataclasses import dataclass
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .data_prep import DEMOGRAPHIC_COLS, PRODUCT_COLS

NUMERIC_COLS = ["birth_year", "join_year", "join_month", "age_at_join"]

CAT_COLS = ["sex", "marital_status", "branch_code",
            "occupation_code", "occupation_category_code"]

@dataclass
class FeatureBuilder:
    preprocessor: ColumnTransformer

    @classmethod
    def build(cls):
        numeric_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown="ignore")

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, NUMERIC_COLS),
                ("cat", categorical_transformer, CAT_COLS),
                ("prod", "passthrough", PRODUCT_COLS)  # keep product flags as-is
            ]
        )
        return cls(preprocessor)

    def fit_transform(self, df: pd.DataFrame):
        return self.preprocessor.fit_transform(df)

    def transform(self, df: pd.DataFrame):
        return self.preprocessor.transform(df)