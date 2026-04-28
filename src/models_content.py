# import joblib
# import numpy as np
# import pandas as pd
# from lightgbm import LGBMClassifier
# from sklearn.model_selection import train_test_split

# from .data_prep import PRODUCT_COLS, preprocess
# from .features import FeatureBuilder


# class ContentModel:
#     """
#     One-vs-rest LightGBM models for each product.

#     - Uses FeatureBuilder to transform demographics + product flags
#     - Trains one LGBMClassifier per product in PRODUCT_COLS
#     - Outputs per-product probabilities via predict_proba()
#     """

#     def __init__(self):
#         self.feature_builder = FeatureBuilder.build()
#         self.models = {}  # {product_code: LGBMClassifier}

#     def fit(self, df: pd.DataFrame):
#         """
#         Fit a separate LightGBM binary classifier for each product.

#         df: raw training DataFrame (Train.csv-like)
#         """
#         # Apply shared preprocessing
#         df_proc = preprocess(df)

#         # Build feature matrix
#         X = self.feature_builder.fit_transform(df_proc)

#         for product in PRODUCT_COLS:
#             y = df_proc[product].values

#             # Simple stratified split for validation (optional, just for early stopping / sanity)
#             X_train, X_val, y_train, y_val = train_test_split(
#                 X,
#                 y,
#                 test_size=0.2,
#                 stratify=y,
#                 random_state=42,
#             )

#             clf = LGBMClassifier(
#                 n_estimators=300,
#                 learning_rate=0.05,
#                 class_weight="balanced",
#                 subsample=0.8,
#                 colsample_bytree=0.8,
#                 random_state=42,
#             )

#             # IMPORTANT: do NOT pass verbose here (older versions don't support it)
#             clf.fit(
#                 X_train,
#                 y_train,
#                 eval_set=[(X_val, y_val)],
#                 eval_metric="logloss",
#             )

#             self.models[product] = clf

#     def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Predict probability of owning each product for the given customers.

#         Returns: DataFrame indexed by ID with columns = PRODUCT_COLS
#         """
#         df_proc = preprocess(df)
#         X = self.feature_builder.transform(df_proc)

#         probs = {}
#         for product, model in self.models.items():
#             # [:, 1] = probability of class "1"
#             probs[product] = model.predict_proba(X)[:, 1]

#         # index by customer ID so we can line up with other components (CF / hybrid)
#         return pd.DataFrame(probs, index=df_proc["ID"])

#     def save(self, path):
#         joblib.dump(
#             {
#                 "feature_builder": self.feature_builder,
#                 "models": self.models,
#             },
#             path,
#         )

#     @classmethod
#     def load(cls, path):
#         obj = joblib.load(path)
#         instance = cls.__new__(cls)
#         instance.feature_builder = obj["feature_builder"]
#         instance.models = obj["models"]
#         return instance


import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

from .data_prep import PRODUCT_COLS, preprocess
from .features import FeatureBuilder
from .config import MODEL_DIR  # <-- NEW: to know where /models is


class ContentModel:
    """
    One-vs-rest LightGBM models for each product.

    - Uses FeatureBuilder to transform demographics + product flags
    - Trains one LGBMClassifier per product in PRODUCT_COLS
    - Outputs per-product probabilities via predict_proba()
    """

    def __init__(self):
        self.feature_builder = FeatureBuilder.build()
        self.models = {}  # {product_code: LGBMClassifier}

    def fit(self, df: pd.DataFrame):
        """
        Fit a separate LightGBM binary classifier for each product.

        df: raw training DataFrame (Train.csv-like)
        """
        # Apply shared preprocessing
        df_proc = preprocess(df)

        # Build feature matrix
        X = self.feature_builder.fit_transform(df_proc)

        for product in PRODUCT_COLS:
            y = df_proc[product].values

            # Simple stratified split for validation (optional, just for early stopping / sanity)
            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=0.2,
                stratify=y,
                random_state=42,
            )

            clf = LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                class_weight="balanced",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
            )

            # IMPORTANT: do NOT pass verbose here (older versions don't support it)
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="logloss",
            )

            self.models[product] = clf

        # ------------------------------------------------------------
        # SAVE FEATURE IMPORTANCE TO /models/feature_importance.csv
        # ------------------------------------------------------------
        importance_rows = []

        for product, model in self.models.items():
            # LightGBM models expose 'feature_importances_'
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                for idx, importance in enumerate(importances):
                    importance_rows.append(
                        {
                            "product": product,
                            "feature_index": idx,
                            "importance": float(importance),
                        }
                    )

        fi_df = pd.DataFrame(importance_rows)
        fi_path = MODEL_DIR / "feature_importance.csv"
        fi_df.to_csv(fi_path, index=False)

        print(f"Saved feature importance → {fi_path}")

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict probability of owning each product for the given customers.

        Returns: DataFrame indexed by ID with columns = PRODUCT_COLS
        """
        df_proc = preprocess(df)
        X = self.feature_builder.transform(df_proc)

        probs = {}
        for product, model in self.models.items():
            # [:, 1] = probability of class "1"
            probs[product] = model.predict_proba(X)[:, 1]

        # index by customer ID so we can line up with other components (CF / hybrid)
        return pd.DataFrame(probs, index=df_proc["ID"])

    def save(self, path):
        joblib.dump(
            {
                "feature_builder": self.feature_builder,
                "models": self.models,
            },
            path,
        )

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        instance = cls.__new__(cls)
        instance.feature_builder = obj["feature_builder"]
        instance.models = obj["models"]
        return instance
