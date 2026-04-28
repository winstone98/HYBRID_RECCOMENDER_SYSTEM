import pandas as pd
import numpy as np
from typing import Tuple

from .config import TRAIN_PATH, TEST_PATH

# -----------------------------------------------------------------------------
# Columns
# -----------------------------------------------------------------------------

PRODUCT_COLS = [
    "P5DA", "RIBP", "8NN1", "7POT", "66FJ", "GYSR", "SOP4", "RVSZ", "PYUQ", "LJR9",
    "N2MW", "AHXO", "BSTQ", "FM3X", "K6QO", "QBOL", "JWFN", "JZ9D", "J9JW", "GHYX",
    "ECY3",
]

DEMOGRAPHIC_COLS = [
    "sex",
    "marital_status",
    "birth_year",
    "branch_code",
    "occupation_code",
    "occupation_category_code",
]

META_COLS = ["ID", "join_date"]

# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Train and Test CSVs using paths from config.py
    """
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return train, test

# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Core preprocessing used for both training and inference.

    - Robust parsing of join_date (handles DD/MM/YYYY formats like '23/5/2013')
    - Derives join_year, join_month, age_at_join
    - Fills missing demographic fields
    - Ensures product columns are integer 0/1
    """
    df = df.copy()

    # --- Robust join_date parsing ---
    # Your data has values like '23/5/2013' (day/month/year, no zero padding)
    # Using format="mixed" + dayfirst=True lets pandas infer per-row formats.
    df["join_date"] = pd.to_datetime(
        df["join_date"],
        format="mixed",
        dayfirst=True,
        errors="coerce",   # avoid crashing on any weird values
    )

    # Date-based features
    df["join_year"] = df["join_date"].dt.year
    df["join_month"] = df["join_date"].dt.month

    # Age at join (approx)
    # Use max join_year as a reference year (same as before)
    ref_year = df["join_year"].max()
    df["age_at_join"] = ref_year - df["birth_year"]

    # Fill missing demographics
    df[DEMOGRAPHIC_COLS] = df[DEMOGRAPHIC_COLS].fillna("UNK")

    # Ensure product flags are numeric 0/1
    for col in PRODUCT_COLS:
        if col not in df.columns:
            df[col] = 0
    df[PRODUCT_COLS] = df[PRODUCT_COLS].fillna(0).astype(int)

    return df

# -----------------------------------------------------------------------------
# Masked validation split (for ranking evaluation & hybrid tuning)
# -----------------------------------------------------------------------------

def create_masked_validation_split(
    df: pd.DataFrame,
    val_frac: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build a validation split that mimics the competition:

    - Input df: full training data with all products visible.
    - We randomly select a subset of customers for validation.
    - For each validation customer, we randomly choose ONE owned product
      and mask it (set its flag from 1 -> 0). That becomes the "target"
      product we expect the model to recover.

    Returns:
        train_visible : DataFrame
            Training subset with all products visible.
        val_visible   : DataFrame
            Validation subset with *one product masked per customer*.
        val_targets   : DataFrame
            Columns: ["ID", "target_product"], specifying the masked product.
    """
    # Preprocess first so we have clean features & product flags
    df_proc = preprocess(df)

    rng = np.random.default_rng(random_state)

    # Choose which customers go to validation
    all_ids = df_proc["ID"].unique()
    n_val = int(len(all_ids) * val_frac)
    val_ids = set(rng.choice(all_ids, size=n_val, replace=False))

    train_visible = df_proc[~df_proc["ID"].isin(val_ids)].reset_index(drop=True)
    val_full = df_proc[df_proc["ID"].isin(val_ids)].reset_index(drop=True)

    targets = []
    val_masked_rows = []

    for _, row in val_full.iterrows():
        owned = [p for p in PRODUCT_COLS if row[p] == 1]
        if not owned:
            # Edge case: if no products owned, skip this customer
            continue

        target_product = rng.choice(owned)
        row_masked = row.copy()
        row_masked[target_product] = 0  # mask as if it's "missing"

        targets.append({"ID": row["ID"], "target_product": target_product})
        val_masked_rows.append(row_masked)

    val_visible = pd.DataFrame(val_masked_rows)
    val_targets = pd.DataFrame(targets)

    return train_visible, val_visible, val_targets