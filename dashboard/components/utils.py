import streamlit as st
import pandas as pd
from pathlib import Path

# Shared product list
PRODUCT_COLS = [
    "P5DA","RIBP","8NN1","7POT","66FJ","GYSR","SOP4","RVSZ","PYUQ","LJR9",
    "N2MW","AHXO","BSTQ","FM3X","K6QO","QBOL","JWFN","JZ9D","J9JW","GHYX","ECY3"
]

# Base paths (pages are under app/pages/, so parents[2] = Final_Project/)
BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PATH = BASE_DIR / "data" / "Train.csv"
TEST_PATH  = BASE_DIR / "data" / "Test.csv"

@st.cache_data
def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_PATH)

def require_login():
    if "authenticated" not in st.session_state or not st.session_state.authenticated:
        st.warning("Please login first on the 🔐 Login page.")
        st.stop()