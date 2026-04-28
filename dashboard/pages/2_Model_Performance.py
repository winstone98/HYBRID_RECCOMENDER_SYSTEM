import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
#from components.utils import require_login

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


st.title("Model Performance")
require_login()

BASE_DIR = Path(__file__).resolve().parents[2]
METRICS_PATH = BASE_DIR / "models" / "ranking_metrics.csv"
FI_PATH = BASE_DIR / "models" / "feature_importance.csv"

st.subheader("Ranking Metrics (Precision@K, Recall@K, nDCG@K)")

if METRICS_PATH.exists():
    df = pd.read_csv(METRICS_PATH)
    fig = px.line(df, x="k", y=["precision", "recall", "nDCG"],
                  markers=True, title="Ranking Metrics by K")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("ranking_metrics.csv not found in /models. Generate it during model evaluation.")

st.subheader("Feature Importance (LightGBM)")
if FI_PATH.exists():
    fi = pd.read_csv(FI_PATH)
    fi = fi.sort_values("importance", ascending=False).head(30)
    fig = px.bar(fi, x="importance", y="feature_index", orientation="h",  # ammendments made here.
                 title="Top 30 Features")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("feature_importance.csv not found in /models.")
