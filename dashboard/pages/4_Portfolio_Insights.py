import streamlit as st
import pandas as pd
import altair as alt
#from components.utils import load_train, PRODUCT_COLS, require_login

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


st.title("Portfolio Insights")
require_login()

df = load_train()

st.subheader("Product Ownership Frequency")
freq = df[PRODUCT_COLS].sum().sort_values(ascending=False)
freq_df = freq.reset_index()
freq_df.columns = ["Product", "Count"]

chart = alt.Chart(freq_df).mark_bar().encode(
    x=alt.X("Count:Q"),
    y=alt.Y("Product:N", sort="-x"),
    tooltip=["Product", "Count"],
    color=alt.Color("Product:N", legend=None)
)
st.altair_chart(chart, use_container_width=True)

st.subheader("Average Number of Products per Customer")
avg_products = df[PRODUCT_COLS].sum(axis=1).mean()
st.metric("Average products owned", f"{avg_products:.2f}")