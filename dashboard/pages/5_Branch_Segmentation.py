import streamlit as st
import pandas as pd
import plotly.express as px
#from components.utils import load_train, PRODUCT_COLS, require_login

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


st.title("Branch Segmentation Dashboard")
require_login()

df = load_train()

st.subheader("Customers per Branch")
branch_df = df.groupby("branch_code")["ID"].count().reset_index()
branch_df.columns = ["Branch", "Customers"]

fig = px.bar(branch_df, x="Branch", y="Customers", color="Customers",
             title="Number of Customers per Branch")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Top Products per Branch")
selected_branch = st.selectbox("Select Branch", sorted(df["branch_code"].unique()))

subset = df[df["branch_code"] == selected_branch]
prod_counts = subset[PRODUCT_COLS].sum().sort_values(ascending=False).head(10)

prod_df = prod_counts.reset_index()
prod_df.columns = ["Product", "Count"]
fig2 = px.bar(prod_df, x="Product", y="Count", title=f"Top Products in Branch {selected_branch}")
st.plotly_chart(fig2, use_container_width=True)