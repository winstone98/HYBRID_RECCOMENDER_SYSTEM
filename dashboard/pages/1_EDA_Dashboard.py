import streamlit as st
import pandas as pd
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt

#from components.utils import load_train, PRODUCT_COLS, require_login

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


st.title("Customer EDA Dashboard")
require_login()

df = load_train()
df["age"] = 2026 - df["birth_year"]

st.subheader("Age Distribution by Sex")
fig = px.histogram(df, x="age", nbins=40, color="sex", barmode="overlay")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Marital Status Breakdown")
fig = px.pie(df, names="marital_status", title="Marital Status Share")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Products Owned per Customer")
df["num_products"] = df[PRODUCT_COLS].sum(axis=1)
fig = px.histogram(df, x="num_products", nbins=10)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Product Co-occurrence Heatmap")
corr = df[PRODUCT_COLS].corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, ax=ax, cmap="coolwarm")
st.pyplot(fig)