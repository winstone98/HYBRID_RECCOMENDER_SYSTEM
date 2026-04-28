import streamlit as st
from streamlit_lottie import st_lottie
import requests
from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login

st.set_page_config(
    page_title="Zimnat Intelligence Hub",
    page_icon="🛡️",
    layout="wide"
)

def load_lottie(url: str):
    r = requests.get(url)
    if r.status_code == 200:
        return r.json()
    return None

render_logo()

animation = load_lottie("https://assets2.lottiefiles.com/packages/lf20_9cyyl8i4.json")

col1, col2 = st.columns([1.4, 1])
with col1:
    st.markdown("""
        <h2 style="color:#93c5fd;">AI‑Powered Insurance Personalization</h2>
        <p style="color:#cbd5e1; font-size:18px;">
            This hub leverages a hybrid recommender system to match Zimbabwean customers
            with relevant Zimnat insurance products based on their demographics and
            existing portfolios.
            <br><br>
            Use the pages in the sidebar to explore EDA, model performance, customer-level
            recommendations, portfolio insights, and the full product story. 
        </p>
    """, unsafe_allow_html=True)

with col2:
    if animation:
        st_lottie(animation, height=280)

st.markdown("---")

st.markdown("""
###  What You Can Explore
-  **EDA Dashboard** – Understand customers & product distributions  
-  **Model Performance** – Inspect ranking metrics and feature importance  
-  **Customer Explorer** – Generate per-customer product recommendations  
- **Portfolio Insights** – View product frequencies & patterns  
- **Branch Segmentation** – Compare branches and product mixes  
- **Product Story** – Narrative for your MSc thesis & stakeholders  
""")