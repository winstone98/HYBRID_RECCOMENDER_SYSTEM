import streamlit as st
from streamlit_lottie import st_lottie
import requests
#from components.logo import render_logo
#from components.utils import require_login

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


require_login()
render_logo()

def load_lottie(url: str):
    r = requests.get(url)
    if r.status_code == 200:
        return r.json()
    return None

animation = load_lottie("https://assets6.lottiefiles.com/packages/lf20_zrqthn6o.json")

st.title("Product Story: Zimnat Insurance Recommender")

col1, col2 = st.columns([1.3, 1])
with col1:
    st.markdown("""
    ## Problem Context
    Insurance penetration in Sub-Saharan Africa is low. Zimnat, operating in Zimbabwe,
    wants to better understand its diverse customer base and match them to appropriate
    insurance products.

    ##  ML Solution
    - **Collaborative Filtering (Matrix Factorization / ALS)** to learn latent patterns
      of product co-ownership.
    - **Content-Based Modeling (LightGBM)** using demographics, occupation, branch, and
      existing product flags.
    - **Hybrid Ensemble** that blends both models, tuned on ranking metrics such as
      Precision@K and nDCG@K.

    ##  Data
    - ~40,000 customers (Train)
    - 21 insurance product indicators
    - Demographics (sex, marital status, birth year)
    - Branch and occupation codes
    - Test set with one product hidden per customer
    """)

    st.markdown("""
    ##  Pipeline
    1. **Preprocessing**: Robust date parsing, age at join, encoding of categorical features.
    2. **Modeling**:
       - Train CF on customer×product matrix.
       - Train LightGBM one-vs-rest classifiers for each product.
    3. **Hybrid Tuning**:
       - Mask one owned product in validation.
       - Optimize α in the hybrid score to maximize nDCG@5.
    4. **Serving**:
       - FastAPI backend (`/predict`) secured with Bearer token.
       - Streamlit front-end for exploration and recommendations.
    """)

    st.markdown("""
    ## Impact
    - More accurate product targeting.
    - Improved risk pooling and diversification.
    - Enhanced financial resilience for customers.
    - Strong case study for AI in African insurance markets.

    _Prepared by **Winstone Churchill Odhiambo**, MSc Data Science._
    """)

with col2:
    if animation:
        st_lottie(animation, height=300)
