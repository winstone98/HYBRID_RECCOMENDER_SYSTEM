import streamlit as st

from components.logo import render_logo
from components.utils import load_train, PRODUCT_COLS, require_login


st.set_page_config(page_title="Login", page_icon="🔐", layout="centered")

VALID_USERS = {
    "admin": "zimnat123",
    "winstone": "churchill"
}

st.title("Zimnat Intelligence Hub Login")

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")

    if st.button("Sign In"):
        if user in VALID_USERS and VALID_USERS[user] == pwd:
            st.session_state.authenticated = True
            st.success("Login successful! Use the sidebar to switch pages.")
        else:
            st.error("Invalid username or password.")
else:
    st.success("You are already logged in.")
    st.write("Use the sidebar to navigate to other pages.") #0_🔐_