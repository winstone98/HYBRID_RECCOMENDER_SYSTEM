import streamlit as st
from pathlib import Path

def render_logo():
    # Option A: use an online logo URL
    # logo_url = "https://upload.wikimedia.org/wikipedia/commons/3/3f/Logo_example.png"

    # Option B: local logo under app/assets/zimnat_logo.png
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    logo_path = assets_dir / "zimnat_logo.png"

    cols = st.columns([1, 5])
    with cols[0]:
        if logo_path.exists():
            st.image(str(logo_path), width=60)
        # else: could st.write("🛡️")

    with cols[1]:
        st.markdown(
            "<h1 style='color:white; margin-bottom:0;'>Zimnat Intelligence Hub</h1>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='color:#9ca3af; margin-top:2px;'>AI‑powered insurance personalization for Zimbabwe.</p>",
            unsafe_allow_html=True,
        )