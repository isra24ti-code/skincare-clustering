import joblib
import pandas as pd
import streamlit as st
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Skincare AI Dashboard",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS (LUXURY BEAUTY EDITORIAL THEME)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Latar Utama */
.stApp {
    background: linear-gradient(180deg, #FFF7FA 0%, #FFFDFE 100%);
    color: #2B1720;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FDF0F5 0%, #FCE4EC 100%);
    border-right: 1px solid #F8BBD0;
}

[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: #880E4F !important;
}

/* Hero Banner */
.hero {
    background: linear-gradient(125deg, #880E4F 0%, #C2185B 55%, #EC407A 100%);
    padding: 36px 40px;
    border-radius: 24px;
    color: white;
    margin-bottom: 26px;
    box-shadow: 0 12px 30px rgba(136, 14, 79, 0.18);
    position: relative;
    overflow: hidden;
}

.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(6px);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
    text-transform: uppercase;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 32px;
    font-weight: 800;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}

.hero p {
    color: #FCE4EC;
    font-size: 15px;
    margin: 0 0 18px 0;
    max-width: 720px;
    line-height: 1.5;
