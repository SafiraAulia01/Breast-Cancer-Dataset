from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

# -----------------------------------------------------------------------------
# TUMOLYTICS | Breast Cancer Awareness & Research Dashboard
# Replace the existing app.py with this file. Keep the artifacts and helper
# files in the repository unchanged.
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TUMOLYTICS | Breast Health & Research",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PINK = "#F4CADD"
PINK_DARK = "#C66F98"
BLUE = "#D8EAF8"
BLUE_DARK = "#6699C4"
LAVENDER = "#E8E0F5"
MINT = "#DDF1E8"
CREAM = "#FFF1D9"
INK = "#344054"
MUTED = "#667085"

st.markdown(f"""
<style>
:root {{ --pink:{PINK}; --blue:{BLUE}; --ink:{INK}; }}
.stApp {{ background: linear-gradient(135deg,#FBF9FC 0%,#F4F8FC 52%,#FFF8FB 100%); color:var(--ink); }}
[data-testid="stSidebar"] {{ background:linear-gradient(180deg,#E5F0FA 0%,#F4E7F0 100%); border-right:1px solid #E7E3EC; }}
[data-testid="stSidebar"] * {{ color:#344054; }}
.block-container {{ padding-top:1.5rem; padding-bottom:3rem; max-width:1450px; }}
.hero {{ background:linear-gradient(110deg,#F7DCE8 0%,#E2EFFA 55%,#EEE6F7 100%); padding:28px 32px; border-radius:24px; border:1px solid #EADCEB; margin-bottom:22px; }}
.hero h1 {{ color:#344054; font-size:2.15rem; margin:0 0 8px 0; }}
.hero p {{ color:#586579; margin:0; font-size:1rem; }}
.soft-card {{ background:rgba(255,255,255,.88); border:1px solid #E9E8EF; border-radius:18px; padding:18px 20px; min-height:112px; box-shadow:0 5px 18px rgba(70,80,110,.045); }}
.soft-card h3 {{ margin:0 0 8px 0; color:#46546A; font-size:1.05rem; }}
.soft-card p {{ margin:0; color:#667085; font-size:.92rem; }}
.section-kicker {{ color:{PINK_DARK}; font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.76rem; }}
.small-note {{ color:#667085; font-size:.84rem; }}
div[data-testid="stMetric"] {{ background:#FFFFFF; border:1px solid #EAE8EF; padding:14px 16px; border-radius:16px; }}
.stButton>button {{ border-radius:12px; border:1px solid #E3C9D8; background:linear-gradient(90deg,#F6DCE8,#E3EFF9); color:#39465A; font-weight:650; }}
.stTabs [data-baseweb="tab-list"] {{ gap:8px; }}
.stTabs [data-baseweb="tab"] {{ background:#FFFFFF; border-radius:10px 10px 0 0; padding:10px 16px; }}
hr {{ border-color:#E8E5ED; }}
</style>
""", unsafe_allow_html=True)
