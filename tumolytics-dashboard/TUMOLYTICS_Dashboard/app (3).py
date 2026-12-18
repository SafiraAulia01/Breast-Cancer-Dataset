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

# ---------- reusable helpers ----------
def hero(title, subtitle, eyebrow="TUMOLYTICS"):
    st.markdown(f'<div class="hero"><div class="section-kicker">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def card(title, body, color="pink"):
    backgrounds = {"pink": "#FCEAF1", "blue": "#EAF3FB", "lavender": "#F1ECF8", "mint": "#EAF6F0", "cream": "#FFF6E8"}
    bg = backgrounds.get(color, "#FFFFFF")
    st.markdown(f'<div class="soft-card" style="background:{bg}"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)

def read_uploaded(uploaded):
    if uploaded is None:
        return None
    try:
        if uploaded.name.lower().endswith(('.xlsx', '.xls')):
            return pd.read_excel(uploaded)
        return pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        return None

def find_dataset():
    candidates = [
        Path("breast-cancer.csv"), Path("data/breast-cancer.csv"),
        Path("data.csv"), Path("data/data.csv"), Path("dataset.csv"),
        Path("artifacts/reference_data.csv"), Path("artifacts/reference_dataset.csv"),
    ]
    for p in candidates:
        if p.exists():
            try:
                return pd.read_csv(p), str(p)
            except Exception:
                pass
    return None, None

def plot_histogram(df, col):
    if PLOTLY_OK:
        fig = px.histogram(df, x=col, color_discrete_sequence=[PINK_DARK], marginal="box", title=f"Distribution of {col}")
        fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(df[col].dropna().value_counts().sort_index())

# ---------- sidebar navigation ----------
with st.sidebar:
    st.markdown("# 🎗️ TUMOLYTICS")
    st.caption("Breast Health • Clinical Support • Research")
    st.markdown("---")
    portal = st.radio(
        "Choose your portal",
        ["Home", "Public Portal", "Doctor Portal", "Data Analyst Portal", "About & Sources"],
        index=0,
    )
    st.markdown("---")
    st.caption("Pastel edition · Baby pink & baby blue")
    st.caption("Educational and research use. Not a substitute for medical care.")

# ---------- HOME ----------
if portal == "Home":
    hero("Breast health, knowledge & data intelligence", "A shared space for public education, clinical review support, and evidence-based breast cancer research.")
    a,b,c = st.columns(3)
    with a: card("🎀 Public Portal", "Learn about breast cancer, explore breast self-awareness, and use a guided self-check to decide when to seek professional care.", "pink")
    with b: card("🩺 Doctor Portal", "Review structured tumor measurements and, when the repository model helper is available, inspect its research prediction output.", "blue")
    with c: card("📊 Data Analyst Portal", "Explore uploaded datasets, inspect data quality, visualize distributions, and study relationships between tumor features.", "lavender")
    st.markdown("### Start with the portal that matches your role")
    st.info("Public self-check is an educational symptom-awareness guide. It does not estimate cancer probability. The WDBC machine-learning model uses measurements derived from fine-needle aspirate (FNA) cell images, not symptoms reported in a questionnaire.")
    st.markdown("### The three-part approach")
    cols = st.columns(3)
    with cols[0]: st.markdown("**1 · Awareness**\n\nUnderstand changes in breast health and learn when to seek care.")
    with cols[1]: st.markdown("**2 · Professional assessment**\n\nA qualified clinician evaluates symptoms and determines appropriate examination or testing.")
    with cols[2]: st.markdown("**3 · Research evidence**\n\nAnalysts examine data and model performance transparently, with limitations stated clearly.")

# ---------- PUBLIC PORTAL ----------
elif portal == "Public Portal":
    hero("Breast Cancer Awareness & Self-Check", "Learn the signs, become familiar with your breasts, and know when to contact a healthcare professional.", "PUBLIC PORTAL")
    tabs = st.tabs(["Breast Cancer 101", "Self-Examination (SADARI)", "My Self-Check", "Where to Get Help"])
    with tabs[0]:
        st.subheader("What is breast cancer?")
        st.write("Breast cancer occurs when cells in breast tissue grow abnormally and form a cancerous growth. A breast change does not automatically mean cancer; many changes have non-cancerous causes. A health professional can assess a new or unusual change.")
        c1,c2 = st.columns(2)
        with c1:
            card("Changes to notice", "A new lump or thickening; a change in breast size or shape; skin dimpling or redness; nipple turning inward; unusual nipple discharge; or a persistent change around the armpit.", "pink")
            card("Important reminder", "Some people with breast cancer have no noticeable symptoms. Screening and professional assessment are different from self-examination.", "cream")
        with c2:
            card("Risk factors", "Risk can be influenced by age, family history, inherited genetic changes, personal medical history, and other factors. Having a risk factor does not mean cancer is certain.", "blue")
            card("What can help?", "Know what is usual for your body, attend recommended screening, and seek professional advice about changes. Healthy habits support general health but cannot guarantee prevention.", "mint")
        st.info("SADARI supports breast awareness; it is not a screening test and cannot rule out breast cancer.")
    with tabs[1]:
        st.subheader("SADARI — breast self-examination")
        st.write("SADARI is a way to become familiar with the usual appearance and feel of your breasts so that you may notice a change. Follow guidance from your local health service or clinician.")
        steps = [
            ("1. Look in front of a mirror", "With arms relaxed, observe the shape, skin, and nipples. Then raise your arms and look for changes."),
            ("2. Notice the skin and nipples", "Look for dimpling, persistent redness, swelling, a new inward-turning nipple, or unusual discharge."),
            ("3. Feel the breast area", "Using the pads of your fingers, gently feel the breast and armpit area in a consistent pattern, covering the whole area."),
            ("4. Notice any new change", "Pay attention to a new lump, thickening, persistent pain, or a change that is unusual for you."),
            ("5. Contact a health professional if concerned", "Do not wait for the next self-check if you notice a new or persistent change. Arrange an assessment.")
        ]
        for title, desc in steps:
            with st.expander(title, expanded=False): st.write(desc)
        st.warning("There is no self-examination technique that can diagnose or exclude cancer. Do not delay medical care because a self-check seems normal.")
    with tabs[2]:
        st.subheader("A guided breast-health check")
        st.write("Answer these questions to help identify whether you should seek professional advice. This is not a diagnostic questionnaire and does not calculate cancer risk.")
        with st.form("public_self_check"):
            q1 = st.radio("Have you noticed a new lump or thickening in the breast or armpit?", ["No", "Yes", "Not sure"], horizontal=True)
            q2 = st.radio("Have you noticed a new change in breast size, shape, or skin (such as dimpling or persistent redness)?", ["No", "Yes", "Not sure"], horizontal=True)
            q3 = st.radio("Have you noticed a new nipple change or unusual discharge?", ["No", "Yes", "Not sure"], horizontal=True)
            q4 = st.radio("Do you have a persistent or unusual change/pain that concerns you?", ["No", "Yes", "Not sure"], horizontal=True)
            q5 = st.radio("Are you currently experiencing a rapidly worsening breast change, severe illness, or another urgent symptom?", ["No", "Yes", "Not sure"], horizontal=True)
            submitted = st.form_submit_button("Review my answers", use_container_width=True)
        if submitted:
            answers = [q1,q2,q3,q4]
            if q5 == "Yes":
                st.error("Please seek urgent medical assessment now through an emergency department or local emergency service. This tool cannot assess emergencies.")
            elif any(x in ("Yes", "Not sure") for x in answers) or q5 == "Not sure":
                st.warning("Please arrange an assessment with a doctor or qualified healthcare professional, especially for a new, persistent, or unexplained change. Do not use this questionnaire to decide that the change is harmless.")
            else:
                st.success("You did not report the changes listed in this check. This does not rule out breast cancer. Continue recommended screening and contact a healthcare professional if you notice any change or have concerns.")
            st.caption("Your answers are used only to display guidance in this session; this app does not provide a medical diagnosis.")
    with tabs[3]:
        st.subheader("Where to get help")
        st.write("If you notice a new or persistent breast change, contact a doctor, midwife, primary healthcare centre (Puskesmas), or an appropriate breast clinic. A clinician can decide whether a clinical breast examination, imaging, or further tests are needed.")
        card("Do not wait for a self-check", "Seek prompt professional advice for a new lump, nipple discharge that is unusual for you, skin or nipple changes, or a persistent unexplained symptom.", "pink")
        card("Screening is personal", "The appropriate screening method and timing depend on age, medical history, family history, and local clinical guidance. Ask a healthcare professional what is appropriate for you.", "blue")

# ---------- DOCTOR PORTAL ----------
elif portal == "Doctor Portal":
    hero("Clinical Review Support", "A structured research interface for reviewing tumor measurements and model outputs. Clinical decisions remain with the treating professional.", "DOCTOR PORTAL")
    st.warning("This application is not a certified medical device. The WDBC model is a research/educational model and must not be used as a stand-alone diagnostic tool or to determine patient management.")
    st.subheader("Case assessment")
    st.write("The research model was developed using numeric characteristics extracted from fine-needle aspirate (FNA) images. Enter values only when they are available from an appropriate measurement workflow; do not estimate them from symptoms or a self-examination.")
    feature_labels = {
        "texture_worst": "Texture (worst)",
        "concave points_mean": "Concave points (mean)",
        "smoothness_worst": "Smoothness (worst)",
        "radius_worst": "Radius (worst)",
        "symmetry_worst": "Symmetry (worst)",
    }
    with st.form("doctor_case_form"):
        st.caption("Five selected study features")
        values = {}
        cols = st.columns(2)
        for i,(key,label) in enumerate(feature_labels.items()):
            with cols[i%2]:
                values[key] = st.number_input(label, min_value=0.0, value=0.0, step=0.01, format="%.4f", key=f"doctor_{key}")
        case_ref = st.text_input("Local case reference (optional)", placeholder="Do not enter identifiable patient information")
        run_case = st.form_submit_button("Run research model assessment", use_container_width=True)
    if run_case:
        if all(v == 0 for v in values.values()):
            st.error("Enter the measured feature values before submitting.")
        else:
            helper_path = Path("inference_helpers.py")
            artifact_path = Path("artifacts")
            if not helper_path.exists() or not artifact_path.exists():
                st.error("The model helper or artifacts folder was not found in this app directory. The case has not been classified. Keep your existing artifacts and helper files in the same repository folder as app.py.")
            else:
                try:
                    import inference_helpers as ih
                    artifacts = ih.load_artifacts(str(artifact_path))
                    result = ih.analyze_case(artifacts, values)
                    st.subheader("Model output")
                    if isinstance(result, dict):
                        st.json(result)
                    else:
                        st.write(result)
                    st.info("Interpret the model output alongside clinical history, examination, imaging, and pathology. This output alone does not establish a diagnosis.")
                    if case_ref.strip(): st.caption(f"Local reference: {case_ref.strip()}")
                except Exception as exc:
                    st.error(f"The existing model helper could not complete this assessment: {exc}")
                    st.caption("No diagnostic conclusion has been generated. Check the model artifact and helper versions in the repository.")
    st.markdown("---")
    st.subheader("Clinical workflow reminder")
    st.markdown("1. Review patient history and symptoms.\n2. Perform appropriate clinical assessment.\n3. Request imaging and/or tissue sampling when clinically indicated.\n4. Use pathology and the full clinical picture for diagnosis.\n5. Treat this research model only as supplementary information, if its input measurements and validation are appropriate.")

# ---------- DATA ANALYST PORTAL ----------
elif portal == "Data Analyst Portal":
    hero("Research & Data Intelligence", "Explore breast tumor measurements, evaluate data quality, and inspect statistical patterns in the WDBC research dataset.", "DATA ANALYST PORTAL")
    st.caption("The supplied research data are expected to represent the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. Upload a CSV or Excel file to explore your own copy.")
    uploaded = st.file_uploader("Upload a dataset (CSV or Excel)", type=["csv","xlsx","xls"], key="analyst_upload")
    if uploaded is not None:
        df = read_uploaded(uploaded)
        data_source = uploaded.name
    else:
        df, data_source = find_dataset()
    if df is None:
        st.info("No local dataset was detected. Upload your CSV or Excel file to activate the analysis workspace. The other portals remain available.")
    else:
        st.success(f"Dataset loaded: {data_source}")
        n_rows,n_cols = df.shape
        numeric = df.select_dtypes(include=np.number)
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Observations", f"{n_rows:,}")
        m2.metric("Variables", f"{n_cols:,}")
        m3.metric("Numeric variables", f"{numeric.shape[1]:,}")
        m4.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
        t1,t2,t3,t4,t5 = st.tabs(["Data Preview", "Data Quality", "Descriptive Statistics", "Distributions", "Relationships"])
        with t1:
            st.subheader("Dataset preview")
            st.dataframe(df.head(100), use_container_width=True, height=360)
            st.download_button("Download current dataset as CSV", df.to_csv(index=False).encode("utf-8"), "tumolytics_dataset.csv", "text/csv")
        with t2:
            st.subheader("Data quality profile")
            quality = pd.DataFrame({"Data type":df.dtypes.astype(str),"Missing":df.isna().sum(),"Missing (%)":(df.isna().mean()*100).round(2),"Unique values":df.nunique(dropna=True)})
            st.dataframe(quality, use_container_width=True)
            st.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
            if PLOTLY_OK:
                miss = quality.reset_index(names="Variable").sort_values("Missing (%)", ascending=False).head(20)
                fig = px.bar(miss, x="Variable", y="Missing (%)", color_discrete_sequence=[BLUE_DARK], title="Missing values by variable")
                fig.update_layout(template="plotly_white", xaxis_tickangle=-35)
                st.plotly_chart(fig, use_container_width=True)
        with t3:
            st.subheader("Descriptive statistics")
            if numeric.empty: st.info("No numeric columns found.")
            else: st.dataframe(numeric.describe().T, use_container_width=True)
        with t4:
            st.subheader("Feature distributions")
            if numeric.empty: st.info("No numeric columns found.")
            else:
                selected = st.selectbox("Select a numeric feature", list(numeric.columns))
                plot_histogram(df, selected)
                if PLOTLY_OK:
                    fig = px.box(df, y=selected, color_discrete_sequence=[BLUE_DARK], title=f"Box plot: {selected}")
                    fig.update_layout(template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
        with t5:
            st.subheader("Feature relationships")
            if numeric.shape[1] >= 2:
                selected_cols = st.multiselect("Choose variables for correlation", list(numeric.columns), default=list(numeric.columns[:min(10,numeric.shape[1])]))
                if len(selected_cols) >= 2:
                    corr = numeric[selected_cols].corr()
                    if PLOTLY_OK:
                        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Pearson correlation matrix")
                        fig.update_layout(template="plotly_white")
                        st.plotly_chart(fig, use_container_width=True)
                    else: st.dataframe(corr, use_container_width=True)
                    xcol = st.selectbox("X-axis", selected_cols, index=0)
                    ycol = st.selectbox("Y-axis", selected_cols, index=min(1,len(selected_cols)-1))
                    if PLOTLY_OK:
                        fig = px.scatter(df, x=xcol, y=ycol, opacity=.65, color_discrete_sequence=[PINK_DARK], title=f"{xcol} vs {ycol}")
                        fig.update_layout(template="plotly_white")
                        st.plotly_chart(fig, use_container_width=True)
            else: st.info("At least two numeric variables are required.")
        st.markdown("---")
        st.subheader("Research interpretation checklist")
        st.markdown("- Confirm variable definitions and units before analysis.\n- Check missingness, duplicates, and impossible values.\n- Separate exploratory analysis from confirmatory inference.\n- Prevent data leakage by fitting preprocessing only on training folds.\n- Report class balance, threshold choice, calibration, and uncertainty—not accuracy alone.")

# ---------- ABOUT ----------
elif portal == "About & Sources":
    hero("About TUMOLYTICS", "A breast-health education and research dashboard built around responsible communication of medical information.", "ABOUT")
    st.subheader("What this platform is — and is not")
    st.write("TUMOLYTICS combines public breast-health education, a clinician-oriented research interface, and a data-analysis workspace. Its public self-check is not a diagnostic instrument. The WDBC model is based on numerical cell-nucleus measurements from fine-needle aspirate images and should be treated as a research model unless independently validated for a defined clinical use.")
    st.subheader("Research dataset")
    st.markdown("**Wisconsin Diagnostic Breast Cancer (WDBC)** — a commonly used benchmark dataset containing measurements derived from digitized fine-needle aspirate images of breast masses. Verify the original dataset documentation and licensing before redistribution or clinical use.")
    st.subheader("Suggested trusted health information")
    st.markdown("- [World Health Organization — Breast cancer](https://www.who.int/news-room/fact-sheets/detail/breast-cancer)\n- [National Cancer Institute — Breast cancer screening](https://www.cancer.gov/types/breast/screening)\n- [American Cancer Society — Breast cancer signs and symptoms](https://www.cancer.org/cancer/types/breast-cancer.html)")
    st.caption("This dashboard provides educational and research information, not medical advice, diagnosis, or treatment recommendations.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#8992A3;font-size:.8rem'>TUMOLYTICS · Breast Health & Research · Pastel Edition 🎀</div>", unsafe_allow_html=True)
