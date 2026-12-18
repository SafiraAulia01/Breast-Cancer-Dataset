from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="TUMOLYTICS | Breast Data Intelligence",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
if str(ART) not in sys.path:
    sys.path.insert(0, str(ART))

import inference_helpers as ih

# ---------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------
BG = "#F7F8FC"
SURFACE = "#FFFFFF"
INK = "#34415B"
MUTED = "#7C879D"
LINE = "#E8EAF2"
NAVY = "#DCEBFA"
NAVY_2 = "#EAF2FC"
CORAL = "#E9AFC5"
CORAL_SOFT = "#F8E2EC"
TEAL = "#8CCBBE"
TEAL_SOFT = "#E1F3EE"
GOLD = "#E8C98D"
GOLD_SOFT = "#FFF3DF"
BLUE = "#91BCE8"
BLUE_SOFT = "#DCEBFA"
PURPLE = "#B6A6D8"
PALETTE = [BLUE, CORAL, TEAL, GOLD, PURPLE]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#34415B; --muted:#7C879D; --line:#E8EAF2; --navy:#DCEBFA; --coral:#E9AFC5; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:#F7F8FC; }
.block-container { max-width:1450px; padding-top:1.4rem; padding-bottom:3rem; }
section[data-testid="stSidebar"] { background:#DCEBFA; border-right:1px solid #C8D9EF; }
section[data-testid="stSidebar"] * { color:#34415B !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background:#EAF2FC; border:1px dashed #A9C3E2; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { color:#34415B !important; }
h1,h2,h3,h4 { font-family:'Manrope',sans-serif; color:#34415B; letter-spacing:-.035em; }
h1 { font-weight:800; }
h2 { font-weight:800; }
p, li { color:#34445A; }
[data-testid="stMetric"] { background:white; border:1px solid #E8EAF2; padding:15px 17px; border-radius:17px; box-shadow:0 4px 16px rgba(24,42,66,.035); }
[data-testid="stMetricLabel"] { color:#7C879D !important; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em; }
[data-testid="stMetricValue"] { color:#34415B !important; font-family:'Manrope',sans-serif; font-weight:800; }
div[data-testid="stTabs"] button { font-weight:700; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#E9AFC5; border-bottom-color:#E9AFC5; }
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button { border-radius:12px; font-weight:700; min-height:2.7rem; }
.stButton>button[kind="primary"], .stFormSubmitButton>button[kind="primary"] { background:#E9AFC5; border-color:#E9AFC5; color:white; }
.stButton>button:hover { border-color:#E9AFC5; color:#E9AFC5; }
div[data-testid="stExpander"] { background:white; border:1px solid #E8EAF2; border-radius:14px; }
[data-testid="stDataFrame"] { border:1px solid #E8EAF2; border-radius:12px; overflow:hidden; }
hr { border-color:#E8EAF2; }
.hero {
  background:linear-gradient(115deg,#DCEBFA 0%,#EAF2FC 52%,#F8E2EC 100%);
  border-radius:26px; padding:30px 34px; color:#34415B; position:relative; overflow:hidden;
  box-shadow:0 14px 34px rgba(21,36,58,.13); margin-bottom:20px;
}
.hero:after { content:""; position:absolute; width:330px; height:330px; border:1px solid rgba(255,255,255,.10);
  border-radius:50%; right:-95px; top:-175px; box-shadow:0 0 0 35px rgba(255,255,255,.025),0 0 0 75px rgba(255,255,255,.02); }
.hero-kicker { color:#A96D89; text-transform:uppercase; letter-spacing:.18em; font-size:.72rem; font-weight:800; }
.hero h1 { color:#34415B; font-size:2.5rem; margin:.45rem 0 .35rem; line-height:1.12; }
.hero p { color:#52617A; max-width:760px; font-size:1.02rem; margin:0; }
.hero-foot { color:#65748D; font-size:.76rem; margin-top:18px; letter-spacing:.04em; }
.section-kicker { color:#E9AFC5; font-size:.72rem; text-transform:uppercase; letter-spacing:.14em; font-weight:800; margin-bottom:5px; }
.section-title { font-family:'Manrope',sans-serif; font-size:1.42rem; font-weight:800; color:#34415B; letter-spacing:-.035em; margin-bottom:4px; }
.section-sub { color:#7C879D; font-size:.91rem; margin-bottom:15px; }
.panel { background:white; border:1px solid #E8EAF2; border-radius:18px; padding:19px 21px; box-shadow:0 5px 20px rgba(24,42,66,.035); height:100%; }
.panel-dark { background:linear-gradient(135deg,#DCEBFA,#F8E2EC); color:#34415B; border-radius:18px; padding:20px 22px; height:100%; }
.panel-dark h3,.panel-dark p { color:#34415B; }
.pill { display:inline-block; padding:5px 10px; border-radius:999px; font-size:.72rem; font-weight:800; letter-spacing:.04em; }
.pill-coral { background:#F8E2EC; color:#9A5574; }
.pill-teal { background:#E1F3EE; color:#397E73; }
.pill-gold { background:#FFF3DF; color:#98743B; }
.pill-blue { background:#DCEBFA; color:#5279A7; }
.kpi-note { color:#7C879D; font-size:.78rem; margin-top:3px; }
.big-number { font-family:'Manrope',sans-serif; font-size:2rem; font-weight:800; color:#34415B; }
.disclaimer { border-left:4px solid #E8C98D; background:#FFF3DF; border-radius:10px; padding:12px 15px; color:#856B42; font-size:.82rem; margin-top:20px; }
.feature-chip { display:inline-block; background:#F0F2F8; border:1px solid #E8EAF2; border-radius:9px; padding:7px 10px; margin:3px; color:#34445A; font-size:.8rem; font-weight:600; }
.zone { border-radius:15px; padding:14px 17px; border:1px solid; margin:5px 0; }
.zone h4 { margin:0 0 3px; font-size:1rem; }
.zone p { margin:0; font-size:.83rem; }
div[data-testid="stFileUploader"] { background:white; border-radius:14px; }
.small-muted { color:#7C879D; font-size:.78rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Load paper-aligned artifacts
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the research model...")
def load_bundle():
    return ih.load_artifacts(str(ART))

@st.cache_data(show_spinner=False)
def read_artifact_csv(name: str):
    return pd.read_csv(ART / name)

A = None
LOAD_ERROR = None
try:
    A = load_bundle()
    CFG = A["cfg"]
except Exception as exc:
    CFG = json.loads((ART / "config.json").read_text(encoding="utf-8"))
    LOAD_ERROR = str(exc)

FEATURES = CFG["all_features"]
SELECTED = CFG["features"]
LABELS = CFG["feature_labels"]
FEATURE_LABELS = {
    "radius_mean":"Mean radius","texture_mean":"Mean texture","perimeter_mean":"Mean perimeter","area_mean":"Mean area",
    "smoothness_mean":"Mean smoothness","compactness_mean":"Mean compactness","concavity_mean":"Mean concavity",
    "concave points_mean":"Mean concave points","symmetry_mean":"Mean symmetry","fractal_dimension_mean":"Mean fractal dimension",
    "radius_se":"Radius SE","texture_se":"Texture SE","perimeter_se":"Perimeter SE","area_se":"Area SE",
    "smoothness_se":"Smoothness SE","compactness_se":"Compactness SE","concavity_se":"Concavity SE",
    "concave points_se":"Concave points SE","symmetry_se":"Symmetry SE","fractal_dimension_se":"Fractal dimension SE",
    "radius_worst":"Worst radius","texture_worst":"Worst texture","perimeter_worst":"Worst perimeter","area_worst":"Worst area",
    "smoothness_worst":"Worst smoothness","compactness_worst":"Worst compactness","concavity_worst":"Worst concavity",
    "concave points_worst":"Worst concave points","symmetry_worst":"Worst symmetry","fractal_dimension_worst":"Worst fractal dimension"
}
ZONE_META = {
    "benign": ("Likely benign zone", "#8CCBBE", "#E1F3EE"),
    "uncertain": ("Uncertain zone", "#E8C98D", "#FFF3DF"),
    "malignant": ("Likely malignant zone", "#E9AFC5", "#F8E2EC"),
    "hijau": ("Likely benign zone", "#8CCBBE", "#E1F3EE"),
    "kuning": ("Uncertain zone", "#E8C98D", "#FFF3DF"),
    "merah": ("Likely malignant zone", "#E9AFC5", "#F8E2EC"),
}

def label_feature(f):
    return FEATURE_LABELS.get(f, f.replace("_", " ").replace("  ", " ").title())

def style_fig(fig, height=390, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=12,r=12,t=55,b=12),
        paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="DM Sans, sans-serif",color=INK,size=12),
        title=dict(font=dict(family="Manrope",size=16,color=INK)),
        hoverlabel=dict(bgcolor="white",font_size=12),
        legend=dict(orientation="h",yanchor="bottom",y=-.22,xanchor="center",x=.5) if legend else dict(visible=False),
    )
    fig.update_xaxes(gridcolor="#ECEEF5",zerolinecolor="#D9DFEA")
    fig.update_yaxes(gridcolor="#ECEEF5",zerolinecolor="#D9DFEA")
    return fig

def section(kicker,title,sub=""):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-sub">{sub}</div>',unsafe_allow_html=True)

def load_uploaded(file):
    if file is None: return None
    name=file.name.lower()
    if name.endswith(".csv"): return pd.read_csv(file)
    if name.endswith((".xlsx",".xls")): return pd.read_excel(file)
    raise ValueError("Please upload a CSV or Excel file.")

def normalise_diagnosis(s):
    m={"M":"Malignant","B":"Benign","1":"Malignant","0":"Benign","MALIGNANT":"Malignant","BENIGN":"Benign"}
    return s.astype(str).str.strip().str.upper().map(m).fillna(s.astype(str))

def validate_research_data(df):
    missing=[c for c in FEATURES if c not in df.columns]
    if missing: return False, f"Missing {len(missing)} required WDBC measurements: {', '.join(missing[:5])}" + ("..." if len(missing)>5 else "")
    numeric=df[FEATURES].apply(pd.to_numeric,errors="coerce")
    if numeric.isna().any().any(): return False,"Some required feature columns contain missing or non-numeric values."
    return True,"All 30 WDBC measurement columns are present and numeric."

def get_reference():
    return pd.read_csv(ART/"dataset_bersih.csv")

def add_zone(p):
    tl,th=CFG["thresholds"]["t_low"],CFG["thresholds"]["t_high"]
    if p < tl: return "benign"
    if p > th: return "malignant"
    return "uncertain"

def classify_batch(df):
    if A is None: raise RuntimeError("The model could not be loaded. Check the package versions in requirements.txt.")
    x=df[SELECTED].apply(pd.to_numeric,errors="coerce")
    if x.isna().any().any(): raise ValueError("Selected model features must contain numeric values without missing entries.")
    probs=A["model"].predict_proba(x)[:,1]
    out=df.copy()
    out["Estimated malignancy probability"]=probs
    out["Decision zone"]=[add_zone(float(p)) for p in probs]
    return out

def metric_row(items):
    cols=st.columns(len(items))
    for col,(lab,val,helptext) in zip(cols,items):
        with col: st.metric(lab,val,help=helptext)

def disclaimer():
    st.markdown('<div class="disclaimer"><b>Research prototype — not a medical device.</b> Outputs are dataset-specific model estimates, not diagnoses or clinical recommendations. They must not be used to make decisions about an individual’s care. External validation and clinical evaluation are required before any clinical use.</div>',unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Sidebar / navigation
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ✳ TUMOLYTICS")
    st.markdown("<div style='color:#526A88;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase'>Breast Data Intelligence</div>",unsafe_allow_html=True)
    st.markdown("---")
    page=st.radio("EXPLORE THE PLATFORM",["Overview","Data Explorer","Model Performance","Case Studio","Research Notes"],label_visibility="visible")
    st.markdown("---")
    st.markdown("### Bring your data")
    upload=st.file_uploader("Upload a WDBC dataset",type=["csv","xlsx","xls"],help="For exploration, upload a table containing all 30 WDBC feature columns. A diagnosis column is optional.")
    if upload:
        try:
            uploaded_df=load_uploaded(upload)
            ok,msg=validate_research_data(uploaded_df)
            if ok:
                st.success(f"Loaded {len(uploaded_df):,} rows")
            else:
                st.error(msg)
        except Exception as exc:
            uploaded_df=None
            st.error(str(exc))
    else:
        uploaded_df=None
    st.markdown("---")
    st.markdown("<div style='color:#526A88;font-size:.75rem'>WDBC · 569 observations · 30 measurements<br>Fixed research split · seed 42</div>",unsafe_allow_html=True)
    st.markdown("<div style='color:#73829B;font-size:.7rem;margin-top:15px'>An academic analytics experience</div>",unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page=="Overview":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">A clearer way to read the evidence</div>
      <h1>From cell measurements<br>to meaningful insight.</h1>
      <p>Explore a transparent, calibrated machine-learning study of the Wisconsin Diagnostic Breast Cancer dataset — from feature discovery to uncertainty-aware model outputs.</p>
      <div class="hero-foot">RESEARCH-LED · INTERACTIVE · EXPLAINABLE</div>
    </div>
    """,unsafe_allow_html=True)
    ref=get_reference()
    n=len(ref); benign=int((ref["diagnosis_kode"]=="B").sum()); malignant=int((ref["diagnosis_kode"]=="M").sum())
    metric_row([
        ("Study observations",f"{n:,}","Wisconsin Diagnostic Breast Cancer benchmark"),
        ("Measured features","30","Ten nuclear characteristics, each summarized three ways"),
        ("Selected features","5","Stability-based and collinearity-aware selection"),
        ("Final model","Logistic regression","Isotonic probability calibration"),
    ])
    st.write("")
    c1,c2=st.columns([1.15,.85],gap="large")
    with c1:
        section("THE STUDY AT A GLANCE","A compact model. A more careful decision rule.","The analysis prioritizes missed malignancies, probability reliability, and transparent uncertainty.")
        fig=go.Figure(data=[go.Pie(labels=["Benign","Malignant"],values=[benign,malignant],hole=.72,
             marker=dict(colors=[TEAL,CORAL],line=dict(color="white",width=4)),
             textinfo="label+percent",hovertemplate="%{label}: %{value} cases<extra></extra>")])
        fig.add_annotation(text=f"<b>{n}</b><br><span style='font-size:11px'>cases</span>",showarrow=False,font=dict(size=23,color=INK))
        st.plotly_chart(style_fig(fig,330,False),use_container_width=True)
        st.caption("The class proportions describe this benchmark sample; they are not population prevalence estimates.")
    with c2:
        section("HOLD-OUT SNAPSHOT","One untouched test set","114 observations · 42 malignant · 72 benign")
        tm=CFG["metrik_uji_ambang_0.5"]
        for label,value,detail in [
            ("ROC–AUC",f"{tm['roc_auc']:.3f}",f"95% CI {tm['roc_auc_CI95'][0]:.3f}–{tm['roc_auc_CI95'][1]:.3f}"),
            ("Recall",f"{tm['recall_ganas']:.3f}",f"95% CI {tm['recall_CI95'][0]:.3f}–{tm['recall_CI95'][1]:.3f}"),
            ("Specificity",f"{tm['spesifisitas']:.3f}",f"95% CI {tm['spesifisitas_CI95'][0]:.3f}–{tm['spesifisitas_CI95'][1]:.3f}"),
            ("Brier score",f"{tm['brier']:.4f}","Lower is better; measures probability error"),
        ]:
            st.markdown(f'<div class="panel" style="padding:12px 16px;margin-bottom:9px;display:flex;justify-content:space-between;align-items:center"><div><b>{label}</b><div class="small-muted">{detail}</div></div><div class="big-number" style="font-size:1.55rem">{value}</div></div>',unsafe_allow_html=True)
    st.write("")
    section("THE FIVE MEASUREMENTS","What the final model keeps","The selected set spans size, texture, smoothness, symmetry, and contour irregularity.")
    chips="".join(f'<span class="feature-chip">{label_feature(f)}</span>' for f in SELECTED)
    st.markdown(chips,unsafe_allow_html=True)
    st.write("")
    c1,c2,c3=st.columns(3,gap="medium")
    with c1:
        st.markdown('<div class="panel"><span class="pill pill-blue">01 · DISCOVER</span><h3 style="margin-top:12px">Explore the data</h3><p>Inspect class distributions, feature relationships, effect sizes, and correlation structure.</p></div>',unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel"><span class="pill pill-coral">02 · EVALUATE</span><h3 style="margin-top:12px">Understand performance</h3><p>Compare seven classifiers using nested cross-validation and review the independent hold-out evaluation.</p></div>',unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="panel"><span class="pill pill-teal">03 · INTERPRET</span><h3 style="margin-top:12px">Read uncertainty</h3><p>Explore calibration, the three-zone rule, model interpretation, and unsupervised structure.</p></div>',unsafe_allow_html=True)
    disclaimer()

# ---------------------------------------------------------------------
# Data Explorer
# ---------------------------------------------------------------------
elif page=="Data Explorer":
    section("DATA LAB","Explore the measurements","Use the built-in benchmark or upload your own WDBC-formatted dataset from the sidebar.")
    if uploaded_df is not None:
        ok,msg=validate_research_data(uploaded_df)
        if not ok: st.error(msg); st.stop()
        data=uploaded_df.copy()
        source="Uploaded dataset"
    else:
        data=get_reference().copy()
        source="Built-in WDBC reference"
    data[FEATURES]=data[FEATURES].apply(pd.to_numeric,errors="coerce")
    st.markdown(f'<span class="pill pill-blue">{source}</span>',unsafe_allow_html=True)
    diag_col=next((c for c in ["diagnosis","Diagnosis","diagnosis_kode","target","label"] if c in data.columns),None)
    if diag_col:
        data["Diagnosis label"]=normalise_diagnosis(data[diag_col])
    metric_row([
        ("Rows",f"{len(data):,}","Records in the selected dataset"),
        ("WDBC measurements","30","Required numeric feature columns"),
        ("Missing feature values",f"{int(data[FEATURES].isna().sum().sum()):,}","Across the 30 required columns"),
        ("Diagnosis labels","Available" if diag_col else "Not supplied","Optional for exploratory plots"),
    ])
    st.write("")
    t1,t2,t3=st.tabs(["Feature distributions","Relationships","Data quality"])
    with t1:
        f=st.selectbox("Choose a measurement",FEATURES,index=FEATURES.index("radius_worst"),format_func=label_feature)
        if diag_col:
            kind=st.radio("Chart type",["Violin","Box","Histogram"],horizontal=True)
            if kind=="Violin": fig=px.violin(data,x="Diagnosis label",y=f,color="Diagnosis label",box=True,points="outliers",color_discrete_map={"Benign":TEAL,"Malignant":CORAL})
            elif kind=="Box": fig=px.box(data,x="Diagnosis label",y=f,color="Diagnosis label",points="outliers",color_discrete_map={"Benign":TEAL,"Malignant":CORAL})
            else: fig=px.histogram(data,x=f,color="Diagnosis label",barmode="overlay",opacity=.68,nbins=35,color_discrete_map={"Benign":TEAL,"Malignant":CORAL})
        else:
            fig=px.histogram(data,x=f,nbins=35,color_discrete_sequence=[BLUE])
        fig.update_layout(title=f"Distribution of {label_feature(f).lower()}",xaxis_title=label_feature(f),yaxis_title="Observations")
        st.plotly_chart(style_fig(fig,420),use_container_width=True)
        st.dataframe(data[[f]+(["Diagnosis label"] if diag_col else [])].groupby("Diagnosis label")[f].describe().round(3) if diag_col else data[[f]].describe().round(3),use_container_width=True)
    with t2:
        c1,c2=st.columns(2)
        x=c1.selectbox("Horizontal axis",FEATURES,index=FEATURES.index("radius_worst"),format_func=label_feature,key="scatter_x")
        y=c2.selectbox("Vertical axis",FEATURES,index=FEATURES.index("concave points_mean"),format_func=label_feature,key="scatter_y")
        if diag_col:
            fig=px.scatter(data,x=x,y=y,color="Diagnosis label",color_discrete_map={"Benign":TEAL,"Malignant":CORAL},opacity=.72,hover_data=[diag_col])
        else:
            fig=px.scatter(data,x=x,y=y,opacity=.65,color_discrete_sequence=[BLUE])
        fig.update_layout(title="Feature relationship",xaxis_title=label_feature(x),yaxis_title=label_feature(y))
        st.plotly_chart(style_fig(fig,500),use_container_width=True)
        st.caption(f"Spearman correlation: **{data[[x,y]].corr(method='spearman').iloc[0,1]:.3f}**")
        corr_features=st.multiselect("Correlation matrix features",FEATURES,default=SELECTED,format_func=label_feature)
        if len(corr_features)>=2:
            cm=data[corr_features].corr(method="spearman")
            fig=px.imshow(cm,x=[label_feature(f) for f in corr_features],y=[label_feature(f) for f in corr_features],
                          color_continuous_scale="RdBu_r",zmin=-1,zmax=1,text_auto=".2f",aspect="auto")
            fig.update_layout(title="Spearman correlation matrix")
            st.plotly_chart(style_fig(fig,max(380,35*len(corr_features))),use_container_width=True)
    with t3:
        missing=data[FEATURES].isna().sum().sort_values(ascending=False)
        duplicates=int(data.duplicated(subset=FEATURES).sum())
        c1,c2=st.columns(2)
        c1.metric("Duplicate feature profiles",f"{duplicates:,}")
        c2.metric("Columns with missing values",f"{int((missing>0).sum())}")
        st.dataframe(pd.DataFrame({"Feature":[label_feature(f) for f in missing.index],"Missing values":missing.values}),hide_index=True,use_container_width=True)
        st.download_button("Download the current dataset as CSV",data.to_csv(index=False).encode("utf-8"),file_name="tumolytics_dataset.csv",mime="text/csv")
    disclaimer()

# ---------------------------------------------------------------------
# Model Performance
# ---------------------------------------------------------------------
elif page=="Model Performance":
    section("MODEL LAB","Performance, reliability & structure","The figures below reproduce the study outputs stored with the research package.")
    t1,t2,t3,t4=st.tabs(["Classifier benchmark","Hold-out evaluation","Three-zone framework","Unsupervised structure"])
    with t1:
        models=read_artifact_csv("perbandingan_model_nestedcv.csv").sort_values("F2",ascending=True)
        fig=go.Figure()
        fig.add_trace(go.Bar(x=models["F2"],y=models["Model"],orientation="h",error_x=dict(type="data",array=models["F2 (SD)"],visible=True),
                             marker_color=[CORAL if m=="Logistic Regression" else BLUE for m in models["Model"]],
                             hovertemplate="%{y}<br>F2 %{x:.3f}<extra></extra>"))
        fig.update_layout(title="Nested cross-validation · F₂ (mean ± SD)",xaxis_title="F₂ score",xaxis_range=[0,1.05])
        st.plotly_chart(style_fig(fig,420,False),use_container_width=True)
        show=models[["Model","Recall (ganas)","Spesifisitas","Presisi","F2","ROC-AUC","PR-AUC","Brier"]].copy()
        show.columns=["Classifier","Recall","Specificity","Precision","F₂","ROC–AUC","PR–AUC","Brier"]
        st.dataframe(show.round(3),hide_index=True,use_container_width=True)
        st.info("Logistic regression achieved the highest mean F₂ in the fixed-feature comparison. Corrected resampled tests did not establish a statistically significant advantage over the alternatives.")
        pair=read_artifact_csv("uji_berpasangan_model.csv")
        with st.expander("Review paired model comparisons"):
            st.dataframe(pair.rename(columns={"Model dibanding":"Compared model","metrik":"Metric","selisih rata-rata (Logistic Regression − model)":"Mean difference","t":"t statistic","p":"p-value"}).round(4),hide_index=True,use_container_width=True)
    with t2:
        tm=CFG["metrik_uji_ambang_0.5"]
        metric_row([
            ("ROC–AUC",f"{tm['roc_auc']:.3f}",f"95% CI {tm['roc_auc_CI95'][0]:.3f}–{tm['roc_auc_CI95'][1]:.3f}"),
            ("Recall",f"{tm['recall_ganas']:.3f}",f"95% CI {tm['recall_CI95'][0]:.3f}–{tm['recall_CI95'][1]:.3f}"),
            ("Specificity",f"{tm['spesifisitas']:.3f}",f"95% CI {tm['spesifisitas_CI95'][0]:.3f}–{tm['spesifisitas_CI95'][1]:.3f}"),
            ("Brier score",f"{tm['brier']:.4f}","Probability calibration error"),
        ])
        p,y,_=None,None,None
        if A is not None:
            ref=get_reference()
            test=ref[ref["split"]=="uji"].copy()
            p=A["model"].predict_proba(test[SELECTED])[:,1]
            y=(test["diagnosis_kode"]=="M").astype(int).to_numpy()
            fpr,tpr,_=__import__("sklearn.metrics",fromlist=["roc_curve"]).roc_curve(y,p)
            fig=go.Figure(go.Scatter(x=fpr,y=tpr,mode="lines",fill="tozeroy",line=dict(color=CORAL,width=3),name=f"ROC–AUC {tm['roc_auc']:.3f}"))
            fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color="#AAB4C0",dash="dash"))
            fig.update_layout(title="Hold-out ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate",xaxis_range=[0,1],yaxis_range=[0,1])
            st.plotly_chart(style_fig(fig,390),use_container_width=True)
            from sklearn.calibration import calibration_curve
            obs,pred=calibration_curve(y,p,n_bins=5,strategy="quantile")
            cal=go.Figure()
            cal.add_trace(go.Scatter(x=pred,y=obs,mode="lines+markers",line=dict(color=TEAL,width=3),name="Observed"))
            cal.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(color="#AAB4C0",dash="dash"),name="Ideal"))
            cal.update_layout(title="Hold-out calibration curve",xaxis_title="Mean predicted probability",yaxis_title="Observed malignant fraction",xaxis_range=[0,1],yaxis_range=[0,1])
            st.plotly_chart(style_fig(cal,390),use_container_width=True)
        st.caption("The hold-out set was reserved for final evaluation. All modelling decisions were made using training data only.")
    with t3:
        z=CFG["keselamatan_zona"]["uji"]
        tl,th=CFG["thresholds"]["t_low"],CFG["thresholds"]["t_high"]
        st.markdown(f'<div class="panel"><div class="section-kicker">TRAINING-DERIVED THRESHOLDS</div><div style="display:flex;gap:25px;flex-wrap:wrap"><div><div class="small-muted">Lower threshold</div><div class="big-number">{tl:.4f}</div></div><div><div class="small-muted">Upper threshold</div><div class="big-number">{th:.4f}</div></div></div><p class="small-muted">Thresholds were estimated from out-of-fold training probabilities, not from the hold-out test set.</p></div>',unsafe_allow_html=True)
        st.write("")
        zones=pd.DataFrame([
            {"Zone":"Likely benign","Cases":68,"Malignant":1,"Benign":67,"Color":TEAL},
            {"Zone":"Uncertain","Cases":9,"Malignant":4,"Benign":5,"Color":GOLD},
            {"Zone":"Likely malignant","Cases":37,"Malignant":37,"Benign":0,"Color":CORAL},
        ])
        # Values above are reconstructed from the manuscript's reported 59.6%, 7.9%, 32.5% and zone counts.
        fig=go.Figure()
        for name,color in [("Benign",TEAL),("Malignant",CORAL)]:
            fig.add_trace(go.Bar(name=name,x=zones["Zone"],y=zones[name],marker_color=color))
        fig.update_layout(title="Hold-out cases by decision zone",barmode="stack",xaxis_title="",yaxis_title="Cases")
        st.plotly_chart(style_fig(fig,390),use_container_width=True)
        a,b,c=st.columns(3)
        a.metric("Uncertain / deferred",f"{z['persen_kuning']:.1f}%","of hold-out cases")
        b.metric("Malignant in benign zone",str(z["ganas_di_hijau"]),"one case")
        c.metric("Benign in malignant zone",str(z["jinak_di_merah"]),"zero cases")
        st.warning("The safety targets were 0.98 for malignant-case sensitivity outside the benign zone and 0.98 for malignant-zone precision. In the 100-split analysis, mean safety sensitivity (0.974) and malignant-zone precision (0.975) remained slightly below these targets.")
        st.caption("The three zones are statistical categories for this dataset, not clinical decision thresholds.")
    with t4:
        ev=read_artifact_csv("evaluasi_clustering.csv")
        fig=go.Figure()
        for col,name,color in [("ARI_KMeans","K-means",BLUE),("ARI_Ward","Ward",PURPLE),("ARI_GMM","Gaussian mixture",CORAL)]:
            fig.add_trace(go.Scatter(x=ev["k"],y=ev[col],mode="lines+markers",name=name,line=dict(color=color,width=2.5)))
        fig.update_layout(title="Agreement with diagnosis · Adjusted Rand index",xaxis_title="Number of clusters (k)",yaxis_title="ARI")
        st.plotly_chart(style_fig(fig,390),use_container_width=True)
        k2=ev[ev["k"]==2].iloc[0]
        metric_row([("K-means ARI",f"{k2['ARI_KMeans']:.3f}","k = 2"),("Ward ARI",f"{k2['ARI_Ward']:.3f}","k = 2"),("GMM ARI",f"{k2['ARI_GMM']:.3f}","k = 2")])
        st.info("Unsupervised clustering reproduced the diagnostic split only partially. The Gaussian mixture model reached ARI = 0.774 at k = 2; this is evidence of structure, not a substitute for supervised validation.")
    disclaimer()

# ---------------------------------------------------------------------
# Case Studio
# ---------------------------------------------------------------------
elif page=="Case Studio":
    section("INTERACTIVE CASE STUDIO","Work with one case or a whole file","Enter the five selected measurements or upload a CSV/Excel file for batch scoring.")
    if A is None:
        st.error("The trained model could not be loaded. See the version warning below.")
        st.code(LOAD_ERROR or "Unknown model loading error")
        st.stop()
    t1,t2=st.tabs(["Single case","Batch upload"])
    with t1:
        st.markdown("The model uses the five measurements selected in the study. Values must use the same units and definitions as the WDBC dataset.")
        example=pd.read_csv(ART/"contoh_kasus.csv")
        chosen=st.selectbox("Load an illustrative benchmark case",["Manual entry"]+example["nama_contoh"].tolist())
        row=None if chosen=="Manual entry" else example[example["nama_contoh"]==chosen].iloc[0]
        with st.form("single_case"):
            cols=st.columns(2)
            vals={}
            for i,f in enumerate(SELECTED):
                lo,hi=CFG["valid_ranges"][f]
                default=float(row[f]) if row is not None else float(get_reference()[f].median())
                vals[f]=cols[i%2].number_input(label_feature(f),min_value=0.0,value=default,step=max((hi-lo)/1000,.0001),format="%.5f",help=f"Reference range: {lo:g} to {hi:g}")
            submit=st.form_submit_button("Generate research estimate",type="primary",use_container_width=True)
        if submit:
            result=ih.analyze_case(A,vals)
            st.session_state["case_result"]=result
            st.session_state["case_values"]=vals
        if "case_result" in st.session_state:
            r=st.session_state["case_result"]
            name,color,soft=ZONE_META[r["zone"]]
            st.markdown(f'<div class="zone" style="background:{soft};border-color:{color}"><h4 style="color:{color}">{name}</h4><p>Estimated malignancy probability: <b>{r["p"]:.1%}</b></p></div>',unsafe_allow_html=True)
            c1,c2=st.columns([.9,1.1])
            with c1:
                fig=go.Figure(go.Indicator(mode="gauge+number",value=r["p"]*100,number={"suffix":"%","font":{"size":30,"color":INK}},
                    gauge={"axis":{"range":[0,100]},"bar":{"color":color},"steps":[{"range":[0,CFG["thresholds"]["t_low"]*100],"color":"#E1F3EE"},{"range":[CFG["thresholds"]["t_low"]*100,CFG["thresholds"]["t_high"]*100],"color":"#FFF3DF"},{"range":[CFG["thresholds"]["t_high"]*100,100],"color":"#F8E2EC"}]}))
                fig.update_layout(title="Estimated probability",height=260,margin=dict(l=20,r=20,t=55,b=5),paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig,use_container_width=True)
            with c2:
                st.markdown("**What this output means**")
                st.write("The probability is a model estimate for this feature profile. The zone is assigned using thresholds derived from out-of-fold training predictions.")
                if r["warnings"]:
                    for w in r["warnings"]: st.warning(w)
                else: st.success("No input plausibility warning was triggered by the available checks.")
                st.markdown("**Nearest reference profiles**")
                sim=r["similar"].copy()
                sim.columns=["Reference ID","Reference label","Distance"]
                st.dataframe(sim.round(3),hide_index=True,use_container_width=True)
            contrib=r["contributions"].rename(index=lambda f: label_feature(f)).sort_values()
            fig=go.Figure(go.Bar(x=contrib.values,y=contrib.index,orientation="h",marker_color=[CORAL if v>0 else BLUE for v in contrib.values]))
            fig.update_layout(title="Feature contributions to the linear predictor",xaxis_title="Contribution (log-odds scale)")
            st.plotly_chart(style_fig(fig,340,False),use_container_width=True)
            st.caption("Contributions explain the underlying linear predictor; they are not direct additive contributions to the isotonic-calibrated probability.")
    with t2:
        st.markdown("Upload a case table containing the five selected feature columns. Additional columns are retained in the downloadable result.")
        st.code(", ".join(SELECTED),language="text")
        batch_file=st.file_uploader("Upload case table",type=["csv","xlsx","xls"],key="batch_file")
        if batch_file:
            try:
                batch=load_uploaded(batch_file)
                missing=[f for f in SELECTED if f not in batch.columns]
                if missing:
                    st.error("Missing required model features: "+", ".join(missing))
                else:
                    scored=classify_batch(batch)
                    counts=scored["Decision zone"].value_counts()
                    metric_row([("Cases scored",f"{len(scored):,}","Uploaded records"),("Likely benign",f"{counts.get('benign',0):,}","Model zone"),("Uncertain",f"{counts.get('uncertain',0):,}","Model zone"),("Likely malignant",f"{counts.get('malignant',0):,}","Model zone")])
                    st.dataframe(scored,use_container_width=True,hide_index=True)
                    st.download_button("Download scored cases",scored.to_csv(index=False).encode("utf-8"),file_name="tumolytics_scored_cases.csv",mime="text/csv")
            except Exception as exc:
                st.error(f"Could not process the uploaded file: {exc}")
    disclaimer()

# ---------------------------------------------------------------------
# Research Notes
# ---------------------------------------------------------------------
else:
    section("RESEARCH COMPANION","Methods, interpretation & limitations","A concise guide to the design choices behind the dashboard.")
    t1,t2,t3=st.tabs(["Study design","Feature evidence","Limitations & files"])
    with t1:
        st.markdown("""
        <div class="panel">
        <h3>Leakage-aware evaluation protocol</h3>
        <ol>
          <li>Validate the 569-row WDBC dataset and encode malignant as 1.</li>
          <li>Create one stratified 80/20 training–test split (seed 42); reserve the test set.</li>
          <li>Describe class differences with Mann–Whitney U, Cliff’s delta and Benjamini–Hochberg FDR.</li>
          <li>Rank features by bootstrap stability and apply a collinearity filter.</li>
          <li>Compare seven classifiers using nested cross-validation: outer 5-fold × 2 repeats, inner 3-fold, with F₂ tuning.</li>
          <li>Select probability calibration by out-of-fold Brier score.</li>
          <li>Derive the three-zone thresholds from out-of-fold training probabilities only.</li>
          <li>Evaluate once on the hold-out set and assess stability over 100 repeated splits.</li>
        </ol></div>
        """,unsafe_allow_html=True)
        st.write("")
        st.markdown("**Calibration comparison**")
        cal=pd.DataFrame({"Method":["Isotonic","Uncalibrated","Sigmoid"],"Out-of-fold Brier score":[.0227,.0248,.0294]})
        fig=px.bar(cal,x="Method",y="Out-of-fold Brier score",color="Method",color_discrete_map={"Isotonic":TEAL,"Uncalibrated":BLUE,"Sigmoid":GOLD},text_auto=".4f")
        fig.update_layout(title="Calibration method selection · lower is better",showlegend=False)
        st.plotly_chart(style_fig(fig,350,False),use_container_width=True)
    with t2:
        t=read_artifact_csv("uji_mannwhitney_fdr.csv")
        t["Feature"]=[label_feature(x) for x in t["fitur"]]
        t=t.sort_values("cliffs_delta",key=lambda s:s.abs(),ascending=False)
        top=t.head(12).sort_values("cliffs_delta")
        fig=go.Figure(go.Bar(x=top["cliffs_delta"],y=top["Feature"],orientation="h",marker_color=[CORAL if v>0 else BLUE for v in top["cliffs_delta"]]))
        fig.update_layout(title="Largest class differences · Cliff’s delta",xaxis_title="Cliff’s delta")
        st.plotly_chart(style_fig(fig,430,False),use_container_width=True)
        st.caption("Positive values indicate that malignant observations tend to have higher measurements than benign observations.")
        coef=read_artifact_csv("koefisien_explainer_lr.csv").sort_values("koefisien_standar")
        fig=go.Figure(go.Bar(x=coef["koefisien_standar"],y=coef["label"].map(lambda x: x.replace("(terburuk)","(worst)").replace("(rata-rata)","(mean)").replace("Titik cekung","Concave points").replace("Radius","Radius").replace("Tekstur","Texture").replace("Kehalusan","Smoothness").replace("Simetri","Symmetry")),orientation="h",marker_color=[CORAL if v>0 else BLUE for v in coef["koefisien_standar"]]))
        fig.update_layout(title="Standardized logistic regression coefficients",xaxis_title="Change in log-odds per +1 SD")
        st.plotly_chart(style_fig(fig,350,False),use_container_width=True)
    with t3:
        st.markdown("""
        <div class="panel">
        <h3>What this study does not establish</h3>
        <ul>
          <li>The dataset is small, retrospective, and derived from a single source.</li>
          <li>No external or multi-centre validation has been performed.</li>
          <li>The labels are binary; grade, stage, clinical history and time are unavailable.</li>
          <li>The benchmark class proportions do not represent a screening population.</li>
          <li>Decision thresholds are dataset-specific statistical quantities, not clinical limits.</li>
          <li>The model estimates are not diagnoses and must not guide individual treatment decisions.</li>
        </ul>
        </div>
        """,unsafe_allow_html=True)
        st.write("")
        st.markdown("**Included research artifacts**")
        files=sorted([p.name for p in ART.iterdir() if p.is_file()])
        st.dataframe(pd.DataFrame({"Artifact":files}),hide_index=True,use_container_width=True)
        st.download_button("Download research configuration",json.dumps(CFG,indent=2).encode("utf-8"),file_name="tumolytics_config.json",mime="application/json")
    disclaimer()

if LOAD_ERROR:
    st.sidebar.warning("Model loading warning: check the pinned package versions in requirements.txt before using Case Studio.")
