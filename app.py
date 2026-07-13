"""
app.py  --  SkinScan Streamlit Application
A premium dark-themed UI for KNN-based skin lesion risk classification.
"""

import os
import io
import base64
import joblib
import numpy as np
import streamlit as st
from PIL import Image

from knn_model import predict, INV_LABEL, MALIGNANT_THRESHOLD

# -- Paths ---------------------------------------------------------------------
BASE_DIR    = os.path.dirname(__file__)
MODEL_PATH  = os.path.join(BASE_DIR, "knn_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "knn_scaler.pkl")
PATHS_PATH  = os.path.join(BASE_DIR, "knn_paths.pkl")
LABELS_PATH = os.path.join(BASE_DIR, "knn_labels.pkl")

# -- Page config ---------------------------------------------------------------
st.set_page_config(
    page_title="SkinScan -- Lesion Risk Analyser",
    page_icon="&#x1F52C;",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Custom CSS ----------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background: #0a0c10 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #111827 100%) !important;
    border-right: 1px solid #1f2937 !important;
}

.hero-title {
    font-size: 3.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6ee7b7 0%, #3b82f6 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center;
    color: #6b7280;
    font-size: 1.05rem;
    font-weight: 400;
    margin-bottom: 2.5rem;
}
.card {
    background: linear-gradient(145deg, #111827, #1a2233);
    border: 1px solid #1f2937;
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.2rem;
}
.card-sm {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.risk-badge {
    display: inline-block;
    padding: 0.35rem 1.1rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.risk-low      { background: #052e16; color: #34d399; border: 1px solid #065f46; }
.risk-moderate { background: #411a00; color: #fb923c; border: 1px solid #7c2d12; }
.risk-high     { background: #3b0a0a; color: #f87171; border: 1px solid #7f1d1d; }

.result-headline {
    font-size: 2rem;
    font-weight: 700;
    margin-top: 0.4rem;
    margin-bottom: 0.1rem;
}
.color-green  { color: #34d399; }
.color-orange { color: #fb923c; }
.color-red    { color: #f87171; }

.conf-track {
    background: #1f2937;
    border-radius: 999px;
    height: 12px;
    width: 100%;
    margin-top: 0.6rem;
    overflow: hidden;
}
.conf-fill-green  { height:100%;border-radius:999px;background:linear-gradient(90deg,#065f46,#34d399); }
.conf-fill-orange { height:100%;border-radius:999px;background:linear-gradient(90deg,#7c2d12,#fb923c); }
.conf-fill-red    { height:100%;border-radius:999px;background:linear-gradient(90deg,#7f1d1d,#f87171); }

/* malignancy meter -- multi-stop gradient (green -> yellow -> red) */
.malig-meter-track {
    background: #1f2937;
    border-radius: 999px;
    height: 16px;
    width: 100%;
    overflow: hidden;
    position: relative;
}
.malig-meter-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #34d399 0%, #facc15 45%, #f87171 75%, #dc2626 100%);
    transition: width 0.7s cubic-bezier(.4,0,.2,1);
}
.malig-meter-marker {
    position: absolute;
    top: -4px;
    height: 24px;
    width: 3px;
    background: #e5e7eb;
    border-radius: 2px;
    opacity: 0.7;
}

.disclaimer {
    background: #1c1400;
    border: 1px solid #78350f;
    border-radius: 10px;
    padding: 0.9rem 1.2rem;
    color: #d97706;
    font-size: 0.85rem;
    margin-top: 1.4rem;
}
.stat-chip {
    display: inline-block;
    background: #1f2937;
    border: 1px solid #374151;
    border-radius: 8px;
    padding: 0.35rem 0.8rem;
    font-size: 0.82rem;
    color: #9ca3af;
    margin: 0.2rem 0.2rem 0 0;
}
.stat-chip strong { color: #e5e7eb; }

[data-testid="stFileUploadDropzone"] {
    background: #111827 !important;
    border: 2px dashed #374151 !important;
    border-radius: 14px !important;
    color: #6b7280 !important;
}
[data-testid="stFileUploadDropzone"]:hover {
    border-color: #3b82f6 !important;
}
.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #4b5563;
    margin-bottom: 0.5rem;
}
.h-divider {
    border: none;
    border-top: 1px solid #1f2937;
    margin: 1.2rem 0;
}
</style>
""", unsafe_allow_html=True)


# -- Helpers -------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    knn    = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    paths  = joblib.load(PATHS_PATH)
    labels = joblib.load(LABELS_PATH)
    return knn, scaler, paths, labels


def pil_to_b64(img: Image.Image, size=(100, 100)) -> str:
    img_thumb = img.copy().convert("RGB")
    img_thumb.thumbnail(size)
    buf = io.BytesIO()
    img_thumb.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def risk_color(risk: str) -> str:
    return {"LOW": "green", "MODERATE": "orange", "HIGH": "red"}[risk]


def risk_css(risk: str) -> str:
    return {"LOW": "risk-low", "MODERATE": "risk-moderate", "HIGH": "risk-high"}[risk]


def conf_fill_class(risk: str) -> str:
    return {"LOW": "conf-fill-green",
            "MODERATE": "conf-fill-orange",
            "HIGH": "conf-fill-red"}[risk]


# -- Sidebar -------------------------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style='padding:0.4rem 0 1.4rem 0;'>
      <span style='font-size:1.5rem;font-weight:700;
                   background:linear-gradient(135deg,#6ee7b7,#3b82f6);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   background-clip:text;'>&#x1F52C; SkinScan</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='section-label'>About</div>
    <div class='card-sm' style='margin-bottom:1.2rem;'>
      <p style='color:#9ca3af;font-size:0.88rem;line-height:1.6;margin:0;'>
        SkinScan uses a <strong style='color:#e5e7eb;'>K-Nearest Neighbours</strong>
        classifier trained on dermoscopy images to assess the risk level of a
        skin lesion from a single uploaded photo.
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Model Details</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='card-sm'>
      <span class='stat-chip'><strong>Algorithm</strong> KNN</span>
      <span class='stat-chip'><strong>k</strong> 7 neighbours</span>
      <span class='stat-chip'><strong>Weights</strong> Distance</span>
      <span class='stat-chip'><strong>Features</strong> HOG + HSV + LBP + Asymmetry</span>
      <span class='stat-chip'><strong>Classes</strong> Benign &middot; Malignant</span>
      <span class='stat-chip'><strong>Train images</strong> ~9,605</span>
      <span class='stat-chip'><strong>Test accuracy</strong> 76.6%</span>
      <span class='stat-chip'><strong>Mal. threshold</strong> &ge;20%</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='h-divider'/>", unsafe_allow_html=True)
    st.markdown("""
    <div style='color:#374151;font-size:0.78rem;line-height:1.6;'>
      <strong style='color:#4b5563;'>Risk Levels</strong><br>
      <span style='color:#34d399;'>&#9679;</span> LOW &mdash; P(malignant) &lt; 20%<br>
      <span style='color:#fb923c;'>&#9679;</span> MODERATE &mdash; 20% &ndash; 55%<br>
      <span style='color:#f87171;'>&#9679;</span> HIGH &mdash; P(malignant) &ge; 55%<br><br>
      <strong style='color:#4b5563;'>Features used</strong><br>
      HOG shape descriptor, HSV colour histogram, LBP micro-texture, lesion asymmetry score.
    </div>
    """, unsafe_allow_html=True)


# -- Hero ----------------------------------------------------------------------

st.markdown("""
<div style='padding: 2.5rem 0 0.5rem 0;'>
  <div class='hero-title'>&#x1F52C; SkinScan</div>
  <div class='hero-sub'>Upload a skin lesion photo &mdash; KNN analyses it and flags your risk level</div>
</div>
""", unsafe_allow_html=True)

# -- Check model ---------------------------------------------------------------
model_ready = all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH,
                                               PATHS_PATH, LABELS_PATH])

if not model_ready:
    st.markdown("""
    <div style='background:#1c1400;border:1px solid #78350f;border-radius:12px;
                padding:1.2rem 1.6rem;margin-bottom:1.5rem;'>
      <strong style='color:#fbbf24;'>Model not trained yet.</strong><br>
      <span style='color:#d97706;font-size:0.9rem;'>
        Please run <code style='background:#0a0c10;padding:2px 6px;border-radius:4px;'>
        python train_and_save.py</code> first, then refresh this page.
      </span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# -- Load model ----------------------------------------------------------------
with st.spinner("Loading model..."):
    knn, scaler, train_paths, train_labels = load_model()

# -- Layout --------------------------------------------------------------------
col_upload, col_result = st.columns([1, 1.15], gap="large")

with col_upload:
    st.markdown("<div class='section-label'>Upload Lesion Image</div>",
                unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        st.markdown("<div class='section-label' style='margin-top:1rem;'>Preview</div>",
                    unsafe_allow_html=True)
        st.image(pil_img, width="content", caption="Uploaded image")

        w, h = pil_img.size
        st.markdown(f"""
        <div style='display:flex;gap:0.5rem;flex-wrap:wrap;margin-top:0.4rem;'>
          <span class='stat-chip'><strong>W</strong> {w}px</span>
          <span class='stat-chip'><strong>H</strong> {h}px</span>
          <span class='stat-chip'><strong>Mode</strong> {pil_img.mode}</span>
        </div>
        """, unsafe_allow_html=True)


# -- Results -------------------------------------------------------------------
with col_result:
    st.markdown("<div class='section-label'>Analysis Result</div>",
                unsafe_allow_html=True)

    if not uploaded:
        st.markdown("""
        <div class='card' style='min-height:220px;display:flex;
             flex-direction:column;align-items:center;justify-content:center;'>
          <span style='font-size:3rem;'>&#x1FA7A;</span>
          <p style='color:#4b5563;margin-top:0.8rem;font-size:0.95rem;'>
            Upload an image to see the analysis
          </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Analysing lesion..."):
            result = predict(pil_img, knn, scaler, train_paths, train_labels)

        label      = result["label"]
        risk       = result["risk_level"]
        confidence = result["confidence"]
        p_malig    = result["p_malig"]
        proba      = result["proba"]

        col_name   = risk_color(risk)
        css_risk   = risk_css(risk)
        fill_cls   = conf_fill_class(risk)
        conf_pct   = int(confidence * 100)
        malig_pct  = int(p_malig * 100)

        # k = number of neighbours (get from knn object)
        k_val = knn.n_neighbors
        mal_votes = int(round(proba[1] * k_val))
        ben_votes = k_val - mal_votes

        risk_emoji = {"LOW": "&#x2705;", "MODERATE": "&#x26A0;&#xFE0F;", "HIGH": "&#x1F6A8;"}[risk]
        risk_text  = {
            "LOW":      "Low Risk &mdash; Likely Benign",
            "MODERATE": "Moderate Risk &mdash; Uncertain",
            "HIGH":     "High Risk &mdash; Likely Malignant",
        }[risk]

        st.markdown(f"""
        <div class='card'>
          <div>
            <span class='risk-badge {css_risk}'>{risk} RISK</span>
          </div>
          <div class='result-headline color-{col_name}'>{risk_emoji} {risk_text}</div>
          <div style='color:#6b7280;font-size:0.9rem;margin-bottom:1.2rem;'>
            KNN verdict:
            <strong style='color:#e5e7eb;text-transform:capitalize;'>{label}</strong>
            &middot; {conf_pct}% confidence
          </div>

          <!-- Malignancy probability meter -->
          <div style='font-size:0.78rem;color:#6b7280;margin-bottom:0.4rem;
                      display:flex;justify-content:space-between;'>
            <span>MALIGNANCY PROBABILITY</span>
            <span style='color:#e5e7eb;font-weight:700;font-size:0.9rem;'>
              {malig_pct}%
            </span>
          </div>
          <div class='malig-meter-track'>
            <div class='malig-meter-fill' style='width:{malig_pct}%;'></div>
          </div>
          <div style='display:flex;justify-content:space-between;
                      font-size:0.72rem;color:#374151;margin-top:3px;'>
            <span>0% Benign</span>
            <span style='color:#fb923c;'>Threshold {int(MALIGNANT_THRESHOLD*100)}%</span>
            <span>100% Malignant</span>
          </div>

          <!-- Vote breakdown -->
          <hr class='h-divider'/>
          <div style='font-size:0.78rem;color:#6b7280;margin-bottom:0.6rem;'>
            KNN VOTE BREAKDOWN (k={k_val}, distance-weighted)
          </div>
          <div style='display:flex;gap:1rem;'>
            <div style='flex:1;'>
              <div style='color:#34d399;font-size:1.4rem;font-weight:700;'>
                {ben_votes} / {k_val}
              </div>
              <div style='color:#6b7280;font-size:0.8rem;'>Benign votes</div>
            </div>
            <div style='flex:1;'>
              <div style='color:#f87171;font-size:1.4rem;font-weight:700;'>
                {mal_votes} / {k_val}
              </div>
              <div style='color:#6b7280;font-size:0.8rem;'>Malignant votes</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # -- Nearest neighbours ------------------------------------------------
        nb_count = len(result["neighbours"])
        st.markdown(f"<div class='section-label' style='margin-top:0.4rem;'>Top-{nb_count} Nearest Neighbours</div>",
                    unsafe_allow_html=True)

        nb_cols = st.columns(nb_count)
        for i, (nb_path, nb_label) in enumerate(result["neighbours"]):
            with nb_cols[i]:
                try:
                    nb_img = Image.open(nb_path).convert("RGB")
                    b64    = pil_to_b64(nb_img, size=(90, 90))
                    clr    = "#34d399" if nb_label == "benign" else "#f87171"
                    st.markdown(f"""
                    <div style='text-align:center;background:#111827;
                                border:1px solid #1f2937;border-radius:10px;
                                padding:8px 4px;'>
                      <img src='data:image/jpeg;base64,{b64}'
                           style='width:80px;height:80px;object-fit:cover;
                                  border-radius:7px;display:block;margin:auto;'/>
                      <div style='font-size:0.7rem;font-weight:600;color:{clr};
                                  text-transform:uppercase;letter-spacing:0.05em;
                                  margin-top:5px;'>#{i+1} {nb_label}</div>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception:
                    st.markdown(f"<div style='color:#6b7280;font-size:0.7rem;'>#{i+1}</div>",
                                unsafe_allow_html=True)

        # -- Disclaimer --------------------------------------------------------
        st.markdown("""
        <div class='disclaimer'>
          &#x26A0;&#xFE0F; <strong>Medical Disclaimer:</strong> SkinScan is a
          research tool only and does <em>not</em> constitute medical advice or a
          clinical diagnosis. Always consult a qualified dermatologist for any
          skin concerns.
        </div>
        """, unsafe_allow_html=True)


# -- Footer --------------------------------------------------------------------
st.markdown("<hr class='h-divider' style='margin-top:2.5rem;'/>",
            unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center;color:#374151;font-size:0.8rem;padding-bottom:1.5rem;'>
  SkinScan &middot; KNN-powered dermoscopy analysis &middot;
  <span style='color:#4b5563;'>Melanoma Cancer Dataset</span>
</div>
""", unsafe_allow_html=True)
