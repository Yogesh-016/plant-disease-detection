"""
Plant Disease Detection - Streamlit Web App
Dataset : abdallahalidev/plantvillage-dataset (38 classes, color folder)
Run     : streamlit run app/app.py
"""

import sys
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).parent.parent / "src"))
from predict import PlantDiseasePredictor, SEVERITY_COLOR

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f4faf4; }
    .result-card {
        background: white;
        border-radius: 14px;
        padding: 22px 26px;
        margin: 12px 0;
        border-left: 6px solid #2ecc71;
        box-shadow: 0 3px 12px rgba(0,0,0,0.08);
    }
    .severity-severe   { border-left-color: #e74c3c !important; }
    .severity-moderate { border-left-color: #e67e22 !important; }
    .severity-none     { border-left-color: #2ecc71 !important; }
    .severity-unknown  { border-left-color: #95a5a6 !important; }
    .metric-box {
        background: #1a1a2e;
        color: white;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        margin: 4px 0;
    }
    .tag {
        display: inline-block;
        background: #eafaf1;
        color: #27ae60;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 13px;
        margin: 3px;
        border: 1px solid #a9dfbf;
    }
    .tag-red   { background:#fdecea; color:#e74c3c; border-color:#f5b7b1; }
    .tag-orange{ background:#fef5e7; color:#e67e22; border-color:#fad7a0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Plant Disease Detector")
    st.markdown("---")
    st.markdown("""
**How to use:**
1. Upload a clear leaf photo
2. Click **Analyze**
3. Get instant diagnosis + treatment

**Supported Plants (14):**
🍎 Apple · 🫐 Blueberry · 🍒 Cherry  
🌽 Corn · 🍇 Grape · 🍊 Orange  
🍑 Peach · 🫑 Pepper · 🥔 Potato  
🫐 Raspberry · 🌱 Soybean · 🎃 Squash  
🍓 Strawberry · 🍅 Tomato

**38 Disease Classes Total**
    """)
    st.markdown("---")
    st.markdown("""
**Tips for best results:**
- Use clear, well-lit images
- Focus on a single leaf
- Avoid blurry or dark photos
- Use the `color` folder images
    """)
    st.markdown("---")
    st.caption("Model: MobileNetV2 | Dataset: PlantVillage")
    st.caption("163k images · 38 classes · ~95% accuracy")


# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_predictor():
    model_path   = "models/plant_disease_model.h5"
    indices_path = "models/class_indices.json"
    if not Path(model_path).exists():
        return None
    return PlantDiseasePredictor(model_path, indices_path)


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.title("🌿 Plant Disease Detection")
st.markdown(
    "Upload a **plant leaf image** to detect diseases using deep learning "
    "(**MobileNetV2** trained on PlantVillage — 38 disease classes, 163k images)."
)

predictor = load_predictor()

if predictor is None:
    st.error("""
    ⚠️ **Model not found.** Please train the model first:
    ```bash
    python src/train.py
    ```
    Then restart the app.
    """)
    st.stop()

# ─────────────────────────────────────────────────────────────
# LAYOUT
# ─────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

# ── Upload Column ─────────────────────────────────────────────
with col_upload:
    st.subheader("📤 Upload Leaf Image")
    uploaded = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Clear, well-lit leaf photos give best results",
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded Image", use_container_width=True)

        # Show image metadata
        w, h = img.size
        st.caption(f"📐 Resolution: {w} × {h} px  |  Format: {uploaded.type}")

        analyze_btn = st.button(
            "🔍 Analyze Plant",
            type="primary",
            use_container_width=True,
        )
    else:
        st.info("👆 Upload a leaf image to get started")
        st.markdown("""
        <div style='text-align:center; padding:40px; color:#aaa;
                    border: 2px dashed #ccc; border-radius:12px; margin-top:10px;'>
            <div style='font-size:48px'>🌱</div>
            <div>Drag & drop or click to upload</div>
            <div style='font-size:12px; margin-top:6px'>JPG, PNG, WEBP supported</div>
        </div>
        """, unsafe_allow_html=True)
        analyze_btn = False


# ── Result Column ─────────────────────────────────────────────
with col_result:
    st.subheader("📊 Analysis Results")

    if uploaded and analyze_btn:
        with st.spinner("🧠 Analyzing leaf — please wait..."):
            # Save to temp file and predict
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                img.save(tmp.name)
                result = predictor.predict(tmp.name, top_k=5)

        pred   = result["top_prediction"]
        info   = result["disease_info"]
        sev    = info.get("severity", "unknown")
        conf   = pred["confidence"] * 100
        color  = result["severity_color"]

        # ── Result card ───────────────────────────────────────
        st.markdown(f"""
        <div class="result-card severity-{sev}">
            <h3 style="margin:0 0 8px">{info['status']}</h3>
            <div>
                <span class="tag">🌱 {info['plant']}</span>
                <span class="tag {'tag-red' if sev=='severe' else 'tag-orange' if sev=='moderate' else ''}">
                    ⚠️ {info['common_name']}
                </span>
            </div>
            <div style="margin-top:12px; font-size:15px;">
                <b>Confidence:</b> {conf:.1f}% &nbsp;|&nbsp;
                <b>Severity:</b> <span style="color:{color}; font-weight:bold">{sev.upper()}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Confidence progress bar ───────────────────────────
        st.progress(int(conf), text=f"Confidence: {conf:.1f}%")

        # ── Disease info tabs ─────────────────────────────────
        tab1, tab2 = st.tabs(["🩺 Diagnosis", "💊 Treatment"])

        with tab1:
            st.markdown(f"**Description:**")
            st.info(info["description"])

        with tab2:
            st.markdown(f"**Recommended Treatment:**")
            st.success(info["treatment"])

        # ── Top-5 bar chart ───────────────────────────────────
        st.markdown("#### Top-5 Predictions")
        top_k  = result["top_k"]
        labels = [r["class"].replace("__", " → ").replace("_", " ") for r in top_k]
        confs  = [r["confidence"] * 100 for r in top_k]
        colors = [color] + ["#bdc3c7"] * (len(top_k) - 1)

        fig = go.Figure(go.Bar(
            x            = confs,
            y            = labels,
            orientation  = "h",
            marker_color = colors,
            text         = [f"{c:.1f}%" for c in confs],
            textposition = "outside",
        ))
        fig.update_layout(
            height       = 260,
            margin       = dict(l=0, r=50, t=10, b=10),
            xaxis        = dict(range=[0, 115], showgrid=False, visible=False),
            yaxis        = dict(autorange="reversed"),
            plot_bgcolor = "rgba(0,0,0,0)",
            paper_bgcolor= "rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif uploaded and not analyze_btn:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#888;'>
            <div style='font-size:36px'>👆</div>
            <p>Click <b>Analyze Plant</b> to get results</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='text-align:center; padding:60px 20px; color:#aaa;'>
            <div style='font-size:48px'>🔬</div>
            <p>Results will appear here after analysis</p>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# MODEL INFO SECTION
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📚 Model & Dataset Information")

mc1, mc2, mc3, mc4, mc5 = st.columns(5)
metrics = [
    ("🧠 Architecture", "MobileNetV2"),
    ("📦 Dataset",      "PlantVillage"),
    ("🖼️ Images",       "163,000+"),
    ("🏷️ Classes",      "38 Diseases"),
    ("🎯 Val Accuracy", "~95%+"),
]
for col, (label, val) in zip([mc1, mc2, mc3, mc4, mc5], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-box">
            <div style='font-size:12px; opacity:0.7'>{label}</div>
            <div style='font-size:17px; font-weight:bold; margin-top:4px'>{val}</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# ALL 38 CLASSES TABLE
# ─────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 View All 38 Supported Disease Classes"):
    from predict import DISEASE_INFO
    rows = []
    for cls, info in DISEASE_INFO.items():
        rows.append({
            "Plant"       : info["plant"],
            "Disease"     : info["common_name"],
            "Status"      : info["status"],
            "Severity"    : info["severity"].upper(),
            "Folder Name" : cls,
        })

    import pandas as pd
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=400)
