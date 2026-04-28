"""
=============================================================================
  Tata Steel – Binary Surface Crack Detection System
  Powered by MobileNetV2 Transfer Learning & Streamlit
=============================================================================
  Author : Aditya Kochar
  Purpose: Final Viva Demonstration – Real-Time Quality Inspection Interface
  Model  : best_binary_model.keras  (Sigmoid output → Crack / Not_Crack)
=============================================================================
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import tempfile
import os

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & GLOBAL STYLING
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tata Steel – Crack Detection",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS for enterprise-grade look
st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header banner ── */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0;
        font-weight: 400;
    }
    .tata-badge {
        display: inline-block;
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: #e2e8f0 !important;
    }

    /* ── Result cards ── */
    .result-card {
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin: 1rem 0;
        box-shadow: 0 4px 24px rgba(0,0,0,0.15);
    }
    .result-defect {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        border-left: 5px solid #ef4444;
    }
    .result-clean {
        background: linear-gradient(135deg, #052e16, #14532d);
        border-left: 5px solid #22c55e;
    }
    .result-card h2 {
        margin: 0 0 0.4rem 0;
        font-weight: 700;
    }
    .result-card p {
        margin: 0;
        font-size: 1.05rem;
    }
    .result-defect h2 { color: #fca5a5; }
    .result-defect p  { color: #fecaca; }
    .result-clean h2  { color: #86efac; }
    .result-clean p   { color: #bbf7d0; }

    /* ── Metric pill ── */
    .metric-pill {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 24px;
        font-weight: 700;
        font-size: 1.3rem;
        margin-top: 0.5rem;
    }
    .pill-red   { background: #ef4444; color: #fff; }
    .pill-green { background: #22c55e; color: #fff; }

    /* ── Info cards row ── */
    .info-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
    }
    .info-card h4 {
        color: #94a3b8;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0 0 0.4rem 0;
    }
    .info-card p {
        color: #f1f5f9;
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0;
    }

    /* ── Upload zone styling ── */
    [data-testid="stFileUploader"] > div {
        border-radius: 12px;
    }

    /* ── Hide default Streamlit elements ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR – MODEL UPLOAD & SYSTEM INFO
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏭 Control Panel")
    st.markdown("---")

    # ── Model Upload Section ──
    st.markdown("#### 📦 Model Upload")
    st.caption("Upload the trained `.keras` binary classification model.")

    model_file = st.file_uploader(
        "Select Model File",
        type=["keras"],
        help="Accepts .keras files only (TensorFlow SavedModel format).",
        key="model_uploader",
    )

    # ── State Management: Load model once & persist across reruns ──
    if model_file is not None:
        # Only reload when a new file is uploaded (different name or first load)
        if (
            "model" not in st.session_state
            or st.session_state.get("model_name") != model_file.name
        ):
            with st.spinner("⏳ Loading model into memory…"):
                try:
                    # Write uploaded bytes to a temp file so Keras can read it
                    tmp = tempfile.NamedTemporaryFile(
                        delete=False, suffix=".keras"
                    )
                    tmp.write(model_file.read())
                    tmp.close()

                    # Load with TensorFlow
                    st.session_state["model"] = tf.keras.models.load_model(
                        tmp.name
                    )
                    st.session_state["model_name"] = model_file.name

                    # Clean up temp file
                    os.unlink(tmp.name)

                    st.success(f"✅ Model loaded: **{model_file.name}**")
                except Exception as exc:
                    st.error(f"❌ Failed to load model: {exc}")
        else:
            st.success(f"✅ Model active: **{st.session_state['model_name']}**")
    else:
        st.info("⬆️ Upload a `.keras` model to begin.")

    st.markdown("---")

    # ── System Specs ──
    st.markdown("#### ⚙️ System Information")
    st.markdown(f"**TensorFlow** `{tf.__version__}`")
    gpu_list = tf.config.list_physical_devices("GPU")
    st.markdown(
        f"**GPU** {'`' + gpu_list[0].name + '`' if gpu_list else '`CPU mode`'}"
    )
    st.markdown(f"**Input Shape** `(224, 224, 3)`")
    st.markdown(f"**Output** `Sigmoid (Binary)`")

    st.markdown("---")
    st.caption("© 2025 Tata Steel · AI Quality Division")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA – HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="tata-badge">TATA STEEL · AI QUALITY INSPECTION</div>
    <h1>🔬 Binary Surface Crack Detection</h1>
    <p>Upload a steel plate scan below. The MobileNetV2-based model will classify it as
       <strong>Crack</strong> or <strong>Clean Surface</strong> in real time.</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA – IMAGE UPLOAD & INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
uploaded_image = st.file_uploader(
    "📷  Drag & drop a steel plate scan",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, PNG",
    key="image_uploader",
)

if uploaded_image is not None:
    # Open with PIL
    image = Image.open(uploaded_image)

    # ── Display uploaded image ──
    col_img, col_result = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown("#### 🖼️ Uploaded Scan")
        st.image(image, use_container_width=True, caption=uploaded_image.name)

    # ── Run inference if model is loaded ──
    with col_result:
        if "model" in st.session_state:
            st.markdown("#### 📊 Prediction Result")

            # ── Preprocessing Pipeline ──
            # 1. Convert to RGB (handles RGBA / grayscale edge cases)
            img_rgb = image.convert("RGB")
            # 2. Resize to model's expected input
            img_resized = img_rgb.resize((224, 224))
            # 3. Convert to numpy array
            img_array = np.array(img_resized, dtype=np.float32)
            # 4. Scale pixel values to [0, 1]
            img_array = img_array / 255.0
            # 5. Expand dims → (1, 224, 224, 3)
            img_batch = np.expand_dims(img_array, axis=0)

            # ── Prediction ──
            with st.spinner("🔍 Analysing surface…"):
                prediction = st.session_state["model"].predict(img_batch, verbose=0)

            # Sigmoid output: single float in [0, 1]
            probability = float(prediction[0][0])

            # ── Decision Logic ──
            if probability > 0.5:
                # ────── DEFECT DETECTED ──────
                confidence = probability * 100

                st.markdown(f"""
                <div class="result-card result-defect">
                    <h2>🚨 Defect Detected: Surface Crack</h2>
                    <p>The model has identified a surface crack on this steel plate
                       with high certainty. Immediate inspection is recommended.</p>
                    <div class="metric-pill pill-red">{confidence:.1f}% Confidence</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("")
                st.markdown("**Defect Probability**")
                st.progress(min(probability, 1.0))

            else:
                # ────── CLEAN SURFACE ──────
                confidence = (1.0 - probability) * 100

                st.markdown(f"""
                <div class="result-card result-clean">
                    <h2>✅ Quality Check Passed: Clean Surface</h2>
                    <p>No surface cracks detected. The steel plate meets
                       quality standards for further processing.</p>
                    <div class="metric-pill pill-green">{confidence:.1f}% Confidence</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("")
                st.markdown("**Clean Surface Probability**")
                st.progress(min(1.0 - probability, 1.0))

            # ── Detailed Metrics Row ──
            st.markdown("")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown("""
                <div class="info-card">
                    <h4>Raw Sigmoid</h4>
                    <p>{:.4f}</p>
                </div>
                """.format(probability), unsafe_allow_html=True)
            with m2:
                st.markdown("""
                <div class="info-card">
                    <h4>Classification</h4>
                    <p>{}</p>
                </div>
                """.format("CRACK" if probability > 0.5 else "CLEAN"), unsafe_allow_html=True)
            with m3:
                st.markdown("""
                <div class="info-card">
                    <h4>Threshold</h4>
                    <p>0.50</p>
                </div>
                """, unsafe_allow_html=True)

        else:
            # No model loaded yet
            st.warning(
                "⚠️ **No model loaded.** Please upload your `.keras` model "
                "file in the sidebar to enable predictions."
            )

else:
    # Landing state – no image uploaded yet
    st.markdown("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="info-card">
            <h4>Step 1</h4>
            <p>📦 Upload Model</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="info-card">
            <h4>Step 2</h4>
            <p>📷 Upload Image</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="info-card">
            <h4>Step 3</h4>
            <p>🔬 View Results</p>
        </div>
        """, unsafe_allow_html=True)
