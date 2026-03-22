import streamlit as st

import streamlit as st
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
from PIL import Image
import numpy as np
import os
import tempfile
from PIL import Image
import numpy as np
import os
import tempfile

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drone Fault Detector",
    page_icon="🛸",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
    background-color: #0a0e1a;
    color: #e0e6f0;
}

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f1628 50%, #0a0e1a 100%);
}

h1, h2, h3 {
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 2px;
}

/* Header */
.header-block {
    background: linear-gradient(90deg, #00d4ff11, #0066ff22, transparent);
    border-left: 3px solid #00d4ff;
    padding: 18px 28px;
    margin-bottom: 28px;
    border-radius: 0 8px 8px 0;
}
.header-block h1 {
    font-size: 2rem;
    color: #00d4ff;
    margin: 0;
    text-shadow: 0 0 20px #00d4ff88;
}
.header-block p {
    color: #8899bb;
    margin: 4px 0 0;
    font-size: 0.9rem;
    font-weight: 300;
}

/* Model toggle */
.model-card {
    background: #111827;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
    transition: border-color 0.3s;
}
.model-card:hover {
    border-color: #00d4ff55;
}
.model-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #00d4ff;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.active-model {
    font-size: 1.1rem;
    font-weight: 600;
    color: #ffffff;
}

/* Result box */
.result-box {
    background: #0d1526;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 16px;
    margin-top: 12px;
}
.fault-tag {
    display: inline-block;
    background: #ff4b4b22;
    border: 1px solid #ff4b4b88;
    color: #ff6b6b;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.82rem;
    font-family: 'Share Tech Mono', monospace;
    margin: 3px;
}
.ok-tag {
    display: inline-block;
    background: #00ff8822;
    border: 1px solid #00ff8888;
    color: #00ff88;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.82rem;
    font-family: 'Share Tech Mono', monospace;
    margin: 3px;
}
.conf-bar-bg {
    background: #1e2d4a;
    border-radius: 4px;
    height: 6px;
    margin-top: 6px;
}
.conf-bar {
    background: linear-gradient(90deg, #00d4ff, #0066ff);
    border-radius: 4px;
    height: 6px;
}

/* Stats row */
.stat-pill {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 50px;
    padding: 8px 20px;
    text-align: center;
    font-family: 'Share Tech Mono', monospace;
}
.stat-num {
    font-size: 1.6rem;
    color: #00d4ff;
    display: block;
}
.stat-lbl {
    font-size: 0.7rem;
    color: #556688;
    letter-spacing: 2px;
}

/* Upload zone */
.upload-hint {
    color: #445577;
    font-size: 0.82rem;
    font-style: italic;
    margin-top: 6px;
}

/* Divider */
hr {
    border-color: #1e2d4a;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-block">
    <h1>🛸 DRONE FAULT INSPECTOR</h1>
    <p>AI-powered fault detection · Power Lines &amp; PV Solar Panels</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ CONFIGURATION")
    st.markdown("---")

    # Model paths
    st.markdown('<div class="model-label">MODEL PATHS</div>', unsafe_allow_html=True)
    model1_path = st.text_input("Power Lines model (.pt)", value="models/powerlines.pt", key="m1")
    model2_path = st.text_input("PV Panels model (.pt)", value="models/pvpanels.pt", key="m2")

    st.markdown("---")

    # Model switch
    st.markdown('<div class="model-label">ACTIVE MODEL</div>', unsafe_allow_html=True)
    model_choice = st.radio(
        "",
        ["⚡ Power Lines", "☀️ PV Solar Panels"],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Confidence threshold
    st.markdown('<div class="model-label">CONFIDENCE THRESHOLD</div>', unsafe_allow_html=True)
    conf_threshold = st.slider("", 0.1, 0.95, 0.25, 0.05, label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<p style="color:#334466;font-size:0.75rem;">Models must be in the same folder as app.py, or enter the full path above.</p>', unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path):
    try:
        return YOLO(path), None
    except Exception as e:
        return None, str(e)

active_path = model1_path if "Lines" in model_choice else model2_path
active_label = "Power Lines" if "Lines" in model_choice else "PV Solar Panels"

model, model_err = load_model(active_path)

# Active model status
col_a, col_b = st.columns([2, 1])
with col_a:
    st.markdown(f"""
    <div class="model-card">
        <div class="model-label">ACTIVE MODEL</div>
        <div class="active-model">{"⚡" if "Lines" in model_choice else "☀️"} {active_label}</div>
        <div style="color:#556688;font-size:0.8rem;margin-top:4px;">{active_path}</div>
        {"<div style='color:#00ff88;font-size:0.78rem;margin-top:6px;'>✓ Loaded successfully</div>" if model else f"<div style='color:#ff4b4b;font-size:0.78rem;margin-top:6px;'>✗ {model_err}</div>"}
    </div>
    """, unsafe_allow_html=True)
with col_b:
    st.markdown(f"""
    <div class="model-card" style="text-align:center;">
        <div class="model-label">THRESHOLD</div>
        <div style="font-size:2rem;color:#00d4ff;font-family:'Share Tech Mono',monospace;">{int(conf_threshold*100)}%</div>
        <div style="color:#556688;font-size:0.75rem;">min confidence</div>
    </div>
    """, unsafe_allow_html=True)

# ── Upload ─────────────────────────────────────────────────────────────────────
st.markdown("### 📁 UPLOAD IMAGES")
uploaded_files = st.file_uploader(
    "Drop images here",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)
st.markdown('<p class="upload-hint">Supports JPG, PNG, BMP, WEBP · Multiple files allowed</p>', unsafe_allow_html=True)

# ── Run detection ───────────────────────────────────────────────────────────────
if uploaded_files:
    if not model:
        st.error(f"⚠️ Model could not be loaded: {model_err}\n\nCheck the path in the sidebar.")
    else:
        st.markdown("---")
        st.markdown(f"### 🔍 RESULTS — {len(uploaded_files)} image(s)")

        total_faults = 0
        total_detections = 0

        for i, uploaded_file in enumerate(uploaded_files):
            image = Image.open(uploaded_file).convert("RGB")
            img_array = np.array(image)

            with st.spinner(f"Analyzing {uploaded_file.name}..."):
                results = model.predict(img_array, conf=conf_threshold, verbose=False)

            result = results[0]
            boxes = result.boxes
            annotated = Image.fromarray(result.plot())

            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown(f'<div style="color:#8899bb;font-size:0.8rem;font-family:\'Share Tech Mono\',monospace;margin-bottom:6px;">IMAGE {i+1:02d} · {uploaded_file.name}</div>', unsafe_allow_html=True)
                st.image(annotated, use_container_width=True)

            with col2:
                st.markdown('<div style="color:#8899bb;font-size:0.8rem;font-family:\'Share Tech Mono\',monospace;margin-bottom:6px;">DETECTION REPORT</div>', unsafe_allow_html=True)

                if boxes is not None and len(boxes) > 0:
                    total_detections += len(boxes)
                    total_faults += len(boxes)

                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id]
                        conf = float(box.conf[0])
                        conf_pct = int(conf * 100)

                        st.markdown(f"""
                        <div class="result-box">
                            <span class="fault-tag">⚠ {cls_name.upper()}</span>
                            <div style="color:#aabbcc;font-size:0.82rem;margin-top:8px;">
                                Confidence: <span style="color:#00d4ff;font-family:'Share Tech Mono',monospace;">{conf_pct}%</span>
                            </div>
                            <div class="conf-bar-bg">
                                <div class="conf-bar" style="width:{conf_pct}%;"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-box">
                        <span class="ok-tag">✓ NO FAULTS DETECTED</span>
                        <div style="color:#556688;font-size:0.8rem;margin-top:8px;">
                            Image passed inspection at current threshold.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("---")

        # ── Summary stats ──────────────────────────────────────────────────────
        clean = len(uploaded_files) - sum(
            1 for f in uploaded_files
            if True  # placeholder; real count below
        )
        # Recount properly
        fault_images = 0
        for uploaded_file in uploaded_files:
            image = Image.open(uploaded_file).convert("RGB")
            img_array = np.array(image)
            res = model.predict(img_array, conf=conf_threshold, verbose=False)
            if res[0].boxes is not None and len(res[0].boxes) > 0:
                fault_images += 1

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="stat-pill"><span class="stat-num">{len(uploaded_files)}</span><span class="stat-lbl">IMAGES</span></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-pill"><span class="stat-num">{total_detections}</span><span class="stat-lbl">FAULTS FOUND</span></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="stat-pill"><span class="stat-num">{fault_images}</span><span class="stat-lbl">FAULTY IMAGES</span></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="stat-pill"><span class="stat-num">{len(uploaded_files)-fault_images}</span><span class="stat-lbl">CLEAN IMAGES</span></div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:60px 20px;color:#334466;">
        <div style="font-size:3rem;">🛸</div>
        <div style="font-family:'Share Tech Mono',monospace;letter-spacing:3px;margin-top:12px;">AWAITING IMAGES</div>
        <div style="font-size:0.85rem;margin-top:8px;">Upload images above to begin fault detection</div>
    </div>
    """, unsafe_allow_html=True)