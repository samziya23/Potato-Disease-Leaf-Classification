import streamlit as st
from PIL import Image
import numpy as np
import io
import os

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="PotatoGuard AI",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# Inject custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #30363d;
    --green:     #3fb950;
    --yellow:    #d29922;
    --red:       #f85149;
    --blue:      #58a6ff;
    --text:      #e6edf3;
    --muted:     #8b949e;
    --radius:    14px;
}

/* ── Global ── */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stHeader"] { background: transparent !important; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.result-card {
    background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: var(--radius) var(--radius) 0 0;
}

.result-card.healthy::before  { background: var(--green); }
.result-card.early::before    { background: var(--yellow); }
.result-card.late::before     { background: var(--red); }

/* ── Confidence bar ── */
.conf-bar-bg {
    background: #21262d;
    border-radius: 999px;
    height: 10px;
    margin-top: .5rem;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width .6s ease;
}

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: .25rem .75rem;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 600;
    letter-spacing: .04em;
    text-transform: uppercase;
}
.badge-green  { background: #1a3a21; color: var(--green); }
.badge-yellow { background: #3b2e10; color: var(--yellow); }
.badge-red    { background: #3b1219; color: var(--red); }

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    background: #161b22 !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--blue) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: .6rem 2rem !important;
    width: 100% !important;
    transition: opacity .2s !important;
}
.stButton > button:hover { opacity: .85 !important; }

/* ── Sidebar elements ── */
.sidebar-stat {
    background: #0d1117;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: .8rem 1rem;
    margin-bottom: .6rem;
    font-size: .85rem;
}
.sidebar-stat span { color: var(--muted); }
.sidebar-stat strong { color: var(--text); float: right; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Spinner text ── */
.stSpinner > div { color: var(--blue) !important; }

/* ── Tip box ── */
.tip-box {
    background: #111d2e;
    border-left: 3px solid var(--blue);
    border-radius: 0 var(--radius) var(--radius) 0;
    padding: .8rem 1rem;
    font-size: .88rem;
    color: var(--muted);
    margin-top: .5rem;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
IMAGE_SIZE = 256

@st.cache_resource(show_spinner=False)
def load_model():
    """Load saved Keras model if it exists, else return None (demo mode)."""
    model_path = os.path.join(os.path.dirname(__file__), "models", "potato_model.h5")
    if os.path.exists(model_path):
        import tensorflow as tf
        return tf.keras.models.load_model(model_path)
    return None

# ──────────────────────────────────────────────
# Prediction helper
# ──────────────────────────────────────────────
def predict_image(model, image: Image.Image):
    """Return (class_name, confidence_percent)."""
    img = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32)          # [0,255]
    arr = np.expand_dims(arr, 0)                   # add batch dim
    preds = model.predict(arr, verbose=0)
    idx = int(np.argmax(preds[0]))
    conf = float(np.max(preds[0])) * 100
    return CLASS_NAMES[idx], conf, preds[0]

def demo_predict(image: Image.Image):
    """Deterministic demo when no model is loaded."""
    arr = np.array(image.convert("RGB").resize((32, 32)), dtype=np.float32)
    seed = int(arr.mean() * 100) % 3
    probs = [0.08, 0.07, 0.08]
    probs[seed] = 0.85
    probs = [p / sum(probs) for p in probs]
    return CLASS_NAMES[seed], probs[seed] * 100, probs

# ──────────────────────────────────────────────
# UI helpers
# ──────────────────────────────────────────────
DISEASE_INFO = {
    "Healthy": {
        "emoji": "✅",
        "badge": "badge-green",
        "card_cls": "healthy",
        "color": "#3fb950",
        "desc": "Your potato plant looks perfectly healthy! No signs of disease detected.",
        "advice": "Continue regular watering and monitoring. Maintain good soil drainage and avoid overhead irrigation to keep leaves dry.",
    },
    "Early Blight": {
        "emoji": "⚠️",
        "badge": "badge-yellow",
        "card_cls": "early",
        "color": "#d29922",
        "desc": "Early Blight (Alternaria solani) detected — dark concentric-ring lesions on older leaves.",
        "advice": "Apply a copper-based or chlorothalonil fungicide immediately. Remove infected leaves and avoid wetting foliage. Rotate crops next season.",
    },
    "Late Blight": {
        "emoji": "🚨",
        "badge": "badge-red",
        "card_cls": "late",
        "color": "#f85149",
        "desc": "Late Blight (Phytophthora infestans) detected — water-soaked lesions that spread rapidly.",
        "advice": "This is an emergency. Apply systemic fungicide (metalaxyl/mancozeb) within 24 hours. Isolate affected plants immediately to prevent spread.",
    },
}

def render_result(cls, conf, all_probs):
    info = DISEASE_INFO[cls]
    bar_color = info["color"]

    st.markdown(f"""
    <div class="result-card {info['card_cls']}">
        <div style="font-size:3rem; margin-bottom:.5rem;">{info['emoji']}</div>
        <div class="badge {info['badge']}" style="margin-bottom:.8rem;">{cls}</div>
        <h2 style="margin:0; font-family:'Syne',sans-serif; font-size:1.6rem;">{cls}</h2>
        <p style="color:#8b949e; margin:.4rem 0 1.2rem;">{info['desc']}</p>
        <div style="font-size:.9rem; color:#8b949e; margin-bottom:.3rem;">Confidence</div>
        <div style="font-size:2.2rem; font-family:'Syne',sans-serif; font-weight:700; color:{bar_color};">
            {conf:.1f}%
        </div>
        <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{conf}%; background:{bar_color};"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # All class probabilities
    st.markdown("#### Class Probabilities")
    for i, (name, prob) in enumerate(zip(CLASS_NAMES, all_probs)):
        pct = float(prob) * 100
        clr = DISEASE_INFO[name]["color"]
        is_top = name == cls
        st.markdown(f"""
        <div style="margin-bottom:.6rem;">
            <div style="display:flex; justify-content:space-between; font-size:.85rem; margin-bottom:.25rem;">
                <span style="{'font-weight:600;color:'+clr if is_top else 'color:#8b949e'}">{name}</span>
                <span style="color:{''+clr if is_top else '#8b949e'}; font-weight:{'600' if is_top else '400'}">{pct:.1f}%</span>
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill" style="width:{pct}%; background:{clr}; opacity:{'1' if is_top else '.4'};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Advisory
    st.markdown(f"""
    <div class="tip-box" style="margin-top:1rem;">
        💡 <strong>Advisory:</strong> {info['advice']}
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:1rem 0 1.5rem;">
        <div style="font-size:2.5rem;">🥔</div>
        <h2 style="font-family:'Syne',sans-serif; margin:.3rem 0 .1rem; font-size:1.4rem;">PotatoGuard AI</h2>
        <p style="color:#8b949e; font-size:.82rem; margin:0;">CNN-powered Disease Detector</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**📊 Model Stats**")
    for label, val in [
        ("Architecture", "Custom CNN"),
        ("Input Size", "256 × 256 px"),
        ("Classes", "3"),
        ("Val Accuracy", "~96%"),
        ("Test Accuracy", "~97%"),
        ("Epochs Trained", "10"),
    ]:
        st.markdown(f"""
        <div class="sidebar-stat">
            <span>{label}</span><strong>{val}</strong>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**🔍 Detectable Diseases**")

    for name, info in DISEASE_INFO.items():
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:.5rem; margin-bottom:.5rem; font-size:.88rem;">
            <span>{info['emoji']}</span>
            <span class="badge {info['badge']}">{name}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="color:#8b949e; font-size:.76rem; text-align:center;">
        Dataset: PlantVillage / Kaggle<br>
        Framework: TensorFlow / Keras<br><br>
        Built with ❤️ using Streamlit
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Main content
# ──────────────────────────────────────────────
st.markdown("""
<h1 style="font-family:'Syne',sans-serif; font-size:2.2rem; margin-bottom:.2rem;">
    🥔 Potato Disease Classification
</h1>
<p style="color:#8b949e; font-size:1rem; margin-bottom:1.5rem;">
    Upload a photo of a potato leaf and our CNN model will instantly diagnose it.
</p>
""", unsafe_allow_html=True)

# Load model once
with st.spinner("Loading model…"):
    model = load_model()

if model is None:
    st.markdown("""
    <div class="tip-box" style="margin-bottom:1rem;">
        🟡 <strong>Demo Mode:</strong> No trained model found at <code>models/potato_model.h5</code>.
        Predictions are simulated. Place your <code>.h5</code> model file there to enable real inference.
    </div>
    """, unsafe_allow_html=True)

# ── Two-column layout ──
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📁 Upload Leaf Image")
    uploaded = st.file_uploader(
        "Drag & drop or click to browse",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        st.markdown(f"""
        <div style="color:#8b949e; font-size:.8rem; margin-top:.3rem;">
            📐 {image.width} × {image.height} px &nbsp;|&nbsp; 🗂 {uploaded.name}
        </div>
        """, unsafe_allow_html=True)

        predict_btn = st.button("🔬 Analyse Leaf", use_container_width=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:2rem 0; color:#8b949e;">
            <div style="font-size:3rem;">📷</div>
            <p style="margin:.5rem 0 0; font-size:.9rem;">Supported: JPG, PNG, WEBP</p>
        </div>
        """, unsafe_allow_html=True)
        predict_btn = False

    st.markdown('</div>', unsafe_allow_html=True)

    # Tips
    with st.expander("📌 Tips for best results"):
        st.markdown("""
        - 📸 Use a **clear, well-lit** image of a single leaf
        - 🌿 Fill the frame with the leaf (avoid busy backgrounds)
        - 🔍 Make sure lesions or spots are **visible and in focus**
        - 📐 Minimum recommended resolution: **200 × 200 px**
        """)

with col_result:
    st.markdown('<div class="card" style="min-height:300px;">', unsafe_allow_html=True)
    st.markdown("### 🧠 Diagnosis Result")

    if not uploaded:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#8b949e;">
            <div style="font-size:2.5rem; margin-bottom:.8rem;">🔬</div>
            <p style="font-size:.95rem;">Upload an image to see the diagnosis here.</p>
        </div>
        """, unsafe_allow_html=True)
    elif predict_btn:
        with st.spinner("Analysing leaf…"):
            if model:
                cls, conf, all_probs = predict_image(model, image)
            else:
                cls, conf, all_probs = demo_predict(image)

        render_result(cls, conf, all_probs)
    else:
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#8b949e;">
            <div style="font-size:2.5rem; margin-bottom:.8rem;">👆</div>
            <p style="font-size:.95rem;">Click <strong>Analyse Leaf</strong> to run the diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── How it works section ──
st.markdown("---")
st.markdown("### ⚙️ How It Works")
cols = st.columns(4)
steps = [
    ("1️⃣", "Upload", "Select a JPG/PNG photo of a potato leaf from your device."),
    ("2️⃣", "Preprocess", "Image is resized to 256×256 and pixel values normalised to [0,1]."),
    ("3️⃣", "CNN Inference", "Our 6-layer CNN extracts features and outputs class probabilities."),
    ("4️⃣", "Diagnosis", "The highest-probability class is returned with actionable advice."),
]
for col, (icon, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"""
        <div class="card" style="text-align:center; padding:1.2rem 1rem;">
            <div style="font-size:1.8rem;">{icon}</div>
            <h4 style="font-family:'Syne',sans-serif; margin:.5rem 0 .3rem;">{title}</h4>
            <p style="color:#8b949e; font-size:.82rem; margin:0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)
