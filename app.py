"""
Chest X-ray AI Analyzer
-----------------------
Streamlit front end for the Optimized Hybrid CNN-LSTM chest X-ray classifier
(MobileNetV2 features -> 1x1 projection -> Bidirectional LSTM -> Dense -> sigmoid).

Inference contract, mirrored from the training notebook:
  * Decode the upload to RGB with tf.io.decode_image(channels=3).
  * Resize to 224 x 224 with tf.image.resize(..., antialias=True).
  * Feed float32 pixels in the 0-255 range. MobileNetV2 scaling
    (preprocess_input) is part of the saved model graph, so it is NOT applied here.
  * The model outputs P(PNEUMONIA) from a sigmoid. Class 0 = NORMAL, class 1 = PNEUMONIA.
  * Predicted class = PNEUMONIA if P(PNEUMONIA) >= decision threshold, else NORMAL.
  * NORMAL probability = 1 - P(PNEUMONIA).
  * The decision threshold is read from optimized_hybrid_cnn_lstm_config.txt.

This application is for education and research only. It is not a diagnostic device.
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import os
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import streamlit as st
from PIL import Image

LOGGER = logging.getLogger("chest_xray_app")

# ---------------------------------------------------------------------------
# Project constants (must match the training notebook)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "optimized_hybrid_cnn_lstm.keras"
CONFIG_PATH = APP_DIR / "optimized_hybrid_cnn_lstm_config.txt"

IMG_SIZE = (224, 224)
CLASS_NAMES = ("NORMAL", "PNEUMONIA")  # index equals the training label id
NORMAL_ID, PNEUMONIA_ID = 0, 1
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"]
MAX_UPLOAD_MB = 10

# Reported in optimized_hybrid_cnn_lstm_test_metrics.csv (held-out test set, threshold 0.775).
# Shown as reported. This app does not recompute them.
REPORTED_TEST_METRICS = {
    "Accuracy": 0.8846153846153846,
    "Sensitivity (recall)": 0.9871794871794872,
    "Specificity": 0.7136752136752137,
    "ROC-AUC": 0.965318869165023,
}

NORMAL_COLOR = "#2DD4BF"     # teal
PNEUMONIA_COLOR = "#FB7185"  # rose

# Lung silhouette (viewBox 0 0 200 260), used for the logo and hero illustration.
LUNG_PATHS = (
    "M78 60C40 70 26 130 34 190C40 232 78 240 96 214C108 196 108 120 104 88C102 70 92 58 78 60Z "
    "M122 60C160 70 174 130 166 190C160 232 122 240 104 214C92 196 92 120 96 88C98 70 108 58 122 60Z"
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Values parsed from optimized_hybrid_cnn_lstm_config.txt."""

    threshold: float
    image_size: tuple[int, int]


@dataclass(frozen=True)
class Prediction:
    """One scored image. The digest ties a result to the exact uploaded bytes."""

    digest: str
    filename: str
    width: int
    height: int
    p_pneumonia: float
    p_normal: float
    threshold: float
    label: str


# ---------------------------------------------------------------------------
# Configuration and model loading
# ---------------------------------------------------------------------------
def parse_config(text: str) -> ModelConfig:
    """Parse the notebook-generated config file. Raises ValueError if anything is missing or invalid."""
    threshold_match = re.search(r"^Decision threshold:\s*([0-9]*\.?[0-9]+)", text, re.MULTILINE)
    if threshold_match is None:
        raise ValueError("'Decision threshold' was not found in the configuration file.")
    threshold = float(threshold_match.group(1))
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Decision threshold {threshold} must lie strictly between 0 and 1.")

    size_match = re.search(r"^Image size:\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", text, re.MULTILINE)
    if size_match is None:
        raise ValueError("'Image size' was not found in the configuration file.")
    image_size = (int(size_match.group(1)), int(size_match.group(2)))
    if image_size != IMG_SIZE:
        raise ValueError(f"Configuration image size {image_size} does not match the expected {IMG_SIZE}.")

    return ModelConfig(threshold=threshold, image_size=image_size)


@st.cache_data(show_spinner=False)
def load_config() -> ModelConfig:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH.name}. "
            "Place optimized_hybrid_cnn_lstm_config.txt next to app.py."
        )
    return parse_config(CONFIG_PATH.read_text(encoding="utf-8"))


def _is_git_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(64).startswith(b"version https://git-lfs.github.com")


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model once per server process. No architecture is rebuilt and no weights are downloaded."""
    import tensorflow as tf  # imported lazily so the page renders before TensorFlow initializes

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. Place optimized_hybrid_cnn_lstm.keras next to app.py."
        )
    if _is_git_lfs_pointer(MODEL_PATH):
        raise RuntimeError(
            "The model file is a Git LFS pointer, not the trained model. "
            "Run 'git lfs pull' or upload the real .keras file."
        )

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if tuple(model.input_shape) != (None, *IMG_SIZE, 3):
        raise ValueError(f"Unexpected model input shape {model.input_shape}; expected (None, 224, 224, 3).")
    if tuple(model.output_shape) != (None, 1):
        raise ValueError(f"Unexpected model output shape {model.output_shape}; expected (None, 1).")
    return model


# ---------------------------------------------------------------------------
# Image handling and inference
# ---------------------------------------------------------------------------
def read_image_info(file_bytes: bytes) -> tuple[int, int]:
    """Verify the upload is a readable image and return (width, height)."""
    with Image.open(BytesIO(file_bytes)) as probe:
        probe.verify()
    with Image.open(BytesIO(file_bytes)) as image:
        return image.width, image.height


def preprocess_for_model(file_bytes: bytes) -> np.ndarray:
    """Replicates the notebook's decode_resize(): RGB decode, antialiased resize, float32 in [0, 255]."""
    import tensorflow as tf

    image = tf.io.decode_image(file_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE, antialias=True)
    image = tf.cast(image, tf.float32)  # 0-255; MobileNetV2 scaling happens inside the model
    return tf.expand_dims(image, axis=0).numpy()


def score_image(file_bytes: bytes, filename: str, model, threshold: float) -> Prediction:
    """Run the model and apply the validated decision rule."""
    width, height = read_image_info(file_bytes)
    batch = preprocess_for_model(file_bytes)
    raw = model.predict(batch, verbose=0)
    p_pneumonia = float(np.asarray(raw, dtype=np.float64).reshape(-1)[0])
    if not math.isfinite(p_pneumonia) or not 0.0 <= p_pneumonia <= 1.0:
        raise ValueError(f"Model returned an invalid probability: {p_pneumonia}")

    label = CLASS_NAMES[PNEUMONIA_ID] if p_pneumonia >= threshold else CLASS_NAMES[NORMAL_ID]
    return Prediction(
        digest=hashlib.sha256(file_bytes).hexdigest()[:16],
        filename=filename,
        width=width,
        height=height,
        p_pneumonia=p_pneumonia,
        p_normal=1.0 - p_pneumonia,
        threshold=threshold,
        label=label,
    )


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render trusted HTML. Leading whitespace is stripped so Markdown never turns it into a code block."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def lung_svg(width: int, fill: str, stroke: str, extra_class: str = "") -> str:
    height = round(width * 1.3)
    return (
        f'<svg class="{extra_class}" width="{width}" height="{height}" viewBox="0 0 200 260" aria-hidden="true">'
        f'<path d="M100 14V112" fill="none" stroke="{stroke}" stroke-width="6" stroke-linecap="round"/>'
        f'<path d="{LUNG_PATHS}" fill="{fill}" stroke="{stroke}" stroke-width="5" stroke-linejoin="round"/>'
        "</svg>"
    )


def section_header(anchor: str, kicker: str, title: str, description: str) -> str:
    return (
        f'<div id="{anchor}" class="section-anchor"></div>'
        f'<div class="section-kicker">{html.escape(kicker)}</div>'
        f'<h2 class="section-title">{html.escape(title)}</h2>'
        f'<p class="section-desc">{html.escape(description)}</p>'
    )


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --navy-950: #050B1A;
  --navy-900: #0A1628;
  --navy-800: #10223F;
  --navy-700: #18325C;
  --cyan: #22D3EE;
  --cyan-soft: #67E8F9;
  --blue: #2563EB;
  --blue-soft: #93C5FD;
  --ink: #F1F5F9;
  --muted: #9FB3C8;
  --line: rgba(147, 197, 253, 0.18);
  --glass: linear-gradient(150deg, rgba(255, 255, 255, 0.10), rgba(255, 255, 255, 0.03));
  --shadow: 0 18px 48px rgba(2, 6, 23, 0.45);
}

html, body, .stApp {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(34, 211, 238, 0.16), transparent 60%),
    radial-gradient(900px 520px at 100% 0%, rgba(59, 130, 246, 0.20), transparent 55%),
    linear-gradient(180deg, var(--navy-950) 0%, var(--navy-900) 55%, var(--navy-800) 100%);
  background-attachment: fixed;
  color: var(--ink);
}

#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stHeaderActionElements"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 1.1rem; padding-bottom: 2.5rem; }

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 { color: var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
hr { border-color: var(--line) !important; }

.section-anchor { scroll-margin-top: 90px; position: relative; top: -10px; }

/* ----- Navigation ----- */
.nav {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
  gap: 0.8rem 1rem; padding: 0.75rem 1.1rem; margin-bottom: 1.4rem;
  border-radius: 18px; background: rgba(10, 22, 40, 0.72);
  backdrop-filter: blur(14px); border: 1px solid var(--line); box-shadow: var(--shadow);
}
.brand { display: flex; align-items: center; gap: 0.75rem; }
.brand-logo {
  width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--cyan), var(--blue));
  box-shadow: 0 0 24px rgba(34, 211, 238, 0.35);
}
.brand-name { font-weight: 800; font-size: 1.02rem; color: #fff; line-height: 1.2; }
.brand-sub { font-size: 0.68rem; color: var(--muted); font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; }
.nav-links { display: flex; gap: 0.35rem; flex-wrap: wrap; }
.nav-links a {
  color: var(--muted); text-decoration: none; padding: 0.5rem 0.95rem; border-radius: 999px;
  font-weight: 600; font-size: 0.9rem; transition: background 0.2s, color 0.2s;
}
.nav-links a:hover { color: #fff; background: rgba(34, 211, 238, 0.14); }

/* ----- Hero ----- */
.hero {
  position: relative; overflow: hidden; border-radius: 28px; padding: 3rem;
  background: linear-gradient(135deg, rgba(24, 50, 92, 0.86), rgba(10, 22, 40, 0.92));
  border: 1px solid var(--line); box-shadow: var(--shadow);
  display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 2rem; align-items: center;
}
.hero::before {
  content: ""; position: absolute; top: -220px; right: -160px; width: 560px; height: 560px;
  background: radial-gradient(circle, rgba(34, 211, 238, 0.26), transparent 62%); pointer-events: none;
}
.eyebrow {
  display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.35rem 0.8rem; border-radius: 999px;
  background: rgba(34, 211, 238, 0.12); border: 1px solid rgba(34, 211, 238, 0.35);
  color: var(--cyan-soft); font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
}
.hero h1 {
  font-size: 3rem; line-height: 1.08; font-weight: 800; margin: 1rem 0 0.9rem; letter-spacing: -0.03em;
  background: linear-gradient(90deg, #FFFFFF 10%, var(--cyan-soft) 90%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p.lead { color: var(--muted); font-size: 1.06rem; line-height: 1.7; max-width: 620px; margin: 0; }
.cta {
  display: inline-flex; align-items: center; gap: 0.55rem; margin-top: 1.5rem; padding: 0.9rem 1.5rem;
  border-radius: 14px; background: linear-gradient(135deg, var(--cyan), var(--blue));
  color: #04111F !important; font-weight: 800; text-decoration: none;
  box-shadow: 0 12px 30px rgba(34, 211, 238, 0.3); transition: transform 0.2s, box-shadow 0.2s;
}
.cta:hover { transform: translateY(-2px); box-shadow: 0 16px 40px rgba(34, 211, 238, 0.42); }
a.cta, a.cta:hover, .nav-links a, .nav-links a:hover { text-decoration: none !important; }
.hero-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem; margin-top: 1.8rem; }
.hero-stat { padding: 0.9rem; border-radius: 16px; background: rgba(255, 255, 255, 0.05); border: 1px solid var(--line); }
.hero-stat b { display: block; font-size: 1.2rem; color: #fff; }
.hero-stat span { font-size: 0.78rem; color: var(--muted); }
.hero-visual {
  position: relative; width: 100%; max-width: 340px; aspect-ratio: 1; margin: 0 auto; border-radius: 50%;
  display: grid; place-items: center; overflow: hidden;
  background: radial-gradient(circle, rgba(34, 211, 238, 0.22), rgba(34, 211, 238, 0) 66%);
  border: 1px solid rgba(34, 211, 238, 0.28);
}
.hero-visual svg { filter: drop-shadow(0 0 22px rgba(34, 211, 238, 0.45)); }
.hero-visual .scan {
  position: absolute; left: 14%; right: 14%; height: 2px; top: 16%;
  background: linear-gradient(90deg, transparent, var(--cyan), transparent);
  box-shadow: 0 0 18px var(--cyan); animation: scan 3.4s ease-in-out infinite;
}
@keyframes scan { 0% { top: 16%; } 50% { top: 84%; } 100% { top: 16%; } }

/* ----- Shared cards ----- */
.section-kicker { color: var(--cyan-soft); font-size: 0.76rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; margin-top: 2.6rem; }
.section-title { font-size: 1.9rem; font-weight: 800; letter-spacing: -0.02em; margin: 0.35rem 0 0.3rem; color: #fff; }
.section-desc { color: var(--muted); font-size: 1rem; line-height: 1.6; margin: 0 0 1.2rem; max-width: 760px; }
.glass {
  background: var(--glass); border: 1px solid var(--line); border-radius: 22px;
  padding: 1.4rem 1.5rem; box-shadow: var(--shadow); backdrop-filter: blur(12px);
}
.glass h4 { margin: 0 0 0.4rem; color: #fff; font-size: 1.05rem; }
.glass p { color: var(--muted); margin: 0; line-height: 1.6; font-size: 0.95rem; }
.empty-state { text-align: center; padding: 2.2rem 1.5rem; }
.empty-state .ring {
  width: 64px; height: 64px; margin: 0 auto 0.8rem; border-radius: 20px; display: grid; place-items: center;
  background: rgba(34, 211, 238, 0.12); border: 1px solid rgba(34, 211, 238, 0.3);
}
.empty-state h4 { color: #fff; font-size: 1.1rem; margin: 0 0 0.3rem; }
.empty-state p { color: var(--muted); margin: 0; font-size: 0.92rem; }
.file-meta { display: grid; grid-template-columns: auto 1fr; gap: 0.5rem 1rem; font-size: 0.92rem; margin: 0.6rem 0 1rem; }
.file-meta dt { color: var(--muted); }
.file-meta dd { margin: 0; color: #fff; font-weight: 600; overflow-wrap: anywhere; }
.chip {
  display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.3rem 0.7rem; border-radius: 999px;
  background: rgba(34, 211, 238, 0.10); border: 1px solid rgba(34, 211, 238, 0.28);
  color: var(--cyan-soft); font-size: 0.78rem; font-weight: 600; margin-right: 0.4rem;
}

/* ----- Results ----- */
.result-hero {
  --accent: #2DD4BF; position: relative; overflow: hidden; border-radius: 24px; padding: 1.8rem;
  background: linear-gradient(140deg, color-mix(in srgb, var(--accent) 20%, transparent), rgba(255, 255, 255, 0.03));
  border: 1px solid color-mix(in srgb, var(--accent) 50%, transparent);
  box-shadow: 0 18px 48px color-mix(in srgb, var(--accent) 16%, transparent);
  display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 1.5rem; align-items: center;
}
.class-badge {
  display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.35rem 0.85rem; border-radius: 999px;
  background: var(--accent); color: #06121F; font-weight: 800; letter-spacing: 0.08em; font-size: 0.78rem;
}
.class-name { font-size: 2.6rem; font-weight: 800; color: #fff; margin: 0.6rem 0 0.4rem; letter-spacing: -0.02em; }
.class-explain { color: var(--muted); line-height: 1.6; margin: 0; font-size: 0.98rem; }
.gauge-wrap { position: relative; width: 210px; height: 210px; margin: 0 auto; }
.gauge-wrap svg { width: 100%; height: 100%; transform: rotate(-90deg); overflow: visible; }
.gauge-track { fill: none; stroke: rgba(255, 255, 255, 0.09); stroke-width: 14; }
.gauge-value { fill: none; stroke-width: 14; stroke-linecap: round; transition: stroke-dashoffset 1.1s ease; }
.gauge-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.gauge-center b { font-size: 2.2rem; color: #fff; line-height: 1; }
.gauge-center span { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.12em; margin-top: 0.35rem; }
.bars { margin-top: 1.2rem; }
.bar-row { margin: 1.1rem 0 0.4rem; }
.bar-head { display: flex; justify-content: space-between; font-size: 0.9rem; color: var(--muted); margin-bottom: 0.45rem; }
.bar-head b { color: #fff; }
.bar-track { position: relative; height: 12px; border-radius: 999px; background: rgba(255, 255, 255, 0.08); }
.bar-fill { height: 100%; border-radius: 999px; transition: width 1s ease; }
.bar-threshold {
  position: absolute; top: -7px; bottom: -7px; width: 2px; margin-left: -1px;
  background: #fff; box-shadow: 0 0 8px rgba(255, 255, 255, 0.8);
}
.bar-threshold span {
  position: absolute; top: -20px; left: 50%; transform: translateX(-50%);
  font-size: 0.68rem; color: #fff; white-space: nowrap; opacity: 0.85;
}
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.9rem; margin: 1rem 0; }
.stat { padding: 1.1rem 1.1rem; border-radius: 18px; background: var(--glass); border: 1px solid var(--line); }
.stat .label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; }
.stat .value { font-size: 1.6rem; font-weight: 800; color: #fff; margin-top: 0.25rem; }
.stat .value small { font-size: 0.9rem; color: var(--muted); font-weight: 600; }

.notice {
  padding: 1rem 1.2rem; border-radius: 16px; margin-top: 1rem;
  background: rgba(251, 191, 36, 0.08); border: 1px solid rgba(251, 191, 36, 0.35);
  color: #FDE68A; font-size: 0.9rem; line-height: 1.6;
}

/* ----- About ----- */
.pipeline { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem; }
.step {
  padding: 1.25rem; border-radius: 20px; background: var(--glass); border: 1px solid var(--line);
  box-shadow: var(--shadow); position: relative;
}
.step-num {
  width: 34px; height: 34px; border-radius: 11px; display: grid; place-items: center; margin-bottom: 0.75rem;
  background: rgba(34, 211, 238, 0.15); color: var(--cyan-soft); font-weight: 800;
}
.step h4 { margin: 0 0 0.35rem; color: #fff; font-size: 1.02rem; }
.step p { margin: 0; color: var(--muted); font-size: 0.9rem; line-height: 1.55; }
.shape {
  display: inline-block; margin-top: 0.7rem; font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 0.78rem; color: var(--cyan-soft); background: rgba(34, 211, 238, 0.08); padding: 0.22rem 0.55rem; border-radius: 8px;
}
.spec-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.9rem; }
.spec { padding: 1rem 1.1rem; border-radius: 16px; background: rgba(255, 255, 255, 0.04); border: 1px solid var(--line); }
.spec .label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; }
.spec .value { font-size: 1.05rem; font-weight: 700; color: #fff; margin-top: 0.3rem; }

.footer {
  margin-top: 3rem; padding: 1.6rem; border-radius: 22px; border: 1px solid var(--line);
  background: rgba(10, 22, 40, 0.72); text-align: center; color: var(--muted); font-size: 0.9rem; line-height: 1.7;
}
.footer b { color: #fff; }

/* ----- Streamlit widget theming ----- */
[data-testid="stFileUploader"] section {
  background: rgba(255, 255, 255, 0.04); border: 1.5px dashed rgba(34, 211, 238, 0.45);
  border-radius: 18px; padding: 1.2rem; transition: border-color 0.2s, background 0.2s;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--cyan); background: rgba(34, 211, 238, 0.06); }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--muted) !important; }

.stButton > button {
  border-radius: 14px; font-weight: 700; padding: 0.6rem 1.2rem; border: 1px solid var(--line);
  background: rgba(255, 255, 255, 0.06); color: var(--ink); transition: all 0.2s ease;
}
.stButton > button:hover { border-color: var(--cyan); color: #fff; transform: translateY(-1px); }
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--cyan), var(--blue)); color: #04111F; border: none;
  box-shadow: 0 10px 26px rgba(34, 211, 238, 0.28);
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover { color: #04111F; box-shadow: 0 14px 34px rgba(34, 211, 238, 0.4); }
[data-testid="stImage"] img { border-radius: 18px; border: 1px solid var(--line); box-shadow: var(--shadow); }

@media (max-width: 1000px) {
  .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 860px) {
  .pipeline { grid-template-columns: 1fr; }
  .hero { grid-template-columns: 1fr; padding: 2rem 1.3rem; }
  .hero h1 { font-size: 2.2rem; }
  .hero-visual { max-width: 260px; }
  .hero-stats { grid-template-columns: 1fr; }
  .result-hero { grid-template-columns: 1fr; padding: 1.3rem; }
  .class-name { font-size: 2rem; }
  .nav { flex-direction: column; align-items: flex-start; }
  .section-title { font-size: 1.55rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page sections
# ---------------------------------------------------------------------------
def render_nav() -> None:
    render_html(
        f"""
        <div id="home" class="section-anchor"></div>
        <nav class="nav">
          <div class="brand">
            <div class="brand-logo">{lung_svg(22, "#04111F", "#04111F")}</div>
            <div>
              <div class="brand-name">Chest X-ray AI Analyzer</div>
              <div class="brand-sub">Pneumonia classification</div>
            </div>
          </div>
          <div class="nav-links">
            <a href="#home">Home</a>
            <a href="#analyze">Analyze X-ray</a>
            <a href="#about">About Model</a>
          </div>
        </nav>
        """
    )


def render_hero() -> None:
    render_html(
        f"""
        <section class="hero">
          <div>
            <span class="eyebrow">Hybrid CNN-LSTM · Medical imaging AI</span>
            <h1>AI-Powered Chest X-ray Analysis</h1>
            <p class="lead">
              Upload a chest X-ray and get a pneumonia probability from an Optimized Hybrid CNN-LSTM.
              A MobileNetV2 backbone extracts spatial features, a bidirectional LSTM reads them as a sequence,
              and a sigmoid head returns a score for NORMAL versus PNEUMONIA.
            </p>
            <a class="cta" href="#analyze">Analyze X-ray &rarr;</a>
            <div class="hero-stats">
              <div class="hero-stat"><b>224 × 224</b><span>Input resolution</span></div>
              <div class="hero-stat"><b>2 classes</b><span>NORMAL · PNEUMONIA</span></div>
              <div class="hero-stat"><b>49 steps</b><span>Spatial sequence length</span></div>
            </div>
          </div>
          <div class="hero-visual">
            {lung_svg(230, "rgba(34,211,238,0.14)", "#67E8F9")}
            <div class="scan"></div>
          </div>
        </section>
        """
    )


def render_analysis_section() -> None:
    render_html(
        section_header(
            "analyze",
            "Analyze",
            "Upload a chest X-ray",
            "Upload a chest X-ray in JPG, JPEG or PNG format. The image is resized to 224 × 224 pixels "
            "and scored by the trained model.",
        )
    )

    uploaded = st.file_uploader(
        "Chest X-ray image",
        type=ALLOWED_EXTENSIONS,
        key=f"xray_uploader_{st.session_state.uploader_version}",
        help=f"JPG, JPEG or PNG. Maximum {MAX_UPLOAD_MB} MB.",
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.session_state.prediction = None
        render_html(
            """
            <div class="glass empty-state">
              <div class="ring">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#67E8F9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                  <path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>
                </svg>
              </div>
              <h4>No X-ray selected</h4>
              <p>Drag a chest X-ray into the panel above, or click to browse your files.</p>
            </div>
            """
        )
        return

    file_bytes = uploaded.getvalue()
    if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"This file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller image.")
        return

    try:
        width, height = read_image_info(file_bytes)
    except Exception:
        st.error("This file could not be read as an image. Please upload a valid JPG, JPEG or PNG.")
        return

    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    size_kb = len(file_bytes) / 1024
    extension = uploaded.name.rsplit(".", 1)[-1].upper() if "." in uploaded.name else "IMAGE"

    preview_col, info_col = st.columns([1.05, 1], gap="large")
    with preview_col:
        with Image.open(BytesIO(file_bytes)) as preview:
            st.image(preview.convert("RGB"), caption="Uploaded X-ray preview", width=460)

    with info_col:
        render_html(
            f"""
            <div class="glass">
              <h4>Image details</h4>
              <dl class="file-meta">
                <dt>Filename</dt><dd>{html.escape(uploaded.name)}</dd>
                <dt>Dimensions</dt><dd>{width} × {height} px</dd>
                <dt>Format</dt><dd>{html.escape(extension)}</dd>
                <dt>File size</dt><dd>{size_kb:,.1f} KB</dd>
                <dt>Model input</dt><dd>224 × 224 px, RGB</dd>
              </dl>
              <span class="chip">Binary classification</span><span class="chip">Research use only</span>
            </div>
            """
        )
        analyze_clicked = st.button("Analyze Image", type="primary", key="analyze_button")
        st.button("Remove image", key="remove_button", on_click=clear_image)
        st.caption("To replace the image, drop a new file into the uploader above.")

    if analyze_clicked:
        try:
            config = load_config()
            with st.spinner("Running the hybrid CNN-LSTM model…"):
                model = load_model()
                st.session_state.prediction = score_image(file_bytes, uploaded.name, model, config.threshold)
        except Exception as exc:  # surfaced to the user; full traceback goes to the server log
            LOGGER.exception("Inference failed")
            st.error(f"Analysis could not be completed: {exc}")
            st.session_state.prediction = None
            return

    prediction: Prediction | None = st.session_state.prediction
    if prediction is None:
        return
    if prediction.digest != digest:
        st.info("A different image is now selected. Click Analyze Image to score it.")
        return

    render_results(prediction)
    render_image_information(prediction, file_bytes)


def gauge_svg(value: float, color: str) -> str:
    radius = 80
    circumference = 2 * math.pi * radius
    offset = circumference * (1 - value)
    return (
        '<div class="gauge-wrap">'
        '<svg viewBox="0 0 200 200" aria-hidden="true">'
        f'<circle cx="100" cy="100" r="{radius}" class="gauge-track"/>'
        f'<circle cx="100" cy="100" r="{radius}" class="gauge-value" stroke="{color}" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"/>'
        "</svg>"
        f'<div class="gauge-center"><b>{value * 100:.1f}%</b><span>P(pneumonia)</span></div>'
        "</div>"
    )


def probability_bar(label: str, value: float, color: str, threshold: float | None = None) -> str:
    marker = ""
    if threshold is not None:
        marker = f'<div class="bar-threshold" style="left:{threshold * 100:.2f}%"><span>threshold {threshold:.3f}</span></div>'
    return (
        '<div class="bar-row">'
        f'<div class="bar-head"><span>{label}</span><b>{value * 100:.1f}%</b></div>'
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width:{value * 100:.2f}%;background:linear-gradient(90deg,{color}55,{color})"></div>'
        f"{marker}"
        "</div></div>"
    )


def render_results(prediction: Prediction) -> None:
    is_pneumonia = prediction.label == CLASS_NAMES[PNEUMONIA_ID]
    accent = PNEUMONIA_COLOR if is_pneumonia else NORMAL_COLOR
    threshold_text = f"{prediction.threshold:.3f}"
    if is_pneumonia:
        explanation = (
            f"The pneumonia probability is at or above the validated decision threshold of {threshold_text}, "
            "so the model assigns this image to the PNEUMONIA class."
        )
        icon = (
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#06121F" stroke-width="3" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="10"/></svg>'
        )
    else:
        explanation = (
            f"The pneumonia probability is below the validated decision threshold of {threshold_text}, "
            "so the model assigns this image to the NORMAL class."
        )
        icon = (
            '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#06121F" stroke-width="3" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M5 12l4 4 10-10"/></svg>'
        )

    render_html(
        f"""
        <div class="section-kicker">Results</div>
        <h2 class="section-title">Prediction results</h2>
        <p class="section-desc">Scores are model outputs for research and education. They are not clinical certainty.</p>
        <div class="result-hero" style="--accent:{accent}">
          <div>
            <span class="class-badge">{icon} Predicted class</span>
            <div class="class-name">{prediction.label}</div>
            <p class="class-explain">{explanation}</p>
            <div class="bars">
              {probability_bar("PNEUMONIA probability", prediction.p_pneumonia, PNEUMONIA_COLOR, prediction.threshold)}
              {probability_bar("NORMAL probability (1 − P(pneumonia))", prediction.p_normal, NORMAL_COLOR)}
            </div>
          </div>
          <div>{gauge_svg(prediction.p_pneumonia, accent)}</div>
        </div>
        <div class="stat-grid">
          <div class="stat"><div class="label">Predicted class</div><div class="value">{prediction.label}</div></div>
          <div class="stat"><div class="label">Pneumonia probability</div><div class="value">{prediction.p_pneumonia * 100:.2f}<small>%</small></div></div>
          <div class="stat"><div class="label">Normal probability</div><div class="value">{prediction.p_normal * 100:.2f}<small>%</small></div></div>
          <div class="stat"><div class="label">Decision threshold</div><div class="value">{threshold_text}</div></div>
        </div>
        <div class="notice">
          <b>Not a diagnosis.</b> This score comes from a model trained on a single research dataset.
          It can be wrong, and it does not replace the judgement of a qualified clinician who reviews the full
          clinical picture and the original radiograph.
        </div>
        """
    )


def render_image_information(prediction: Prediction, file_bytes: bytes) -> None:
    render_html(
        section_header(
            "image-information",
            "Image analysis",
            "Image analysis information",
            "Details of the scored image and the decision that was applied to it.",
        )
    )
    thumb_col, facts_col = st.columns([0.9, 1.1], gap="large")
    with thumb_col:
        with Image.open(BytesIO(file_bytes)) as thumb:
            st.image(thumb.convert("RGB"), caption=prediction.filename, width=340)
    with facts_col:
        render_html(
            f"""
            <div class="glass">
              <dl class="file-meta" style="grid-template-columns:auto 1fr;font-size:1rem">
                <dt>Uploaded image</dt><dd>{html.escape(prediction.filename)}</dd>
                <dt>Original size</dt><dd>{prediction.width} × {prediction.height} px</dd>
                <dt>Model input</dt><dd>224 × 224 px (bilinear, antialiased)</dd>
                <dt>Predicted category</dt><dd>{prediction.label}</dd>
                <dt>Pneumonia probability</dt><dd>{prediction.p_pneumonia:.4f}</dd>
                <dt>Normal probability</dt><dd>{prediction.p_normal:.4f}</dd>
                <dt>Decision threshold</dt><dd>{prediction.threshold:.3f} (selected on validation data)</dd>
                <dt>Decision rule</dt><dd>PNEUMONIA if P(pneumonia) ≥ threshold, otherwise NORMAL</dd>
              </dl>
            </div>
            """
        )


def render_about_section() -> None:
    steps = [
        ("Input X-ray", "RGB image decoded and resized to 224 × 224 with antialiasing. Pixels stay in the 0–255 range.", "224 × 224 × 3"),
        ("MobileNetV2 backbone", "ImageNet-pretrained feature extractor. Frozen in stage 1, with the top 30 layers fine-tuned in stage 2.", "7 × 7 × 1280"),
        ("1 × 1 feature projection", "Convolution with ReLU reduces the channel depth while keeping the 7 × 7 spatial grid.", "7 × 7 × 256"),
        ("Spatial feature sequence", "The grid is read as 49 ordered positions, each a 256-dimensional feature vector.", "49 × 256"),
        ("Bidirectional LSTM", "48 units in each direction, read forward and backward, with 0.2 dropout. Output is concatenated.", "96"),
        ("Dense classification layer", "Dense 64 with ReLU and 0.35 dropout, then one sigmoid unit giving P(PNEUMONIA).", "1 · sigmoid"),
    ]
    step_html = "".join(
        f'<div class="step"><div class="step-num">{index}</div><h4>{html.escape(title)}</h4>'
        f"<p>{html.escape(text)}</p><span class=\"shape\">{shape}</span></div>"
        for index, (title, text, shape) in enumerate(steps, start=1)
    )
    metric_html = "".join(
        f'<div class="stat"><div class="label">{html.escape(name)}</div><div class="value">{value * 100:.1f}<small>%</small></div></div>'
        if name != "ROC-AUC"
        else f'<div class="stat"><div class="label">{html.escape(name)}</div><div class="value">{value:.3f}</div></div>'
        for name, value in REPORTED_TEST_METRICS.items()
    )

    render_html(section_header("about", "About", "About the model", "How the Optimized Hybrid CNN-LSTM reads a chest X-ray, from pixels to a probability."))
    render_html(f'<div class="pipeline">{step_html}</div>')

    st.write("")
    render_html(
        """
        <div class="spec-grid">
          <div class="spec"><div class="label">Task</div><div class="value">Binary classification</div></div>
          <div class="spec"><div class="label">Classes</div><div class="value">NORMAL = 0 · PNEUMONIA = 1</div></div>
          <div class="spec"><div class="label">Framework</div><div class="value">TensorFlow 2.21 / Keras 3</div></div>
          <div class="spec"><div class="label">Total parameters</div><div class="value">2,709,313</div></div>
          <div class="spec"><div class="label">Backbone</div><div class="value">MobileNetV2 (ImageNet)</div></div>
          <div class="spec"><div class="label">Output</div><div class="value">Sigmoid P(PNEUMONIA)</div></div>
        </div>
        """
    )

    st.write("")
    render_html(
        """
        <div class="glass">
          <h4>Training strategy</h4>
          <p>
            <b>Stage 1:</b> the MobileNetV2 backbone is frozen and the projection, LSTM and dense head are trained
            with Adam at 3e-4 (up to 10 epochs). <b>Stage 2:</b> the top 30 backbone layers are fine-tuned with Adam
            at 1e-5 (up to 15 epochs). BatchNorm layers stay frozen. Early stopping and checkpoints both monitor
            validation loss. The checkpoint with the lower validation loss is kept.
            The decision threshold is chosen on the validation set by maximising accuracy, then frozen before the
            single test-set evaluation. Class weighting is available in the notebook but is off by default.
          </p>
        </div>
        """
    )

    st.write("")
    render_html(
        f"""
        <div class="glass">
          <h4>Reported test-set results</h4>
          <p>Taken from the training notebook's held-out test evaluation at a threshold of 0.775. This app does not recompute them.</p>
          <div class="stat-grid">{metric_html}</div>
        </div>
        """
    )

    st.write("")
    render_html(
        """
        <div class="notice">
          <b>Limitations.</b> The model was trained and tested on a single public chest X-ray dataset. Performance
          may not carry over to other scanners, populations or clinical settings. Standard dataset splits do not by
          themselves guarantee patient-level independence. Sensitivity and specificity trade off against each other
          at the chosen threshold, so review both numbers before drawing any conclusion.
        </div>
        """
    )


def render_footer() -> None:
    render_html(
        """
        <footer class="footer">
          <div><b>Chest X-ray Pneumonia Classification</b></div>
          <div>Technology: Python · TensorFlow · MobileNetV2 · CNN-LSTM · Streamlit</div>
          <div style="margin-top:0.6rem">
            Educational and research use only. This tool is not a medical device and must not be used for diagnosis,
            treatment or any clinical decision.
          </div>
        </footer>
        """
    )


def init_state() -> None:
    st.session_state.setdefault("uploader_version", 0)
    st.session_state.setdefault("prediction", None)


def clear_image() -> None:
    st.session_state.uploader_version += 1
    st.session_state.prediction = None


def main() -> None:
    st.set_page_config(
        page_title="Chest X-ray AI Analyzer",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()
    init_state()
    render_nav()
    render_hero()
    render_analysis_section()
    render_about_section()
    render_footer()


if __name__ == "__main__":
    main()
