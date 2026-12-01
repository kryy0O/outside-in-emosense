"""
Outside In: EmoSense AI — Complete Version
Stack: Python · Streamlit · DeepFace · OpenCV · Plotly · Pandas
Run:  streamlit run app.py
"""

import io
import json
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from deepface import DeepFace
from PIL import Image

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EmoSense AI",
    page_icon="🙂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── "Outside In" theme ────────────────────────────────────────────────────────
# Original playful theme: night-sky background, drifting emotion-colour glows,
# rounded friendly fonts, glass cards and pill navigation.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Nunito:wght@400;600;700;800&display=swap');

:root {
  --bg: #0b0920; --ink: #f6f3ff; --muted: #b3acd6; --faint: #7d76a3;
  --glass: rgba(255,255,255,0.055); --glass-2: rgba(255,255,255,0.09); --line: rgba(255,255,255,0.11);
  --happy: #FFD23F; --sad: #3D8BFF; --angry: #FF4D5E; --fear: #A66BFF;
  --surprise: #FF9F1C; --disgust: #2ED47A; --neutral: #A0A7B8;
  --rainbow: linear-gradient(90deg, #FFD23F, #FF9F1C, #FF4D5E, #A66BFF, #3D8BFF, #2ED47A);
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Nunito', system-ui, sans-serif !important;
}

/* Night-sky background with slowly drifting colour glows */
.stApp { background: var(--bg) !important; color: var(--ink); isolation: isolate; }
.stApp::before {
  content: ""; position: fixed; inset: -20%; z-index: -1; pointer-events: none;
  background:
    radial-gradient(38% 30% at 12% 18%, rgba(255,210,63,0.16), transparent 70%),
    radial-gradient(34% 30% at 88% 14%, rgba(61,139,255,0.18), transparent 70%),
    radial-gradient(36% 32% at 82% 86%, rgba(166,107,255,0.18), transparent 70%),
    radial-gradient(30% 26% at 14% 84%, rgba(255,77,94,0.13), transparent 70%),
    radial-gradient(26% 22% at 50% 52%, rgba(46,212,122,0.07), transparent 70%);
  animation: drift 26s ease-in-out infinite alternate;
}
@keyframes drift {
  0%   { transform: translate(0, 0) scale(1); }
  50%  { transform: translate(-3%, 2%) scale(1.05); }
  100% { transform: translate(2%, -2%) scale(1.02); }
}
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.2rem !important; max-width: 1240px; }

/* Top bar: invisible, but keep the open-sidebar button */
header[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stToolbarActions"], [data-testid="stDecoration"],
#MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {
  display: flex !important; visibility: visible !important;
}
[data-testid="stExpandSidebarButton"] {
  background: linear-gradient(135deg, #FF9F1C, #FF4D5E, #A66BFF) !important;
  border-radius: 999px; opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapseButton"] * {
  color: #ffffff !important; fill: #ffffff !important; opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: rgba(14, 11, 38, 0.82) !important; backdrop-filter: blur(14px);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * { color: var(--ink) !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--faint) !important; }

/* Radios → pills (sidebar = vertical nav, main = segmented chips) */
[role="radiogroup"] { gap: 6px !important; }
[role="radiogroup"] label > div:first-child { display: none !important; }
[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }
[role="radiogroup"] label {
  border-radius: 14px; padding: 9px 16px !important; margin: 0 !important;
  border: 1px solid transparent; transition: background .2s, border-color .2s; cursor: pointer;
}
[role="radiogroup"] label p { font-size: 15px !important; font-weight: 700 !important; color: var(--muted) !important; }
[role="radiogroup"] label:hover { background: var(--glass); }
[data-testid="stSidebar"] [role="radiogroup"] label { width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: var(--glass-2); border-color: var(--line); box-shadow: inset 3px 0 0 var(--happy);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: var(--ink) !important; }
[data-testid="stMain"] [role="radiogroup"] label { background: var(--glass); border-color: var(--line); border-radius: 999px; }
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked) { background: #f6f3ff; border-color: #f6f3ff; }
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked) p { color: #1a1540 !important; }
[data-testid="stRadio"] > label p { color: var(--faint) !important; font-size: 13px !important; }

/* Buttons */
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #FF9F1C 0%, #FF4D5E 50%, #A66BFF 100%) !important;
  color: #fff !important; border: none !important; border-radius: 999px !important;
  padding: 12px 26px !important; font-weight: 800 !important; font-size: 15px !important;
  box-shadow: 0 8px 24px rgba(255, 77, 94, 0.25); transition: transform .15s, box-shadow .15s !important;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  transform: translateY(-1px); box-shadow: 0 10px 30px rgba(166, 107, 255, 0.35);
}
button[kind="primary"] p { color: #fff !important; font-weight: 800 !important; }
button[kind="secondary"], [data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
  background: var(--glass) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; border-radius: 999px !important;
  padding: 10px 22px !important; font-weight: 700 !important; transition: background .2s !important;
}
button[kind="secondary"]:hover, [data-testid="stDownloadButton"] button:hover { background: var(--glass-2) !important; }
button[kind="secondary"] p, [data-testid="stDownloadButton"] button p { color: var(--ink) !important; font-weight: 700 !important; }

/* Glass metric cards with a rainbow top edge */
[data-testid="stMetric"] {
  background: var(--glass); border: 1px solid var(--line); border-radius: 22px;
  padding: 18px 20px 14px !important; position: relative; overflow: hidden; backdrop-filter: blur(8px);
}
[data-testid="stMetric"]::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: var(--rainbow); opacity: .85;
}
[data-testid="stMetricLabel"] p {
  font-size: 12px !important; color: var(--muted) !important; text-transform: uppercase;
  letter-spacing: .08em; font-weight: 800 !important;
}
[data-testid="stMetricValue"] {
  font-family: 'Fredoka', sans-serif !important; font-size: 26px !important; font-weight: 600 !important; color: var(--ink) !important;
}

/* Alerts, uploader, selects, progress, tables */
[data-testid="stAlert"] {
  background: var(--glass) !important; border: 1px solid var(--line) !important;
  border-radius: 18px !important; color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--glass) !important; border: 2px dashed rgba(255,255,255,0.18) !important;
  border-radius: 22px !important; padding: 26px !important;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { background: var(--glass-2) !important; border-radius: 999px !important; border: 1px solid var(--line) !important; }
[data-testid="stFileUploaderFile"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderFile"], [data-testid="stFileChip"], [data-testid="stFileUploaderFile"] > div {
  background: var(--glass-2) !important; border: 1px solid var(--line) !important; border-radius: 12px !important;
}
[data-testid="stSelectbox"] [role="group"] {
  background: var(--glass) !important; border: 1px solid var(--line) !important; border-radius: 14px !important;
}
[data-testid="stSelectbox"] input { background: transparent !important; color: var(--ink) !important; font-weight: 700 !important; }
[data-testid="stSelectbox"] svg { color: var(--muted) !important; fill: var(--muted) !important; }
[role="listbox"] { background: #1a1640 !important; border: 1px solid var(--line) !important; border-radius: 14px !important; }
[role="option"] { color: var(--ink) !important; }
[role="option"][data-focused="true"], [role="option"]:hover { background: rgba(255,255,255,0.08) !important; }
[data-baseweb="select"] > div { background: var(--glass) !important; border: 1px solid var(--line) !important; border-radius: 14px !important; color: var(--ink) !important; }
[data-baseweb="select"] * { color: var(--ink) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"] { background: #1a1640 !important; }
[data-baseweb="popover"] li { color: var(--ink) !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background: rgba(255,255,255,0.10) !important; border-radius: 99px; }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background: var(--rainbow) !important; border-radius: 99px; }
hr { border-color: var(--line) !important; }
[data-testid="stSpinner"] p, [data-testid="stSpinner"] { color: var(--muted) !important; }
.js-plotly-plot { border-radius: 22px; overflow: hidden; }
[data-testid="stTooltipIcon"] svg { color: var(--faint) !important; }

/* Type */
h1, h2, h3, h4 { font-family: 'Fredoka', sans-serif !important; color: var(--ink) !important; letter-spacing: -0.01em; }
h1 { font-size: 44px !important; font-weight: 600 !important; }
h2 { font-size: 30px !important; font-weight: 600 !important; }
h3 { font-size: 22px !important; font-weight: 500 !important; margin-top: .6rem !important; }
p, li { color: var(--muted) !important; font-size: 16px !important; line-height: 1.6 !important; }
strong, b { color: var(--ink) !important; }
[data-testid="stCaptionContainer"] p { font-size: 13px !important; color: var(--faint) !important; }

/* ── Custom components ── */
.ph { display: flex; align-items: center; gap: 16px; margin: 4px 0 18px; }
.ph-icon { width: 58px; height: 58px; border-radius: 18px; display: grid; place-items: center; font-size: 30px;
           background: var(--glass-2); border: 1px solid var(--line); }
.ph-title { font-family: 'Fredoka', sans-serif; font-size: 38px; font-weight: 600; color: var(--ink); line-height: 1.1; }
.ph-sub { color: var(--muted); font-size: 15px; margin-top: 4px; }

.callout { display: flex; gap: 14px; align-items: center; padding: 16px 20px; border-radius: 20px;
           background: var(--glass); border: 1px solid var(--line); color: var(--muted); font-size: 15px; margin: 8px 0 16px; }
.callout .ci { font-size: 26px; }
.callout b { color: var(--ink); }

.result { display: flex; gap: 20px; align-items: center; padding: 20px 24px; border-radius: 26px; margin: 10px 0 14px;
          background: linear-gradient(135deg, color-mix(in srgb, var(--c) 26%, transparent), rgba(255,255,255,0.04));
          border: 1px solid color-mix(in srgb, var(--c) 55%, transparent); }
.result-emoji { font-size: 60px; line-height: 1; animation: bob 3s ease-in-out infinite; }
.result-k { font-size: 12px; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); font-weight: 800; }
.result-v { font-family: 'Fredoka', sans-serif; font-size: 40px; font-weight: 600; color: var(--c); line-height: 1.1; }
.result-s { color: var(--muted); font-size: 14px; margin-top: 2px; }

.hero { text-align: center; padding: 28px 0 6px; }
.hero-eyebrow { display: inline-block; padding: 6px 14px; border-radius: 999px; background: var(--glass-2);
                border: 1px solid var(--line); color: var(--muted); font-size: 13px; font-weight: 800;
                letter-spacing: .12em; text-transform: uppercase; }
.hero-title { font-family: 'Fredoka', sans-serif; font-weight: 700; font-size: 86px; line-height: 1; margin: 18px 0 10px;
              background: linear-gradient(90deg, #FFD23F, #FF9F1C 25%, #FF4D5E 45%, #A66BFF 65%, #3D8BFF 82%, #2ED47A);
              -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-sub { font-size: 20px; color: var(--muted); max-width: 640px; margin: 0 auto; }

.chips { display: flex; justify-content: center; gap: 18px; flex-wrap: wrap; margin: 34px 0 10px; }
.chip { text-align: center; animation: bob 3.4s ease-in-out infinite; }
.chip-tile { width: 76px; height: 76px; border-radius: 26px; display: grid; place-items: center; font-size: 38px;
             background: linear-gradient(160deg, color-mix(in srgb, var(--c) 55%, transparent), color-mix(in srgb, var(--c) 18%, transparent));
             border: 1px solid color-mix(in srgb, var(--c) 70%, transparent); }
.chip-label { margin-top: 8px; font-size: 13px; font-weight: 800; color: var(--c); }
@keyframes bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-8px); } }

.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 26px 0 8px; }
.step { padding: 20px 22px; border-radius: 24px; background: var(--glass); border: 1px solid var(--line); }
.step-n { font-family: 'Fredoka', sans-serif; font-size: 13px; font-weight: 600; color: var(--c); letter-spacing: .1em; text-transform: uppercase; }
.step-t { font-family: 'Fredoka', sans-serif; font-size: 22px; font-weight: 600; color: var(--ink); margin: 6px 0 4px; }
.step-d { color: var(--muted); font-size: 14.5px; line-height: 1.5; }

.brand { padding: 18px 4px 6px; }
.brand-dots { display: flex; gap: 5px; margin-bottom: 12px; }
.brand-dots span { width: 10px; height: 10px; border-radius: 50%; }
.brand-name { font-family: 'Fredoka', sans-serif; font-size: 30px; font-weight: 700; color: var(--ink); line-height: 1; }
.brand-sub { font-size: 12px; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; color: var(--faint) !important; margin-top: 6px; }

.tbl-wrap { overflow-x: auto; border-radius: 20px; border: 1px solid var(--line); background: var(--glass); }
table.tbl { width: 100%; border-collapse: collapse; font-size: 13.5px; }
table.tbl, table.tbl th, table.tbl td { border: none !important; }
table.tbl th { text-align: left; padding: 12px 14px; color: var(--faint); font-weight: 800; font-size: 12px;
               text-transform: uppercase; letter-spacing: .06em; border-bottom: 1px solid var(--line); white-space: nowrap; }
table.tbl td { padding: 11px 14px; color: var(--ink); border-bottom: 1px solid rgba(255,255,255,0.05) !important; white-space: nowrap; }
table.tbl th { border-bottom: 1px solid var(--line) !important; }
table.tbl tr:hover td { background: rgba(255,255,255,0.03); }
.pill-chip { display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 800; font-size: 12.5px;
             color: var(--c); background: color-mix(in srgb, var(--c) 18%, transparent);
             border: 1px solid color-mix(in srgb, var(--c) 45%, transparent); }
</style>
""", unsafe_allow_html=True)

EMOTIONS = ["happy", "sad", "angry", "fear", "surprise", "disgust", "neutral"]

EMOTION_META = {
    "happy":    {"emoji": "😄", "color": "#FFD23F"},
    "sad":      {"emoji": "😢", "color": "#3D8BFF"},
    "angry":    {"emoji": "😠", "color": "#FF4D5E"},
    "fear":     {"emoji": "😨", "color": "#A66BFF"},
    "surprise": {"emoji": "😲", "color": "#FF9F1C"},
    "disgust":  {"emoji": "🤢", "color": "#2ED47A"},
    "neutral":  {"emoji": "😐", "color": "#A0A7B8"},
}

# ─────────────────────────────────────────────
# UI building blocks (theme)
# ─────────────────────────────────────────────
PLOT_FONT = dict(family="Nunito, sans-serif", color="#d6d0f2")


def page_header(icon: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"<div class='ph'><div class='ph-icon'>{icon}</div><div>"
        f"<div class='ph-title'>{title}</div><div class='ph-sub'>{subtitle}</div></div></div>",
        unsafe_allow_html=True,
    )


def callout(html: str, icon: str = "💡") -> None:
    st.markdown(f"<div class='callout'><span class='ci'>{icon}</span><div>{html}</div></div>",
                unsafe_allow_html=True)


def result_banner(dominant: str, scores: dict, label: str = "Detected emotion") -> None:
    m = EMOTION_META[dominant]
    d = to_dimensions(scores)
    st.markdown(
        f"<div class='result' style='--c:{m['color']}'>"
        f"<div class='result-emoji'>{m['emoji']}</div><div>"
        f"<div class='result-k'>{label}</div>"
        f"<div class='result-v'>{dominant.capitalize()}</div>"
        f"<div class='result-s'>{scores.get(dominant, 0):.0f}% confident · "
        f"feels like <b>{quadrant(d['valence'], d['arousal'])}</b></div></div></div>",
        unsafe_allow_html=True,
    )


def html_table(rows: list) -> None:
    """Dark, themed table (st.dataframe can't be restyled with CSS)."""
    if not rows:
        return
    cols = [c for c in rows[0].keys() if not c.startswith("_")]
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for r in rows:
        cells = ""
        for c in cols:
            v = r[c]
            if c == "Dominant":
                e = r["_emotion"]
                v = f"<span class='pill-chip' style='--c:{EMOTION_META[e]['color']}'>{v}</span>"
            elif isinstance(v, float):
                v = f"{v:+.2f}"
            cells += f"<td>{v}</td>"
        body += f"<tr>{cells}</tr>"
    st.markdown(f"<div class='tbl-wrap'><table class='tbl'><thead><tr>{head}</tr></thead>"
                f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def go_to(page_name: str) -> None:
    st.session_state.nav = page_name


# ─────────────────────────────────────────────
# Live AI engine — starts automatically (no second terminal needed)
# ─────────────────────────────────────────────
from api import explain_face, model_lock, start_in_background  # noqa: E402
from emotion_core import (  # noqa: E402
    EMOTION_ORDER, IMAGE_EXTS, PAD, clear_history, clear_journeys, common_folder_depth,
    compute_metrics, condition_from_path, label_from_path, load_history, load_journeys,
    quadrant, to_dimensions, write_history,
)


@st.cache_resource
def start_live_engine():
    return start_in_background()


start_live_engine()

# ─────────────────────────────────────────────
# History (re-read every run so "Save moment" from the live webcam shows up)
# ─────────────────────────────────────────────
st.session_state.history = load_history()


def save_history():
    write_history(st.session_state.history)


# ─────────────────────────────────────────────
# AI Engine
# ─────────────────────────────────────────────
def fix_rotation(image_bytes: bytes) -> np.ndarray:
    """Auto-rotate image using EXIF orientation, then return BGR numpy array."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    exif = pil_img._getexif() if hasattr(pil_img, "_getexif") else None
    if exif:
        orientation = exif.get(274)
        rotations = {3: 180, 6: 270, 8: 90}
        if orientation in rotations:
            pil_img = pil_img.rotate(rotations[orientation], expand=True)
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def analyze_image(image_bytes: bytes):
    """
    Run DeepFace emotion analysis.
    Returns (dominant: str, scores: dict[str, float]).
    Raises ValueError if no face is detected.
    """
    img = fix_rotation(image_bytes)
    try:
        with model_lock:
            result = DeepFace.analyze(
                img_path=img,
                actions=["emotion"],
                enforce_detection=True,
                silent=True,
            )
    except Exception as e:
        raise ValueError(str(e))

    if isinstance(result, list):
        result = result[0]

    scores = {k: round(float(v), 2) for k, v in result["emotion"].items()}
    dominant = result["dominant_emotion"]
    return dominant, scores


# ─────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────
def bar_chart(scores: dict) -> go.Figure:
    emotions = list(scores.keys())
    values = list(scores.values())
    colors = [EMOTION_META.get(e, {}).get("color", "#888") for e in emotions]
    dominant = max(scores, key=scores.get)

    fig = go.Figure(go.Bar(
        x=[e.capitalize() for e in emotions],
        y=values,
        marker_color=colors,
        marker_line_width=0,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        margin=dict(t=30, b=10, l=0, r=0),
        yaxis=dict(title="Confidence (%)", range=[0, 115], gridcolor="rgba(255,255,255,0.07)"),
        xaxis=dict(tickfont=dict(size=13)),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ccc", size=12),
        showlegend=False,
        height=340,
        barcornerradius=10,
        title=dict(
            text=f"Dominant: <b>{dominant.upper()}</b> {EMOTION_META[dominant]['emoji']}",
            font=dict(size=18, color="#f6f3ff", family="Fredoka, sans-serif"),
            x=0.01,
        ),
    )
    return fig


def history_trend_chart(history: list) -> go.Figure:
    """Line chart showing dominant emotion scores over time."""
    if len(history) < 2:
        return None

    fig = go.Figure()
    for e in EMOTIONS:
        y_vals = [h["scores"].get(e, 0) for h in history]
        x_vals = [f"#{i+1}" for i in range(len(history))]
        fig.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines+markers",
            name=e.capitalize(),
            line=dict(color=EMOTION_META[e]["color"], width=2),
            marker=dict(size=6),
        ))
    fig.update_layout(
        margin=dict(t=20, b=10, l=0, r=0),
        yaxis=dict(title="Confidence (%)", range=[0, 105], gridcolor="rgba(255,255,255,0.1)"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#d6d0f2", size=13)),
        height=300,
    )
    return fig


# Where each reference label sits, so nearby emotions (fear/angry) don't overlap
LABEL_POS = {
    "happy": "middle right", "surprise": "top center", "angry": "top right",
    "fear": "middle left", "disgust": "middle left", "sad": "middle left",
    "neutral": "bottom right",
}


def _circumplex_base(height: int = 460) -> go.Figure:
    """Empty valence–arousal map with reference emotions and zone labels."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[PAD[e][0] for e in PAD], y=[PAD[e][1] for e in PAD],
        mode="markers+text", text=list(PAD.keys()),
        textposition=[LABEL_POS[e] for e in PAD],
        marker=dict(size=7, color="rgba(255,255,255,0.35)"),
        textfont=dict(size=11, color="#b3acd6"),
        hoverinfo="skip", showlegend=False,
    ))
    for x, y, label in [(0.6, 0.95, "Joyful · excited"), (-0.6, 0.95, "Tense · stressed"),
                        (-0.6, -0.95, "Down · low energy"), (0.6, -0.95, "Relaxed · content")]:
        fig.add_annotation(x=x, y=y, text=label, showarrow=False, font=dict(size=11, color="rgba(255,255,255,0.32)"))
    axis = dict(range=[-1.15, 1.15], zeroline=True, zerolinecolor="rgba(255,255,255,0.16)",
                gridcolor="rgba(255,255,255,0.04)", tickfont=dict(size=10))
    fig.update_layout(
        shapes=[dict(type="circle", x0=-1, y0=-1, x1=1, y1=1,
                     line=dict(color="rgba(255,255,255,0.2)", dash="dot"))],
        xaxis=dict(axis, title="Valence  (unpleasant → pleasant)"),
        yaxis=dict(axis, title="Arousal  (calm → excited)", scaleanchor="x"),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=20, b=10, l=10, r=10), height=height,
    )
    return fig


def emotion_map_2d(entries: list, height: int = 460) -> go.Figure:
    """Valence–arousal map (circumplex). One dot per entry, joined in time order."""
    fig = _circumplex_base(height)
    if entries:
        dims = [to_dimensions(h["scores"]) for h in entries]
        xs = [d["valence"] for d in dims]
        ys = [d["arousal"] for d in dims]
        if len(entries) > 1:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,0.15)", width=1.5),
                hoverinfo="skip", showlegend=False,
            ))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            marker=dict(
                size=[12] * (len(entries) - 1) + [20],
                color=[EMOTION_META[h["dominant"]]["color"] for h in entries],
                line=dict(width=2, color="#000"),
            ),
            customdata=[[h["dominant"].capitalize(), h.get("time", "")] for h in entries],
            hovertemplate="%{customdata[0]} · %{customdata[1]}<br>"
                          "Valence %{x:+.2f} · Arousal %{y:+.2f}<extra></extra>",
            showlegend=False,
        ))
    return fig


def emotion_map_3d(entries: list) -> go.Figure:
    """3D PAD space: valence × arousal × dominance."""
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=[PAD[e][0] for e in PAD], y=[PAD[e][1] for e in PAD], z=[PAD[e][2] for e in PAD],
        mode="markers+text", text=list(PAD.keys()),
        textposition=[LABEL_POS[e] for e in PAD],
        marker=dict(size=4, color="#b3acd6"), textfont=dict(size=11, color="#d6d0f2"),
        hoverinfo="skip", showlegend=False,
    ))
    if entries:
        dims = [to_dimensions(h["scores"]) for h in entries]
        fig.add_trace(go.Scatter3d(
            x=[d["valence"] for d in dims], y=[d["arousal"] for d in dims],
            z=[d["dominance"] for d in dims],
            mode="markers+lines" if len(entries) > 1 else "markers",
            line=dict(color="rgba(255,255,255,0.2)", width=2),
            marker=dict(size=6, color=[EMOTION_META[h["dominant"]]["color"] for h in entries]),
            customdata=[h["dominant"].capitalize() for h in entries],
            hovertemplate="%{customdata}<br>V %{x:+.2f} · A %{y:+.2f} · D %{z:+.2f}<extra></extra>",
            showlegend=False,
        ))
    ax = dict(range=[-1, 1], backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.10)",
              zerolinecolor="rgba(255,255,255,0.25)", color="#b3acd6")
    fig.update_layout(
        scene=dict(xaxis=dict(ax, title="Valence"), yaxis=dict(ax, title="Arousal"),
                   zaxis=dict(ax, title="Dominance"), aspectmode="cube"),
        paper_bgcolor="rgba(0,0,0,0)", font=PLOT_FONT,
        margin=dict(t=10, b=10, l=10, r=10), height=520,
    )
    return fig


# ─────────────────────────────────────────────
# Mood journey charts
# ─────────────────────────────────────────────
ZONE_COLORS = {
    "Joyful · excited": "#FFD23F", "Tense · stressed": "#FF4D5E",
    "Down · low energy": "#3D8BFF", "Relaxed · content": "#2ED47A", "Neutral": "#A0A7B8",
}


def _mmss(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def journey_timeline(points: list) -> go.Figure:
    """Valence and arousal over time, raw (faint) + smoothed (bold)."""
    df = pd.DataFrame(points)
    df["v_s"] = df["v"].rolling(5, min_periods=1, center=True).mean()
    df["a_s"] = df["a"].rolling(5, min_periods=1, center=True).mean()
    fig = go.Figure()
    for raw, smooth, name, color in [("v", "v_s", "Valence", "#FFD23F"), ("a", "a_s", "Arousal", "#3D8BFF")]:
        fig.add_trace(go.Scatter(x=df["t"], y=df[raw], mode="lines", line=dict(color=color, width=1),
                                 opacity=0.25, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=df["t"], y=df[smooth], mode="lines", name=name,
                                 line=dict(color=color, width=3),
                                 customdata=[_mmss(t) for t in df["t"]],
                                 hovertemplate=name + " %{y:+.2f} at %{customdata}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.2)"))
    t_max = int(df["t"].max())
    step = max(10, round(t_max / 8 / 10) * 10)        # about 8 ticks, multiples of 10 s
    ticks = list(range(0, t_max + 1, step))
    fig.update_layout(
        xaxis=dict(title="Time (m:ss)", tickvals=ticks, ticktext=[_mmss(t) for t in ticks],
                   gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(range=[-1, 1], title="Score", gridcolor="rgba(255,255,255,0.05)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#d6d0f2", size=13)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=30, b=10, l=10, r=10), height=320,
    )
    return fig


def journey_path_map(points: list) -> go.Figure:
    """The session's path through emotion space: faint at the start, bright at the end."""
    fig = _circumplex_base(440)
    xs = pd.Series([p["v"] for p in points]).rolling(3, min_periods=1).mean()
    ys = pd.Series([p["a"] for p in points]).rolling(3, min_periods=1).mean()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(255,255,255,0.18)", width=1.5),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(size=7, color=[p["t"] for p in points], colorscale="Plasma",
                    colorbar=dict(title="Time (s)", thickness=10, len=0.6)),
        customdata=[[_mmss(p["t"]), p["dominant"].capitalize()] for p in points],
        hovertemplate="%{customdata[0]} · %{customdata[1]}<extra></extra>", showlegend=False,
    ))
    for idx, label, color in [(0, "Start", "#ffffff"), (len(points) - 1, "End", "#30d158")]:
        fig.add_trace(go.Scatter(x=[xs.iloc[idx]], y=[ys.iloc[idx]], mode="markers+text", text=[label],
                                 textposition="bottom center", textfont=dict(color=color, size=12),
                                 marker=dict(size=14, color=color, line=dict(width=2, color="#000")),
                                 hoverinfo="skip", showlegend=False))
    return fig


def share_bars(counts: dict, colors: dict, title: str) -> go.Figure:
    total = sum(counts.values()) or 1
    items = sorted(counts.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        x=[100 * v / total for _, v in items], y=[k for k, _ in items], orientation="h",
        marker_color=[colors.get(k, "#888") for k, _ in items],
        text=[f"{100 * v / total:.0f}%" for _, v in items], textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#f6f3ff", family="Fredoka, sans-serif"), x=0.01),
        xaxis=dict(range=[0, 115], visible=False), yaxis=dict(tickfont=dict(size=12)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=40, b=10, l=10, r=10), height=260,
    )
    return fig


def dims_metrics(scores: dict):
    """Three metric tiles + zone label for one result."""
    d = to_dimensions(scores)
    c1, c2, c3 = st.columns(3)
    c1.metric("Valence", f"{d['valence']:+.2f}", help="Unpleasant (−1) to pleasant (+1)")
    c2.metric("Arousal", f"{d['arousal']:+.2f}", help="Calm (−1) to excited (+1)")
    c3.metric("Dominance", f"{d['dominance']:+.2f}", help="Controlled (−1) to in control (+1)")
    st.caption(f"Zone: **{quadrant(d['valence'], d['arousal'])}**")


# ─────────────────────────────────────────────
# Evaluation helpers + charts
# ─────────────────────────────────────────────
def collect_test_images(files) -> list:
    """Uploaded files (a .zip and/or loose photos) -> [(path, bytes)]."""
    import zipfile
    items = []
    for f in files:
        data = f.getvalue()
        if f.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    for info in z.infolist():
                        name = info.filename
                        if (info.is_dir() or "__MACOSX" in name
                                or os.path.basename(name).startswith(".")
                                or not name.lower().endswith(IMAGE_EXTS)):
                            continue
                        items.append((name, z.read(info)))
            except zipfile.BadZipFile:
                st.error(f"❌ {f.name} is not a valid zip file.")
        elif f.name.lower().endswith(IMAGE_EXTS):
            items.append((f.name, data))
    return items


def evaluate_one(image_bytes: bytes):
    """-> (pred or None, scores or None, error message or None)."""
    try:
        dominant, scores = analyze_image(image_bytes)
        return dominant, scores, None
    except ValueError as e:
        msg = str(e)
        if "face could not be detected" in msg.lower():
            return None, None, None                  # normal: no face found
        return None, None, msg                       # real error (e.g. model download)
    except Exception as e:
        return None, None, str(e)


def small_thumb(image_bytes: bytes, size: int = 220) -> bytes:
    img = Image.fromarray(cv2.cvtColor(fix_rotation(image_bytes), cv2.COLOR_BGR2RGB))
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def confusion_fig(matrix: dict, normalize: bool = True) -> go.Figure:
    labels = [e.capitalize() for e in EMOTION_ORDER]
    z, text = [], []
    for t in EMOTION_ORDER:
        row = [matrix[t][p] for p in EMOTION_ORDER]
        total = sum(row)
        if normalize:
            z.append([100 * c / total if total else None for c in row])
            text.append([f"{100 * c / total:.0f}%<br><span style='font-size:10px'>{c}</span>"
                         if total else "—" for c in row])
        else:
            z.append([c if total else None for c in row])
            text.append([str(c) if total else "—" for c in row])
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, text=text,
        colorscale=[[0, "#15112e"], [0.35, "#3b2a7a"], [0.7, "#A66BFF"], [1, "#FFD23F"]],
        zmin=0, zmax=100 if normalize else None, xgap=3, ygap=3,
        colorbar=dict(title="%" if normalize else "count", thickness=10),
        hovertemplate="True %{y} → AI said %{x}: %{text}<extra></extra>",
    ))
    zmax = 100 if normalize else max([v for row in z for v in row if v is not None] or [1])
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            v = z[i][j]
            fig.add_annotation(x=p, y=t, text=text[i][j], showarrow=False,
                               font=dict(size=13, color="#1a1540" if v is not None and v > 0.55 * zmax
                                         else "#f6f3ff"))
    fig.update_layout(
        xaxis=dict(title="What the AI said", side="top", tickfont=dict(size=13)),
        yaxis=dict(title="True emotion", autorange="reversed", tickfont=dict(size=13)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=60, b=10, l=10, r=10), height=520,
    )
    return fig


def per_class_fig(per_class: dict) -> go.Figure:
    emos = [e for e in EMOTION_ORDER if per_class[e]["support"]]
    fig = go.Figure()
    for key, name, color in [("precision", "Precision", "#3D8BFF"), ("recall", "Recall", "#FFD23F"),
                             ("f1", "F1 score", "#A66BFF")]:
        vals = [100 * (per_class[e][key] or 0) for e in emos]
        fig.add_trace(go.Bar(x=[e.capitalize() for e in emos], y=vals, name=name, marker_color=color,
                             text=[f"{v:.0f}" for v in vals], textposition="outside",
                             hovertemplate=name + " %{y:.1f}%<extra></extra>"))
    fig.update_layout(
        barmode="group", barcornerradius=6,
        yaxis=dict(title="%", range=[0, 112], gridcolor="rgba(255,255,255,0.07)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#d6d0f2", size=13)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=40, b=10, l=10, r=10), height=360,
    )
    return fig


def condition_fig(by_condition: dict) -> go.Figure:
    conds = list(by_condition.keys())
    acc = [100 * (by_condition[c]["accuracy"] or 0) for c in conds]
    det = [100 * by_condition[c]["detected"] / by_condition[c]["n"] for c in conds]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=conds, y=acc, name="Accuracy", marker_color="#2ED47A",
                         text=[f"{v:.0f}%" for v in acc], textposition="outside"))
    fig.add_trace(go.Bar(x=conds, y=det, name="Face found", marker_color="#3D8BFF",
                         text=[f"{v:.0f}%" for v in det], textposition="outside"))
    fig.update_layout(
        barmode="group", barcornerradius=6,
        yaxis=dict(title="%", range=[0, 112], gridcolor="rgba(255,255,255,0.07)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#d6d0f2", size=13)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=PLOT_FONT, margin=dict(t=40, b=10, l=10, r=10), height=340,
    )
    return fig


def dimension_check_fig(results: list) -> go.Figure:
    """Where each true emotion's photos landed on the map vs where that emotion should be."""
    fig = _circumplex_base(480)
    for e in EMOTION_ORDER:
        pts = [r for r in results if r["true"] == e and r["pred"] is not None]
        if not pts:
            continue
        mv = sum(r["valence"] for r in pts) / len(pts)
        ma = sum(r["arousal"] for r in pts) / len(pts)
        color = EMOTION_META[e]["color"]
        fig.add_trace(go.Scatter(x=[PAD[e][0], mv], y=[PAD[e][1], ma], mode="lines",
                                 line=dict(color=color, width=2, dash="dot"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[mv], y=[ma], mode="markers", name=f"{e.capitalize()} photos",
            marker=dict(size=16, color=color, line=dict(width=2, color="#000")),
            hovertemplate=f"{e.capitalize()} photos (n={len(pts)})<br>"
                          "avg valence %{x:+.2f} · avg arousal %{y:+.2f}<extra></extra>",
        ))
    fig.update_layout(showlegend=True,
                      legend=dict(font=dict(color="#d6d0f2", size=12), bgcolor="rgba(0,0,0,0)"))
    return fig


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
PAGES = ["🏠 Home", "🔍 Analyze", "🧭 Mood Journey", "📋 History", "🧪 Evaluate", "📖 About"]
if st.session_state.get("nav") not in PAGES:
    st.session_state.nav = PAGES[0]

with st.sidebar:
    dots = "".join(f"<span style='background:{EMOTION_META[e]['color']}'></span>" for e in EMOTIONS)
    st.markdown(f"""
    <div class='brand'>
        <div class='brand-dots'>{dots}</div>
        <div class='brand-name'>Outside In</div>
        <div class='brand-sub'>EmoSense AI</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.caption("From the outside of your face to the inside of your feelings.")
    st.caption("Python · Streamlit · DeepFace · OpenCV · Plotly")


# ─────────────────────────────────────────────
# 🏠 Dashboard
# ─────────────────────────────────────────────
if page == "🏠 Home":
    chips = "".join(
        f"<div class='chip' style='--c:{EMOTION_META[e]['color']}; animation-delay:{i * 0.35:.2f}s'>"
        f"<div class='chip-tile'>{EMOTION_META[e]['emoji']}</div>"
        f"<div class='chip-label'>{e.capitalize()}</div></div>"
        for i, e in enumerate(["happy", "surprise", "angry", "fear", "sad", "disgust", "neutral"])
    )
    st.markdown(f"""
    <div class='hero'>
        <div class='hero-eyebrow'>EmoSense AI · Introduction to AI</div>
        <div class='hero-title'>Outside In</div>
        <div class='hero-sub'>From the outside of your face to the inside of your feelings.
        Our AI reads 7 emotions live and maps how you really feel.</div>
        <div class='chips'>{chips}</div>
    </div>
    """, unsafe_allow_html=True)

    _, b1, b2, _ = st.columns([1.2, 1, 1, 1.2])
    b1.button("🎥  Try it live", type="primary", use_container_width=True,
              on_click=go_to, args=("🔍 Analyze",))
    b2.button("🧭  My mood journey", use_container_width=True,
              on_click=go_to, args=("🧭 Mood Journey",))

    st.markdown(f"""
    <div class='steps'>
      <div class='step' style='--c:{EMOTION_META["happy"]["color"]}'>
        <div class='step-n'>01 · Outside</div><div class='step-t'>📷 Your face</div>
        <div class='step-d'>The webcam or a photo shows your facial expression.</div></div>
      <div class='step' style='--c:{EMOTION_META["fear"]["color"]}'>
        <div class='step-n'>02 · The AI</div><div class='step-t'>🧠 7 emotions</div>
        <div class='step-d'>DeepFace's pre-trained network scores happy, sad, angry, fear, surprise, disgust and neutral.</div></div>
      <div class='step' style='--c:{EMOTION_META["sad"]["color"]}'>
        <div class='step-n'>03 · Inside</div><div class='step-t'>💫 How you feel</div>
        <div class='step-d'>We turn the scores into one point: pleasant ↔ unpleasant, calm ↔ excited.</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")

    total = len(st.session_state.history)
    if total > 0:
        last = st.session_state.history[-1]
        dominant_last = last["dominant"]

        # Summary row
        c1, c2, c3 = st.columns(3)
        c1.metric("Total analyses", total)
        c2.metric("Last detected", f"{EMOTION_META[dominant_last]['emoji']} {dominant_last.capitalize()}")
        most_common = max(
            EMOTIONS,
            key=lambda e: sum(1 for h in st.session_state.history if h["dominant"] == e)
        )
        c3.metric("Most common emotion", f"{EMOTION_META[most_common]['emoji']} {most_common.capitalize()}")

        st.subheader("Your latest moment")
        result_banner(dominant_last, last["scores"], label=f"Latest result · {last.get('source', '')}")
        st.plotly_chart(bar_chart(last["scores"]), use_container_width=True)
        dims_metrics(last["scores"])

        # Dimensional emotion map
        st.subheader("Emotion map")
        st.caption(
            "Each result as a point in emotion space instead of one of 7 boxes. "
            "Model: valence–arousal circumplex (Russell, 1980) and PAD (Russell & Mehrabian, 1977)."
        )
        view = st.radio("View", ["2D · valence–arousal", "3D · PAD"], horizontal=True,
                        label_visibility="collapsed")
        if view.startswith("2D"):
            st.plotly_chart(emotion_map_2d(st.session_state.history), use_container_width=True)
        else:
            st.plotly_chart(emotion_map_3d(st.session_state.history), use_container_width=True)

        # Trend over all sessions
        if total >= 2:
            st.subheader("Emotion trend")
            fig_trend = history_trend_chart(st.session_state.history)
            if fig_trend:
                st.plotly_chart(fig_trend, use_container_width=True)
    else:
        callout("No results yet. Press <b>Try it live</b> above, or upload a photo on "
                "<b>🔍 Analyze</b>. Your results and emotion map will appear here.", "✨")

    st.divider()
    st.caption(
        "⚠️ Limitations: single face per image · reads visible expression, "
        "not inner mood · accuracy depends on lighting, resolution, and face angle."
    )


# ─────────────────────────────────────────────
# 🔍 Analyze
# ─────────────────────────────────────────────
elif page == "🔍 Analyze":
    page_header("🔍", "Analyze", "Live webcam or a photo: see the emotion, where it sits on the map, and why the AI decided.")
    mode = st.radio("Input mode", ["🎥 Live Webcam", "📁 Upload image"], horizontal=True)
    st.divider()

    # ── Live Webcam mode ─────────────────────
    if mode == "🎥 Live Webcam":
        st.markdown("""
        <div style='color:#b3acd6; margin-bottom:16px; font-size:15px;'>
            Click <b style='color:#f5f5f7;'>Enable camera</b>. Your emotion updates about once a second,
            the dot on the <b style='color:#f5f5f7;'>emotion map</b> moves with your face, and your
            <b style='color:#f5f5f7;'>mood journey</b> is recorded automatically.
        </div>
        """, unsafe_allow_html=True)

        live_html = """
<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:transparent; font-family:'Nunito', system-ui, sans-serif; color:#f6f3ff; }
  .fredoka { font-family:'Fredoka', sans-serif; }
  #grid { display:grid; grid-template-columns:480px 400px; gap:28px; align-items:start; }
  #video-wrap { position:relative; width:480px; height:360px; border-radius:26px; overflow:hidden; background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12); }
  video { width:480px; height:360px; object-fit:cover; display:block; transform:scaleX(-1); }
  #placeholder { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:16px; color:#b3acd6; font-size:14px; text-align:center; padding:20px; z-index:6; background:rgba(20,16,52,0.92); }
  .pill { background:linear-gradient(135deg,#FF9F1C,#FF4D5E 50%,#A66BFF); color:#fff; border:none; border-radius:999px; padding:13px 30px; font-size:16px; font-weight:800; cursor:pointer; font-family:'Nunito',sans-serif; box-shadow:0 8px 24px rgba(255,77,94,0.3); }
  .pill:hover { transform:translateY(-1px); }

  #ar { position:absolute; display:none; text-align:center; pointer-events:none; z-index:2;
        transition: left .35s ease, top .35s ease, width .35s ease, height .35s ease, font-size .35s ease; }

  #overlay { position:absolute; top:14px; left:14px; background:rgba(14,11,38,0.72); border:1px solid rgba(255,255,255,0.14); border-radius:18px; padding:10px 16px; min-width:140px; display:none; z-index:3; }
  #overlay .label { font-size:10px; font-weight:800; color:#b3acd6; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:4px; }
  #emo-emoji { font-size:34px; line-height:1; display:block; }
  #emo-name { font-family:'Fredoka',sans-serif; font-size:22px; font-weight:600; letter-spacing:-0.02em; margin-top:4px; }
  #emo-conf { font-size:12px; color:#b3acd6; margin-top:2px; }
  #status { position:absolute; bottom:12px; right:14px; font-size:11px; color:#d1d1d6; background:rgba(0,0,0,0.55); padding:4px 10px; border-radius:999px; display:none; z-index:3; }
  #dot-s { display:inline-block; width:7px; height:7px; border-radius:50%; background:#ff9f0a; margin-right:6px; vertical-align:middle; }
  .live #dot-s { background:#30d158; animation:pulse 1.4s infinite; }
  .offline #dot-s { background:#ff453a; }
  @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.3;} }

  #explain { position:absolute; inset:0; display:none; z-index:5; background:#000; }
  #explain img { width:480px; height:360px; object-fit:cover; transform:scaleX(-1); display:block; }
  #explain-wait { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px; color:#d1d1d6; font-size:14px; text-align:center; padding:24px; }
  #explain-cap { position:absolute; left:12px; right:12px; bottom:12px; background:rgba(14,11,38,0.82); border:1px solid rgba(255,255,255,0.12); border-radius:14px; padding:10px 12px; font-size:12px; color:#d1d1d6; display:none; }
  #explain-cap b { color:#fff; }
  #explain-close { position:absolute; top:12px; right:12px; background:rgba(0,0,0,0.7); color:#fff; border:1px solid rgba(255,255,255,0.25); border-radius:980px; padding:6px 14px; font-size:12px; cursor:pointer; }
  .spinner { width:28px; height:28px; border:3px solid rgba(255,255,255,0.15); border-top-color:#FFD23F; border-radius:50%; animation:spin 0.9s linear infinite; }
  @keyframes spin { to { transform:rotate(360deg); } }

  #controls { display:none; gap:8px; margin-top:12px; flex-wrap:wrap; }
  .ctl { background:rgba(255,255,255,0.07); color:#f6f3ff; border:1px solid rgba(255,255,255,0.14); border-radius:999px; padding:9px 15px; font-size:13px; font-weight:700; cursor:pointer; font-family:'Nunito',sans-serif; }
  .ctl:hover { background:rgba(255,255,255,0.13); }
  .ctl.on { border-color:#FFD23F; color:#FFD23F; }

  #bars { margin-top:16px; }
  .bar-row { display:flex; align-items:center; gap:10px; margin-bottom:9px; }
  .bar-label { font-size:12.5px; font-weight:700; color:#b3acd6; width:64px; text-align:right; }
  .bar-track { flex:1; height:8px; background:rgba(255,255,255,0.08); border-radius:999px; overflow:hidden; }
  .bar-fill { height:100%; width:0%; border-radius:999px; transition:width 0.4s ease; }
  .bar-val { font-size:11.5px; color:#b3acd6; width:42px; }
  #hint { color:#b3acd6; font-size:13px; margin-top:8px; min-height:18px; }

  .card { background:rgba(255,255,255,0.055); border:1px solid rgba(255,255,255,0.11); border-radius:26px; padding:16px; }
  .card-title { font-size:11px; font-weight:800; color:#b3acd6; text-transform:uppercase; letter-spacing:0.08em; margin:2px 4px 4px; }
  #zone { font-family:'Fredoka',sans-serif; font-size:24px; font-weight:600; letter-spacing:-0.02em; margin:4px 4px 8px; }
  #dims { display:flex; gap:10px; margin:0 4px; }
  .dim { flex:1; background:rgba(255,255,255,0.07); border-radius:14px; padding:8px 10px; }
  .dim .k { font-size:11px; font-weight:700; color:#b3acd6; }
  .dim .v { font-family:'Fredoka',sans-serif; font-size:19px; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums; }
  #dot { transition: transform 0.5s ease, opacity 0.3s; }
  #journey { margin-top:14px; }
  #j-head { display:flex; justify-content:space-between; align-items:baseline; margin:0 4px 6px; }
  #j-meta { font-size:11px; color:#b3acd6; font-variant-numeric:tabular-nums; }
  .legend { font-size:11px; color:#b3acd6; margin:4px 4px 0; }
  .legend span { display:inline-block; width:10px; height:3px; border-radius:2px; vertical-align:middle; margin:0 4px 0 10px; }
  canvas { display:none; }
</style>
</head>
<body>
<div id="grid">
  <div>
    <div id="video-wrap">
      <video id="video" autoplay playsinline muted></video>
      <div id="ar">🙂</div>
      <div id="placeholder">
        <div style="font-size:40px;">📷</div>
        <button class="pill" onclick="startCam()">Enable camera</button>
        <div id="cam-msg" style="max-width:320px;"></div>
      </div>
      <div id="overlay">
        <div class="label">Emotion</div>
        <span id="emo-emoji">🙂</span>
        <div id="emo-name">—</div>
        <div id="emo-conf"></div>
      </div>
      <div id="status"><span id="dot-s"></span><span id="status-text">Starting…</span></div>
      <div id="explain">
        <img id="explain-img" alt="AI heatmap"/>
        <div id="explain-wait"><div class="spinner"></div><div>Explaining…<br>covering 64 small parts of your face one by one<br>to see which ones the AI depends on (5–15 s)</div></div>
        <div id="explain-cap"></div>
        <button id="explain-close" onclick="closeExplain()">✕ Back to live</button>
      </div>
    </div>
    <div id="controls">
      <button class="ctl on" id="ar-btn" onclick="cycleAR()">🎭 AR: on face</button>
      <button class="ctl" onclick="explainNow()">🔬 Explain</button>
      <button class="ctl" id="save-btn" onclick="saveMoment()">📌 Save moment</button>
      <button class="ctl" onclick="stopCam()">⏹ Stop</button>
    </div>
    <div id="bars"></div>
    <div id="hint"></div>
  </div>

  <div>
    <div class="card">
      <div class="card-title">Emotion map · valence × arousal</div>
      <svg id="map" viewBox="0 0 400 370" width="372" height="344">
        <circle cx="200" cy="185" r="150" fill="none" stroke="rgba(255,255,255,0.16)" stroke-dasharray="3 5"/>
        <line x1="44" y1="185" x2="356" y2="185" stroke="rgba(255,255,255,0.16)"/>
        <line x1="200" y1="29" x2="200" y2="341" stroke="rgba(255,255,255,0.16)"/>
        <text x="200" y="20" fill="#b3acd6" font-size="11" text-anchor="middle">Excited</text>
        <text x="200" y="362" fill="#b3acd6" font-size="11" text-anchor="middle">Calm</text>
        <text x="52" y="201" fill="#b3acd6" font-size="11">Unpleasant</text>
        <text x="348" y="201" fill="#b3acd6" font-size="11" text-anchor="end">Pleasant</text>
        <text x="318" y="62" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Joyful</text>
        <text x="82" y="62" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Tense</text>
        <text x="82" y="318" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Down</text>
        <text x="318" y="318" fill="rgba(255,255,255,0.30)" font-size="11" text-anchor="middle">Relaxed</text>
        <g id="anchors"></g>
        <g id="trail"></g>
        <g id="dot" style="transform:translate(200px,185px); opacity:0.25;">
          <circle id="dot-halo" r="18" fill="#f5f5f7" opacity="0.22"/>
          <circle id="dot-core" r="9" fill="#f5f5f7" stroke="#000" stroke-width="2"/>
        </g>
      </svg>
      <div id="zone">Waiting for camera…</div>
      <div id="dims">
        <div class="dim"><div class="k">Valence</div><div class="v" id="d-v">—</div></div>
        <div class="dim"><div class="k">Arousal</div><div class="v" id="d-a">—</div></div>
        <div class="dim"><div class="k">Dominance</div><div class="v" id="d-d">—</div></div>
      </div>
    </div>

    <div class="card" id="journey">
      <div id="j-head">
        <div class="card-title" style="margin:0;" id="j-title">🧭 Mood journey · recording</div>
        <div id="j-meta">0:00 · 0 points</div>
      </div>
      <svg id="spark" viewBox="0 0 372 96" width="372" height="96">
        <line x1="0" y1="48" x2="372" y2="48" stroke="rgba(255,255,255,0.16)"/>
        <polyline id="j-v" fill="none" stroke="#FFD23F" stroke-width="2" points=""/>
        <polyline id="j-a" fill="none" stroke="#3D8BFF" stroke-width="2" points=""/>
      </svg>
      <div class="legend"><span style="background:#FFD23F"></span>Valence<span style="background:#3D8BFF"></span>Arousal
        · full report on the 🧭 Mood Journey page</div>
    </div>
  </div>
</div>
<canvas id="canvas"></canvas>

<script>
const API = "http://127.0.0.1:5050";
const PAD = __PAD__;
const EMO = __EMO__;      // emoji + colour per emotion, from app.py
const LABEL = { happy:[9,4,"start"], surprise:[0,-10,"middle"], angry:[0,-10,"middle"],
                fear:[-9,4,"end"], disgust:[-9,4,"end"], sad:[-9,4,"end"], neutral:[9,15,"start"] };
const X = v => 200 + v * 150, Y = a => 185 - a * 150;
const $ = id => document.getElementById(id);
const sign = n => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(2);
const mmss = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");

let running = false, firstFrame = true, last = null, trail = [], loopId = 0;
let arMode = "face";                     // face | above | off
let session = null, jStart = 0, jPoints = [];

// Emotion bars
$("bars").innerHTML = Object.keys(EMO).map(k =>
  `<div class="bar-row"><div class="bar-label">${k[0].toUpperCase()+k.slice(1)}</div>
   <div class="bar-track"><div class="bar-fill" id="b-${k}" style="background:${EMO[k].c}"></div></div>
   <div class="bar-val" id="v-${k}">0%</div></div>`).join("");

// Reference points on the map
$("anchors").innerHTML = Object.entries(PAD).map(([k, p]) => {
  const [dx, dy, anc] = LABEL[k] || [8, 4, "start"];
  const x = X(p[0]), y = Y(p[1]);
  return `<circle cx="${x}" cy="${y}" r="4" fill="${EMO[k].c}" opacity="0.55"/>
          <text x="${x+dx}" y="${y+dy}" fill="#b3acd6" font-size="11" text-anchor="${anc}">${k}</text>`;
}).join("");

function setStatus(text, cls) {
  $("status").style.display = "block";
  $("status").className = cls || "";
  $("status-text").textContent = text;
}

// ── Emotion map dot ──────────────────────────
function moveDot(v, a, color) {
  const x = X(v), y = Y(a);
  trail.push([x, y, color]);
  if (trail.length > 14) trail.shift();
  $("trail").innerHTML = trail.slice(0, -1).map(([tx, ty, tc], i) =>
    `<circle cx="${tx}" cy="${ty}" r="3.5" fill="${tc}" opacity="${(0.08 + 0.45 * i / trail.length).toFixed(2)}"/>`).join("");
  $("dot").style.transform = `translate(${x}px, ${y}px)`;
  $("dot").style.opacity = 1;
  $("dot-core").setAttribute("fill", color);
  $("dot-halo").setAttribute("fill", color);
}

// ── AR emoji filter ──────────────────────────
function cycleAR() {
  arMode = arMode === "face" ? "above" : arMode === "above" ? "off" : "face";
  const label = {face: "on face", above: "above head", off: "off"}[arMode];
  $("ar-btn").textContent = "🎭 AR: " + label;
  $("ar-btn").classList.toggle("on", arMode !== "off");
  if (arMode === "off") $("ar").style.display = "none";
  else if (last && last.face) placeAR(last.face, EMO[last.dominant].e);
}

function placeAR(face, emoji) {
  if (!running || arMode === "off" || !face || !face.w) { $("ar").style.display = "none"; return; }
  const video = $("video"), vw = video.videoWidth, vh = video.videoHeight;
  if (!vw) return;
  // video is shown with object-fit: cover in a 480×360 box, mirrored like a selfie
  const s = Math.max(480 / vw, 360 / vh), dw = vw * s, dh = vh * s;
  const ox = (480 - dw) / 2, oy = (360 - dh) / 2;
  const fw = face.w * dw, fh = face.h * dh;
  const fx = 480 - (ox + face.x * dw + fw);        // mirror horizontally
  const fy = oy + face.y * dh;
  const cx = fx + fw / 2, cy = fy + fh / 2;

  let size, top;
  if (arMode === "face") { size = Math.max(fw, fh) * 1.25; top = cy - size / 2; }
  else                   { size = fw * 0.62;               top = Math.max(fy - size * 1.02, 4); }

  const el = $("ar");
  el.textContent = emoji;
  el.style.display = "block";
  el.style.width = size + "px";
  el.style.height = size + "px";
  el.style.fontSize = (size * 0.86) + "px";
  el.style.lineHeight = size + "px";
  el.style.left = (cx - size / 2) + "px";
  el.style.top = top + "px";
}

// ── Mood journey sparkline ───────────────────
function newJourney() {
  session = Date.now().toString();
  jStart = performance.now();
  jPoints = [];
  drawJourney();
}

function drawJourney() {
  const n = jPoints.length;
  const elapsed = n ? jPoints[n - 1].t : 0;
  $("j-meta").textContent = mmss(elapsed) + " · " + n + " point" + (n === 1 ? "" : "s");
  const pts = jPoints.slice(-180);
  if (pts.length < 2) { $("j-v").setAttribute("points", ""); $("j-a").setAttribute("points", ""); return; }
  const t0 = pts[0].t, span = Math.max(pts[pts.length - 1].t - t0, 1);
  const line = key => pts.map(p => `${((p.t - t0) / span * 368 + 2).toFixed(1)},${(48 - p[key] * 44).toFixed(1)}`).join(" ");
  $("j-v").setAttribute("points", line("v"));
  $("j-a").setAttribute("points", line("a"));
}

// ── Camera + analysis loop ───────────────────
async function startCam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:{width:640, height:480}});
    $("video").srcObject = stream;
    $("cam-msg").textContent = "";
    $("j-title").textContent = "🧭 Mood journey · recording";
    $("placeholder").style.display = "none";
    $("overlay").style.display = "block";
    $("controls").style.display = "flex";
    setStatus("Warming up the AI model…");
    $("zone").textContent = "Warming up…";
    $("hint").textContent = "First result can take 10–20 seconds while the model loads.";
    newJourney();
    running = true;
    loop(++loopId);
  } catch (e) {
    $("cam-msg").textContent = "Camera blocked or in use. Allow camera access in the address bar (or close other apps using it), then try again.";
  }
}

function stopCam() {
  running = false;
  const stream = $("video").srcObject;
  if (stream) stream.getTracks().forEach(t => t.stop());
  $("video").srcObject = null;
  ["overlay", "controls", "ar", "status", "explain"].forEach(id => $(id).style.display = "none");
  $("placeholder").style.display = "flex";
  $("cam-msg").textContent = "Camera stopped. Your mood journey was saved.";
  $("j-title").textContent = "🧭 Mood journey · saved";
  $("zone").textContent = "Camera off";
  $("zone").style.color = "#b3acd6";
  $("dot").style.opacity = 0.25;
  firstFrame = true;
}

function grabFrame() {
  const video = $("video");
  const canvas = $("canvas");
  canvas.width = 480;
  canvas.height = Math.round(480 * video.videoHeight / video.videoWidth);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.85);
}

async function loop(id) {
  if (!running || id !== loopId) return;      // an older loop stops itself
  const wait = await analyzeFrame();
  setTimeout(() => loop(id), wait);
}

async function analyzeFrame() {
  if (!$("video").videoWidth) return 300;
  const image = grabFrame();
  const t0 = performance.now();
  let data;
  try {
    const res = await fetch(API + "/analyze", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({image, session})
    });
    data = await res.json();
  } catch (e) {
    setStatus("AI engine not reachable — restart: streamlit run app.py", "offline");
    $("hint").textContent = "";
    return 2000;
  }
  const ms = Math.round(performance.now() - t0);
  if (!running) return 400;
  if (firstFrame) { firstFrame = false; $("hint").textContent = ""; }

  if (data.ok) {
    last = data;
    setStatus("Live · " + ms + " ms", "live");
    $("hint").textContent = "";
    const d = data.dominant, m = EMO[d] || {e:"🙂", c:"#f5f5f7"};
    $("emo-emoji").textContent = m.e;
    $("emo-name").textContent = d[0].toUpperCase() + d.slice(1);
    $("emo-name").style.color = m.c;
    $("emo-conf").textContent = (data.scores[d] || 0).toFixed(1) + "% confident";
    for (const k of Object.keys(EMO)) {
      const v = data.scores[k] || 0;
      $("b-"+k).style.width = v + "%";
      $("v-"+k).textContent = v.toFixed(1) + "%";
    }
    const dm = data.dims;
    moveDot(dm.valence, dm.arousal, m.c);
    $("zone").textContent = dm.zone;
    $("zone").style.color = m.c;
    $("d-v").textContent = sign(dm.valence);
    $("d-a").textContent = sign(dm.arousal);
    $("d-d").textContent = sign(dm.dominance);
    placeAR(data.face, m.e);
    jPoints.push({t: (performance.now() - jStart) / 1000, v: dm.valence, a: dm.arousal});
    drawJourney();
  } else if (data.reason === "no_face") {
    setStatus("Live · looking for a face", "live");
    $("emo-emoji").textContent = "🔍";
    $("emo-name").textContent = "No face";
    $("emo-name").style.color = "#b3acd6";
    $("emo-conf").textContent = "";
    $("dot").style.opacity = 0.25;
    $("ar").style.display = "none";
    $("zone").textContent = "No face";
    $("zone").style.color = "#b3acd6";
    $("hint").textContent = "Face the camera with good lighting on your face.";
  } else {
    setStatus("Engine error — see terminal", "offline");
    $("hint").textContent = data.error || "";
  }
  return 400;
}

// ── Explain (AI heatmap) ─────────────────────
async function explainNow() {
  if (!$("video").videoWidth) return;
  const image = grabFrame();
  $("explain").style.display = "block";
  $("explain-img").style.display = "none";
  $("explain-cap").style.display = "none";
  $("explain-wait").style.display = "flex";
  try {
    const res = await fetch(API + "/explain", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({image})
    });
    const data = await res.json();
    $("explain-wait").style.display = "none";
    if (!data.ok) {
      $("explain-cap").innerHTML = data.reason === "no_face"
        ? "No face found in that frame — look at the camera and try again."
        : "Couldn't explain: " + (data.error || "unknown error");
      $("explain-cap").style.display = "block";
      return;
    }
    $("explain-img").src = data.image;
    $("explain-img").style.display = "block";
    const zones = Object.entries(data.zones).sort((a, b) => b[1] - a[1]);
    const t = data.target, em = (EMO[t] || {e:""}).e;
    const lead = data.max_drop < 1
      ? `Covering any single part barely changed <b>${em} ${t[0].toUpperCase() + t.slice(1)}</b> — the AI is using the whole face.<br>`
      : `To decide <b>${em} ${t[0].toUpperCase() + t.slice(1)}</b>, the AI relied most on the <b>${zones[0][0].toLowerCase()}</b>.<br>`;
    $("explain-cap").innerHTML = lead +
      zones.map(([z, p]) => `${z} <b>${p.toFixed(0)}%</b>`).join(" · ") +
      `<br><span style="color:#b3acd6">Red = covering this part changes the answer most.</span>`;
    $("explain-cap").style.display = "block";
  } catch (e) {
    $("explain-wait").style.display = "none";
    $("explain-cap").textContent = "AI engine not reachable.";
    $("explain-cap").style.display = "block";
  }
}

function closeExplain() { $("explain").style.display = "none"; }

// ── Save moment ──────────────────────────────
async function saveMoment() {
  const btn = $("save-btn");
  if (!last) { btn.textContent = "Wait for a result first"; setTimeout(() => btn.textContent = "📌 Save moment", 1500); return; }
  try {
    const res = await fetch(API + "/save", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({dominant: last.dominant, scores: last.scores})
    });
    const ok = (await res.json()).ok;
    btn.textContent = ok ? "✓ Saved to History" : "Couldn't save";
  } catch (e) {
    btn.textContent = "Couldn't save";
  }
  setTimeout(() => btn.textContent = "📌 Save moment", 1500);
}
</script>
</body>
</html>
        """
        live_html = live_html.replace("__PAD__", json.dumps({k: list(v) for k, v in PAD.items()}))
        live_html = live_html.replace("__EMO__", json.dumps(
            {k: {"e": m["emoji"], "c": m["color"]} for k, m in EMOTION_META.items()}, ensure_ascii=False))
        st.components.v1.html(live_html, height=700)

    # ── Upload mode ──────────────────────────
    else:
        uploaded = st.file_uploader(
            "Choose a photo with a clear, front-facing face",
            type=["jpg", "jpeg", "png"],
        )
        img_bytes = uploaded.getvalue() if uploaded else None
        file_key = f"{uploaded.name}-{len(img_bytes)}" if uploaded else None

        # Forget the old result when a different photo is chosen
        if st.session_state.get("upload_key") != file_key:
            st.session_state.upload_key = file_key
            st.session_state.upload_result = None
            st.session_state.upload_explain = None

        if img_bytes:
            col_img, col_tip = st.columns([1, 1.3])
            with col_img:
                st.image(cv2.cvtColor(fix_rotation(img_bytes), cv2.COLOR_BGR2RGB),
                         caption="Your photo", width=340)
            with col_tip:
                callout("<b>Tips for best results</b><br>Face the camera directly · good light on your face · "
                        "one face per photo · no heavy shadows", "📸")
                detect = st.button("🔍 Detect emotion", type="primary", use_container_width=True)

            if detect:
                with st.spinner("Analyzing… (first run may take 1–2 min to download model)"):
                    try:
                        dominant, scores = analyze_image(img_bytes)
                        entry = {
                            "time":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "source":   "Upload",
                            "dominant": dominant,
                            "scores":   scores,
                        }
                        st.session_state.history.append(entry)
                        save_history()
                        st.session_state.upload_result = entry
                        st.session_state.upload_explain = None
                    except ValueError:
                        st.error("❌ No face detected. Make sure the photo shows a clear, front-facing face.")
                    except Exception as e:
                        st.error(f"❌ Unexpected error: {e}")

        result = st.session_state.get("upload_result")
        if img_bytes and result:
            dominant, scores = result["dominant"], result["scores"]
            result_banner(dominant, scores)
            col_bar, col_map = st.columns([3, 2])
            with col_bar:
                st.plotly_chart(bar_chart(scores), use_container_width=True)
            with col_map:
                st.plotly_chart(emotion_map_2d([result], height=360), use_container_width=True)
            dims_metrics(scores)

            # ── Explainable AI ──
            st.divider()
            st.subheader("🔬 Why did the AI decide this?")
            st.caption(
                "AI heatmap using occlusion sensitivity (Zeiler & Fergus, 2014): we cover small parts "
                "of the face one at a time and measure how much the prediction drops. "
                "Red = the AI depends on this part the most."
            )
            if st.button("🔬 Explain with AI heatmap", use_container_width=True):
                with st.spinner("Covering 64 small parts of the face one by one… (5–15 s)"):
                    try:
                        st.session_state.upload_explain = explain_face(fix_rotation(img_bytes))
                    except ValueError:
                        st.error("❌ No face detected for the heatmap.")
                    except Exception as e:
                        st.error(f"❌ Couldn't explain: {e}")

            ex = st.session_state.get("upload_explain")
            if ex:
                target = ex["target"]
                zones = sorted(ex["zones"].items(), key=lambda kv: kv[1], reverse=True)
                c1, c2, c3 = st.columns([1, 1, 1.2])
                with c1:
                    st.image(cv2.cvtColor(ex["face"], cv2.COLOR_BGR2RGB), caption="Face the AI saw",
                             use_container_width=True)
                with c2:
                    st.image(cv2.cvtColor(ex["face_overlay"], cv2.COLOR_BGR2RGB), caption="AI heatmap",
                             use_container_width=True)
                with c3:
                    if ex["max_drop"] < 1:
                        st.markdown(
                            f"Covering any single part barely changed **{EMOTION_META[target]['emoji']} "
                            f"{target.capitalize()}** ({ex['base_score']:.0f}%). The AI is using the whole face."
                        )
                    else:
                        st.markdown(
                            f"To decide **{EMOTION_META[target]['emoji']} {target.capitalize()}** "
                            f"({ex['base_score']:.0f}%), the AI relied most on the **{zones[0][0].lower()}**."
                        )
                    for name, pct in zones:
                        st.markdown(f"**{name}** · {pct:.0f}%")
                        st.progress(min(int(pct), 100))
                    st.caption(
                        f"Biggest single drop when a part was covered: {ex['max_drop']:.0f} points. "
                        "Face zones are approximate (top / middle / bottom of the face box)."
                    )


# ─────────────────────────────────────────────
# 🧭 Mood Journey
# ─────────────────────────────────────────────
elif page == "🧭 Mood Journey":
    page_header("🧭", "Mood Journey",
                "Every live-webcam session becomes a path through emotion space, so you see how a mood "
                "changes over time, not just one moment.")

    sessions = [s for s in load_journeys() if len(s.get("points", [])) >= 2]
    if not sessions:
        callout("No journeys yet. Go to <b>🔍 Analyze → 🎥 Live Webcam</b> and enable the camera. "
                "Your journey records automatically.", "🧭")
    else:
        def _label(s):
            pts = s["points"]
            return f"{s['start']}  ·  {_mmss(pts[-1]['t'])}  ·  {len(pts)} points"

        options = list(reversed(sessions))          # newest first
        chosen = st.selectbox("Session", options, format_func=_label)
        pts = chosen["points"]

        zones = [quadrant(p["v"], p["a"]) for p in pts]
        zone_counts = {z: zones.count(z) for z in ZONE_COLORS if zones.count(z)}
        emo_counts = {e: sum(1 for p in pts if p["dominant"] == e) for e in EMOTIONS}
        emo_counts = {e: c for e, c in emo_counts.items() if c}
        top_zone = max(zone_counts, key=zone_counts.get)
        top_emo = max(emo_counts, key=emo_counts.get)
        swings = sum(1 for a, b in zip(zones, zones[1:]) if a != b)
        avg_v = sum(p["v"] for p in pts) / len(pts)
        avg_a = sum(p["a"] for p in pts) / len(pts)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Duration", _mmss(pts[-1]["t"]))
        c2.metric("Avg valence", f"{avg_v:+.2f}")
        c3.metric("Avg arousal", f"{avg_a:+.2f}")
        c4.metric("Mood changes", swings, help="How many times you moved into a different zone")
        c5.metric("Top emotion", f"{EMOTION_META[top_emo]['emoji']} {top_emo.capitalize()}")

        pct = 100 * zone_counts[top_zone] / len(pts)
        st.markdown(
            f"<div style='font-size:22px; font-weight:600; margin:12px 0 4px;'>"
            f"You spent <span style='color:{ZONE_COLORS[top_zone]}'>{pct:.0f}%</span> of this session "
            f"<span style='color:{ZONE_COLORS[top_zone]}'>{top_zone}</span>.</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Mood over time")
        st.plotly_chart(journey_timeline(pts), use_container_width=True)

        col_path, col_share = st.columns([3, 2])
        with col_path:
            st.subheader("Path on the emotion map")
            st.plotly_chart(journey_path_map(pts), use_container_width=True)
        with col_share:
            st.subheader("Breakdown")
            st.plotly_chart(share_bars(zone_counts, ZONE_COLORS, "Time in each zone"),
                            use_container_width=True)
            st.plotly_chart(
                share_bars({e.capitalize(): c for e, c in emo_counts.items()},
                           {e.capitalize(): EMOTION_META[e]["color"] for e in EMOTIONS},
                           "Detected emotions"),
                use_container_width=True,
            )

        col_dl, col_clr = st.columns(2)
        with col_dl:
            df = pd.DataFrame(pts).rename(columns={"t": "seconds", "v": "valence",
                                                   "a": "arousal", "d": "dominance"})
            df.insert(1, "zone", zones)
            st.download_button("⬇️ Export this journey (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name=f"emosense_journey_{chosen['id']}.csv", mime="text/csv",
                               use_container_width=True)
        with col_clr:
            if st.button("🗑️ Delete all journeys", use_container_width=True):
                clear_journeys()
                st.rerun()


# ─────────────────────────────────────────────
# 📋 History
# ─────────────────────────────────────────────
elif page == "📋 History":
    page_header("📋", "History", "Every saved result, with its emotion scores and position on the emotion map.")

    history = st.session_state.history

    if not history:
        callout("Nothing saved yet. Upload a photo, or press <b>📌 Save moment</b> on the live webcam.", "📋")
    else:
        total = len(history)

        # Summary stats
        c1, c2, c3 = st.columns(3)
        counts = {e: sum(1 for h in history if h["dominant"] == e) for e in EMOTIONS}
        top = max(counts, key=counts.get)
        c1.metric("Total analyses", total)
        c2.metric("Most frequent", f"{EMOTION_META[top]['emoji']} {top.capitalize()}")
        c3.metric("Last analysis", history[-1]["time"])

        st.divider()

        # Trend chart
        if total >= 2:
            st.subheader("Emotion trend over time")
            fig_trend = history_trend_chart(history)
            if fig_trend:
                st.plotly_chart(fig_trend, use_container_width=True)

        # Full table
        st.subheader("All results")
        rows = []
        for h in history:
            row = {
                "_emotion": h["dominant"],
                "Time":     h["time"],
                "Source":   h["source"],
                "Dominant": f"{EMOTION_META[h['dominant']]['emoji']} {h['dominant'].capitalize()}",
            }
            row.update({
                e.capitalize(): f"{h['scores'].get(e, 0):.1f}%"
                for e in EMOTIONS
            })
            d = to_dimensions(h["scores"])
            row.update({
                "Valence": d["valence"], "Arousal": d["arousal"], "Dominance": d["dominance"],
                "Zone": quadrant(d["valence"], d["arousal"]),
            })
            rows.append(row)

        html_table(list(reversed(rows)))          # newest first
        st.write("")

        # Export
        col_clear, col_export = st.columns([1, 1])
        with col_export:
            csv = pd.DataFrame(rows).drop(columns=["_emotion"]).to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export CSV",
                data=csv,
                file_name=f"emosense_history_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_clear:
            if st.button("🗑️ Clear history", use_container_width=True):
                clear_history()
                st.session_state.history = []
                st.rerun()


# ─────────────────────────────────────────────
# 🧪 Evaluate — how accurate is the AI?
# ─────────────────────────────────────────────
elif page == "🧪 Evaluate":
    page_header("🧪", "Evaluate",
                "Test the AI on photos where you already know the right answer, and measure how accurate it really is.")

    callout(
        "<b>How to prepare test photos</b><br>"
        "Put photos in folders named after the emotion and zip them: "
        "<code>happy/</code> <code>sad/</code> <code>angry/</code> <code>fear/</code> "
        "<code>surprise/</code> <code>disgust/</code> <code>neutral/</code>. "
        "Or upload photos named like <code>happy_01.jpg</code>.<br>"
        "<b>Optional:</b> test lighting and angles by adding condition folders, for example "
        "<code>bright/happy/</code>, <code>dim/happy/</code>, <code>side/happy/</code>.",
        "📁",
    )

    files = st.file_uploader("Upload a .zip of labeled photos, or many labeled photos",
                             type=["zip", "jpg", "jpeg", "png", "webp"], accept_multiple_files=True)

    if files:
        items = collect_test_images(files)
        depth = common_folder_depth([p for p, _ in items])
        labeled = [(p, b, label_from_path(p), condition_from_path(p, depth)) for p, b in items]
        unlabeled = [p for p, _, lab, _ in labeled if lab is None]
        labeled = [x for x in labeled if x[2] is not None]
        key = "|".join(f.name + str(f.size) for f in files)

        if not labeled:
            callout("No labeled photos found. Name folders or files after an emotion "
                    "(happy, sad, angry, fear, surprise, disgust, neutral).", "⚠️")
        else:
            counts = {e: sum(1 for x in labeled if x[2] == e) for e in EMOTION_ORDER}
            chips = " ".join(
                f"<span class='pill-chip' style='--c:{EMOTION_META[e]['color']}'>"
                f"{EMOTION_META[e]['emoji']} {e.capitalize()} · {n}</span>"
                for e, n in counts.items() if n)
            conds = sorted({x[3] for x in labeled})
            cond_txt = (" · conditions: " + ", ".join(f"<b>{c}</b>" for c in conds)) if conds != ["all"] else ""
            st.markdown(f"<div style='margin:6px 0 14px; line-height:2.2'>{chips}</div>"
                        f"<div style='color:var(--muted); font-size:14px'>{len(labeled)} labeled photos{cond_txt}"
                        f"{f' · {len(unlabeled)} skipped (no emotion in name)' if unlabeled else ''}</div>",
                        unsafe_allow_html=True)
            if len(labeled) > 500:
                callout("That's a lot of photos. It works, but it may take several minutes.", "⏳")

            if st.button(f"🧪 Run evaluation on {len(labeled)} photos", type="primary", use_container_width=True):
                results, mistakes, errors = [], [], []
                bar = st.progress(0.0, text="Starting… (first photo loads the model)")
                for i, (path, data, true, cond) in enumerate(labeled):
                    pred, scores, err = evaluate_one(data)
                    if err:
                        errors.append(f"{path}: {err}")
                    r = {"file": path, "condition": cond, "true": true, "pred": pred,
                         "conf": float(scores[pred]) if pred else 0.0}
                    if scores:
                        d = to_dimensions(scores)
                        r.update(valence=d["valence"], arousal=d["arousal"])
                    results.append(r)
                    if pred and pred != true and len(mistakes) < 12:
                        mistakes.append({**r, "thumb": small_thumb(data)})
                    bar.progress((i + 1) / len(labeled), text=f"Analyzed {i + 1} of {len(labeled)} photos")
                bar.empty()
                st.session_state.eval = {"key": key, "results": results, "mistakes": mistakes,
                                         "errors": errors, "time": datetime.now().strftime("%Y-%m-%d %H:%M")}

    ev = st.session_state.get("eval")
    if files and ev and ev["key"] == "|".join(f.name + str(f.size) for f in files):
        results = ev["results"]
        m = compute_metrics(results)
        if ev["errors"]:
            st.error(f"❌ {len(ev['errors'])} photos failed with an error (not a missing face). "
                     f"First one: {ev['errors'][0][:300]}")

        if m["n_evaluated"] == 0:
            callout("The AI could not find a face in any photo. Use clear, front-facing photos.", "⚠️")
        else:
            # Summary sentence for the report
            pc = m["per_class"]
            ranked = sorted([e for e in EMOTION_ORDER if pc[e]["recall"] is not None],
                            key=lambda e: pc[e]["recall"], reverse=True)
            off = [(t, p, m["matrix"][t][p]) for t in EMOTION_ORDER for p in EMOTION_ORDER
                   if t != p and m["matrix"][t][p]]
            top_conf = max(off, key=lambda x: x[2]) if off else None
            summary = (f"The AI was right on <b>{round(m['accuracy'] * m['n_evaluated'])} of {m['n_evaluated']}</b> "
                       f"photos with a detected face (<b>{100 * m['accuracy']:.0f}%</b>; random guessing ≈ 14%).")
            if len(ranked) >= 2:
                summary += (f" Best at <b>{ranked[0]}</b> ({100 * pc[ranked[0]]['recall']:.0f}% recall), "
                            f"weakest at <b>{ranked[-1]}</b> ({100 * pc[ranked[-1]]['recall']:.0f}%).")
            if top_conf:
                summary += f" Most common mistake: <b>{top_conf[0]}</b> read as <b>{top_conf[1]}</b> ({top_conf[2]}×)."
            if m["n_no_face"]:
                summary += f" No face found in {m['n_no_face']} photo{'s' if m['n_no_face'] != 1 else ''}."
            callout(summary, "📊")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{100 * m['accuracy']:.1f}%",
                      help="Correct ÷ photos where a face was found")
            c2.metric("Macro F1", f"{100 * m['macro_f1']:.1f}%" if m["macro_f1"] is not None else "—",
                      help="Average F1 over emotions: fair even when classes have different photo counts")
            c3.metric("Face found", f"{100 * m['n_evaluated'] / m['n_total']:.0f}%",
                      help=f"{m['n_evaluated']} of {m['n_total']} photos")
            c4.metric("Strict accuracy", f"{100 * m['strict_accuracy']:.1f}%",
                      help="Counts 'no face found' as wrong")

            st.subheader("Confusion matrix")
            st.caption("Each row is the true emotion; each column is what the AI said. "
                       "The diagonal is correct answers. Percentages are per row (recall).")
            norm = st.radio("Show", ["Percent", "Counts"], horizontal=True, label_visibility="collapsed",
                            key="cm_mode") == "Percent"
            st.plotly_chart(confusion_fig(m["matrix"], normalize=norm), use_container_width=True)

            st.subheader("Per-emotion scores")
            st.caption("Precision: when the AI says X, how often it's right. "
                       "Recall: of the real X photos, how many it found. F1 balances both.")
            st.plotly_chart(per_class_fig(pc), use_container_width=True)
            fmt = lambda v: f"{100 * v:.0f}%" if v is not None else "—"   # noqa: E731
            html_table([{
                "Emotion": f"{EMOTION_META[e]['emoji']} {e.capitalize()}",
                "Photos": pc[e]["support"] + pc[e]["no_face"],
                "Precision": fmt(pc[e]["precision"]), "Recall": fmt(pc[e]["recall"]),
                "F1": fmt(pc[e]["f1"]), "No face": pc[e]["no_face"],
            } for e in EMOTION_ORDER if pc[e]["support"] + pc[e]["no_face"]])

            if len(m["by_condition"]) > 1:
                st.subheader("Accuracy by condition")
                st.caption("How lighting or camera angle changes the result.")
                st.plotly_chart(condition_fig(m["by_condition"]), use_container_width=True)

            col_dim, col_conf = st.columns([3, 2])
            with col_dim:
                st.subheader("Dimension check")
                st.caption("Average position of each true emotion's photos on the emotion map. "
                           "The dotted line starts where that emotion should be.")
                st.plotly_chart(dimension_check_fig(results), use_container_width=True)
            with col_conf:
                st.subheader("Is the AI confident when it's right?")
                ok, bad = m["avg_conf_correct"], m["avg_conf_wrong"]
                st.metric("Avg confidence when right", f"{ok:.0f}%" if ok is not None else "—")
                st.metric("Avg confidence when wrong", f"{bad:.0f}%" if bad is not None else "—")
                if ok is not None and bad is not None:
                    st.caption("A big gap means low confidence is a useful warning sign."
                               if ok - bad >= 10 else
                               "A small gap means the AI can be confidently wrong.")

            if ev["mistakes"]:
                st.subheader("Examples of mistakes")
                cols = st.columns(6)
                for i, r in enumerate(ev["mistakes"]):
                    with cols[i % 6]:
                        st.image(r["thumb"], use_container_width=True,
                                 caption=f"{r['true']} → {r['pred']} ({r['conf']:.0f}%)")

            df = pd.DataFrame([{
                "file": r["file"], "condition": r["condition"], "true_emotion": r["true"],
                "ai_emotion": r["pred"] or "no face", "confidence": round(r["conf"], 1),
                "correct": r["pred"] == r["true"],
                "valence": r.get("valence"), "arousal": r.get("arousal"),
            } for r in results])
            st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False).encode("utf-8"),
                               file_name=f"emosense_evaluation_{datetime.now().strftime('%Y%m%d')}.csv",
                               mime="text/csv", use_container_width=True)


# ─────────────────────────────────────────────
# 📖 About — method, limitations, references
# ─────────────────────────────────────────────
elif page == "📖 About":
    page_header("📖", "About Outside In",
                "How EmoSense AI works, the science behind it, and what it can't do.")

    st.markdown(f"""
    <div class='steps' style='grid-template-columns: repeat(5, 1fr);'>
      <div class='step' style='--c:{EMOTION_META["happy"]["color"]}'><div class='step-n'>1 · Capture</div>
        <div class='step-d'>Webcam frame or uploaded photo</div></div>
      <div class='step' style='--c:{EMOTION_META["surprise"]["color"]}'><div class='step-n'>2 · Detect</div>
        <div class='step-d'>OpenCV finds the face (Haar cascade)</div></div>
      <div class='step' style='--c:{EMOTION_META["angry"]["color"]}'><div class='step-n'>3 · Classify</div>
        <div class='step-d'>DeepFace CNN on a 48×48 grayscale face → 7 probabilities</div></div>
      <div class='step' style='--c:{EMOTION_META["fear"]["color"]}'><div class='step-n'>4 · Map</div>
        <div class='step-d'>Probabilities → one point in valence · arousal · dominance</div></div>
      <div class='step' style='--c:{EMOTION_META["sad"]["color"]}'><div class='step-n'>5 · Explain</div>
        <div class='step-d'>Heatmap, mood journey, history, evaluation</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("The emotion map (dimensional model)")
    callout(
        "Instead of only picking 1 of 7 boxes, every result becomes a point in emotion space: "
        "<b>valence</b> (unpleasant → pleasant), <b>arousal</b> (calm → excited) and "
        "<b>dominance</b> (controlled → in control). Each emotion has a fixed position, and we take "
        "the weighted average using DeepFace's probabilities:<br><br>"
        "<span style='font-family:Fredoka,sans-serif; font-size:20px; color:var(--ink)'>"
        "valence = Σ p<sub>i</sub> × v<sub>i</sub></span> &nbsp;(same for arousal and dominance)<br><br>"
        "Example: happy 60.7%, neutral 28.5%, sad 9.9% → 0.607×0.81 + 0.285×0 + 0.099×(−0.63) + … "
        "≈ <b>+0.42 valence</b>.", "🧭")

    st.subheader("Explainable AI (heatmap)")
    callout(
        "<b>Occlusion sensitivity:</b> the face is split into an 8×8 grid. We cover one patch at a time "
        "with the face's average color and run the model again. The bigger the drop in the predicted "
        "emotion's score, the more that part mattered (red). 64 covered versions + 1 original = 65 runs. "
        "The importance is then summed into eyes & brows, nose & cheeks, and mouth & chin.", "🔬")

    st.subheader("How we measure accuracy")
    callout(
        "On the <b>🧪 Evaluate</b> page we run the AI on labeled photos and report "
        "<b>accuracy</b>, <b>precision</b> (when it says X, how often it's right), "
        "<b>recall</b> (how many real X photos it finds), <b>F1</b> and a <b>confusion matrix</b> "
        "showing which emotions get mixed up. Condition folders (bright / dim / side) test lighting and angle.",
        "🧪")

    st.subheader("Limitations and responsible use")
    callout(
        "• It reads facial <b>expression</b>, not true inner feeling.<br>"
        "• The emotion-map positions are approximate; the mapping is our calculation, "
        "not a model trained on valence/arousal labels.<br>"
        "• Accuracy drops with poor lighting, side angles and occlusion; one face at a time.<br>"
        "• Training data can carry bias across people and contexts, so results are feedback, never diagnosis.<br>"
        "• <b>Privacy:</b> all analysis runs on this computer. Photos and webcam frames are not saved; "
        "History and Mood Journey store only numbers.", "⚖️")

    st.subheader("References")
    st.markdown("""
    <div class='callout' style='display:block; font-size:14px; line-height:1.9'>
    Serengil, S. I., & Özpınar, A. (2021). HyperExtended LightFace: A facial attribute analysis framework.
    <i>7th International Conference on Engineering and Emerging Technologies (ICEET)</i>. doi:10.1109/ICEET53442.2021.9659697<br>
    Goodfellow, I. J., et al. (2013). Challenges in representation learning: A report on three machine
    learning contests (FER-2013 dataset). <i>ICONIP 2013</i>.<br>
    Russell, J. A. (1980). A circumplex model of affect. <i>Journal of Personality and Social Psychology, 39</i>(6), 1161–1178.<br>
    Russell, J. A., & Mehrabian, A. (1977). Evidence for a three-factor theory of emotions.
    <i>Journal of Research in Personality, 11</i>(3), 273–294.<br>
    Zeiler, M. D., & Fergus, R. (2014). Visualizing and understanding convolutional networks. <i>ECCV 2014</i>.<br>
    Viola, P., & Jones, M. (2001). Rapid object detection using a boosted cascade of simple features. <i>CVPR 2001</i>.
    </div>
    """, unsafe_allow_html=True)

    st.caption("Outside In · EmoSense AI · Introduction to AI · Yuan Ze University · "
               "Python · Streamlit · DeepFace · TensorFlow · OpenCV · Flask · Plotly")
