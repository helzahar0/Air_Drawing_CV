import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np
import io
import os
import subprocess
import sys
from pathlib import Path

import cv2
from PIL import ImageDraw, ImageFont

from fingertip_gesture import get_fingertip
from hand_segmentation import get_hand_mask
from model_loader import ensure_model, recognize

st.set_page_config(
    page_title="AirScribe",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)


defaults = {
    "color": "#9588F0",
    "brush": 8,
    "tool": "draw",
    "reset": 0,
    "status": "Draw something!",
    "camera_mode": False,
    "result": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Courier Prime', monospace !important;
}

.stApp {
    background:
        linear-gradient(
            180deg,
            #9ED9F2 0%,
            #B9C9EB 38%,
            #D9ACD1 70%,
            #E68FB8 100%
        );
    background-attachment: fixed;
}


.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;

    background-image:
        linear-gradient(rgba(255,255,255,.17) 2px, transparent 2px),
        linear-gradient(90deg, rgba(255,255,255,.17) 2px, transparent 2px);

    background-size: 60px 60px;
}


header {
    background: transparent !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    position: relative;
    z-index: 1;
    max-width: 1550px;
    padding-top: 20px;
    padding-bottom: 20px;
}


.top-text {
    color: white;
    font-size: 20px;
    font-weight: bold;
    letter-spacing: 2px;
    text-shadow: 1px 2px 4px #9D9BCB;
    margin-bottom: 25px;
}


.window {
    background: #F9E9F2;
    border: 3px solid #BBA5D1;
    border-radius: 11px;
    overflow: hidden;
    box-shadow: 0 8px 18px rgba(100,70,130,.15);
}

.window-bar {
    height: 39px;
    background: #DCD4F8;
    border-bottom: 2px solid #C5B0D6;
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 7px;
    padding-right: 12px;
}

.window-control {
    width: 22px;
    height: 22px;
    border: 2px solid #B9A4CB;
    border-radius: 3px;
    background: #F7E7F2;
    color: #A58EBB;
    text-align: center;
    line-height: 17px;
    font-size: 13px;
}


.tool-body {
    padding: 17px 13px;
    background: #F8E6F1;
}

.tool-caption {
    color: #9B89AE;
    font-size: 13px;
    text-align: center;
    margin-bottom: 12px;
}


.canvas-body {
    padding: 12px;
    background: #F9E9F2;
}

.canvas-bottom {
    height: 32px;
    background: #E8E5F5;
    border-top: 2px solid #C9B9D8;
    display: flex;
}

.canvas-bottom-left {
    width: 38%;
    background: #D9D4F4;
    border-right: 2px solid #C5B4D8;
}


div.stButton > button {
    width: 100%;
    min-height: 42px;
    border-radius: 13px;
    border: 3px solid #BCA5D0;
    background: #FFFFFF;
    color: #A08EAF;
    font-size: 14px;
    font-weight: bold;
    box-shadow: 0 3px 0 #E2CDE1;
    margin-bottom: 5px;
}

div.stButton > button:hover {
    background: #EDE5FF;
    border-color: #9C88CE;
    color: #7663A6;
}


div[data-testid="stSlider"] {
    padding-top: 10px;
}


div[data-testid="stFileUploader"] {
    background: #F9EAF4;
    border-radius: 10px;
    padding: 5px;
}


.decor-folder {
    width: 75px;
    height: 58px;
    background: #B7B1F1;
    border-radius: 4px;
    position: relative;
    margin: 35px auto 0;
    box-shadow: 0 4px 7px rgba(90,70,130,.12);
}

.decor-folder:before {
    content: "";
    position: absolute;
    width: 32px;
    height: 10px;
    background: #B7B1F1;
    top: -8px;
    left: 0;
    border-radius: 4px 4px 0 0;
}

.folder-caption {
    text-align: center;
    color: white;
    font-size: 12px;
    margin-top: 7px;
    letter-spacing: 2px;
}

.star {
    color: white;
    font-size: 23px;
    text-align: center;
    margin-top: 30px;
    text-shadow: 0 2px 5px #C2A5D5;
}

.cloud {
    color: white;
    text-align: center;
    font-size: 35px;
    margin-top: 45px;
}

.small-label {
    color: #9B89AE;
    font-size: 12px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


PALETTE = ["#9588F0", "#4DB69D", "#53C6BD", "#77AEEB", "#A89BF1",
           "#F5C65F", "#F2A58C", "#EE786F", "#E78EB9", "#B8B6C8"]

css = """
.st-key-tools, .st-key-board { background:#F9E9F2; border:3px solid #BBA5D1;
  border-radius:11px; padding:12px; box-shadow:0 8px 18px rgba(100,70,130,.15); }
.st-key-board iframe { border-radius:6px; }
"""
for i, c in enumerate(PALETTE):
    css += f".st-key-palette_{i} button {{ color:{c} !important; font-size:22px; padding:0; }}\n"
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

BAR = ('<div class="window-bar"><div class="window-control">−</div>'
       '<div class="window-control">□</div><div class="window-control">×</div></div>')


@st.cache_resource(show_spinner="Preparing the recognition model...")
def load_model():
    ensure_model()
    return True


load_model()
state = st.session_state

st.markdown('<div class="top-text">Draw Anything!</div>', unsafe_allow_html=True)
left, center, right = st.columns([1.35, 3.5, 1.1], gap="medium")
uploaded_image = None
canvas = None

with left, st.container(key="tools"):
    st.markdown(BAR + '<div class="tool-caption">Drawing Tools</div>', unsafe_allow_html=True)
    if st.button("Draw mode"):
        state.tool = "draw"
        state.status = "Draw mode"
    if st.button("Eraser"):
        state.tool = "eraser"
        state.status = "Eraser mode"
    if st.button("Clear"):
        state.reset += 1
        state.result = ""
        state.status = "Canvas cleared!"
        st.rerun()

    state.brush = st.slider("Brush Size", 2, 30, state.brush)

    st.markdown('<div class="small-label">Choose your color</div>', unsafe_allow_html=True)
    for row in range(2):
        for i, col in enumerate(st.columns(5)):
            index = row * 5 + i
            if col.button("●", key=f"palette_{index}"):
                state.color = PALETTE[index]
                state.tool = "draw"
    st.markdown(f'<div style="background:{state.color};height:8px;border-radius:10px"></div>',
                unsafe_allow_html=True)

    sticker = st.text_input("Text Sticker", max_chars=30, placeholder="Added to saved image")
    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg"],
                                key=f"upload_{state.reset}")
    if uploaded:
        uploaded_image = Image.open(uploaded).convert("RGBA")
        st.image(uploaded_image, use_container_width=True)
        st.caption("Predict uses this image. Press Clear to remove it.")

with center, st.container(key="board"):
    st.markdown(BAR, unsafe_allow_html=True)
    erasing = state.tool == "eraser"
    canvas = st_canvas(
        fill_color="rgba(255,255,255,0)",
        stroke_width=state.brush * 2 if erasing else state.brush,
        stroke_color="#FFFFFF" if erasing else state.color,
        background_color="#FFFFFF",
        height=520,
        width=620,
        drawing_mode="freedraw",
        key=f"canvas_{state.reset}",
        display_toolbar=False,
        update_streamlit=True,
    )

with right:
    st.markdown("".join(
        f'<div class="decor-folder"></div><div class="folder-caption">{t}</div>'
        for t in ["♥ ♥ ♥", "♥ ♥ ♥ ♥", ":)", "chan2"]
    ) + '<div class="star">✦</div><div class="cloud">☁</div>', unsafe_allow_html=True)

drawing = None
if canvas is not None and canvas.image_data is not None:
    rgba = canvas.image_data.astype(np.uint8)
    if np.any(rgba[:, :, 3] > 0):
        layer = Image.fromarray(rgba)
        drawing = Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer)

camera_col, predict_col, result_col = st.columns([1, 1, 2])

if camera_col.button("📷 Camera Mode"):
    state.camera_mode = not state.camera_mode

if predict_col.button("🔮 Predict"):
    target = uploaded_image if uploaded_image is not None else drawing
    label, confidence = recognize(np.array(target)[:, :, [2, 1, 0, 3]]) if target else ("", 0.0)
    state.result = f"Prediction: {label}  ({confidence:.0%})" if label else ""
    state.status = state.result or "Canvas is empty. Draw a digit (0-9) first!"

with result_col:
    st.info(state.status)

if drawing is not None:
    export = drawing.copy()
    if sticker:
        ImageDraw.Draw(export).text((20, 20), sticker, fill=state.color,
                                    font=ImageFont.load_default(size=36))
    buffer = io.BytesIO()
    export.save(buffer, format="PNG")
    st.download_button("💾 Save Drawing", buffer.getvalue(), "AirScribe_Drawing.png", "image/png")

if state.camera_mode:
    has_screen = os.name == "nt" or sys.platform == "darwin" or bool(os.environ.get("DISPLAY"))
    if has_screen:
        st.caption("Live air drawing opens in a separate window (on this computer).")
        if st.button("▶ Start Air Drawing Studio"):
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("air_drawing_features.py"))])
    st.caption("Or take a snapshot to test hand-gesture detection:")
    shot = st.camera_input("Show your hand")
    if shot:
        frame = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        frame = cv2.flip(frame, 1)
        x, y, gesture, fingers = get_fingertip(get_hand_mask(frame))
        if x is not None:
            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
        st.image(frame, channels="BGR", caption=f"Gesture: {gesture} | Fingers: {fingers}")
