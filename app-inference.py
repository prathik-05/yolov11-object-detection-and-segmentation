"""VISION — YOLO26 / YOLOv11 / optional RF-DETR-Seg Object Detection & Segmentation."""

import csv
import importlib.util
import io
import json
import os
import tempfile
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

from anpr import (
    compute_sha256,
    detect_number_plates,
    has_ocr,
    utc_timestamp,
)

_HAS_RFDETR = importlib.util.find_spec("rfdetr") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_USE_HALF = _DEVICE == "cuda"
if _DEVICE == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 1))

torch.classes.__path__ = []

st.set_page_config(
    page_title="VISION — Detection & Segmentation",
    page_icon="○",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# STYLES — Darkroom editorial (Times New Roman · Walnut / Bark / Cream / Ember)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
:root {
  --bg:         #0C0908;
  --bg-side:    #120E0D;
  --surface:    #1B1413;
  --surface-2:  #251B19;
  --border:     rgba(247, 237, 230, 0.10);
  --border-hi:  rgba(247, 237, 230, 0.22);
  --cream:      #F7EDE6;
  --sand:       #DFC7B0;
  --red:        #E03A3E;
  --red-deep:   #B3262E;
  --red-soft:   rgba(224, 58, 62, 0.13);
  --sage:       #8FAF8A;
  --muted:      #9A8C84;
  --serif:      'Times New Roman', Times, Georgia, serif;
  --micro:      -apple-system, BlinkMacSystemFont, 'SF Pro Text', Arial, sans-serif;
  --ease:       cubic-bezier(0.22, 1, 0.36, 1);
}

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}

*, *::before, *::after { box-sizing: border-box; box-shadow: none !important; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
  background-color: var(--bg) !important;
  color: var(--cream) !important;
  font-family: var(--serif) !important;
  -webkit-font-smoothing: antialiased;
}
.main .block-container {
  max-width: 1380px !important;
  padding: 24px clamp(18px, 4vw, 56px) 56px !important;
}
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: rgba(247, 237, 230, 0.14); border-radius: 9999px; }

/* Masthead */
.masthead {
  padding-bottom: 18px;
  margin-bottom: 22px;
  border-bottom: 1px solid var(--border);
}
.masthead-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 14px;
  flex-wrap: wrap;
}
.wordmark {
  font: 500 13px/1 var(--serif);
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sand);
}
.kicker {
  font: 500 10px/1 var(--micro);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
}
.kicker b { color: var(--red); font-weight: 600; }
.masthead h1 {
  font: 500 clamp(32px, 4.2vw, 52px)/0.94 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: -0.01em !important;
  color: var(--cream) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.masthead h1 .hl { color: var(--red); }
.masthead-meta {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 16px;
}
.meta {
  font: 500 10px/1 var(--micro);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9999px;
  padding: 6px 12px;
}
.meta b { color: var(--sand); font-weight: 600; margin-left: 6px; }
.meta b.ok { color: var(--sage); }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--bg-side) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding: 22px 18px !important; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 11px !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span:not([data-testid="stIconMaterial"]) {
  font-family: var(--serif) !important;
  color: var(--cream) !important;
}
/* Protect Material icon fonts from serif override and hide desktop collapse toggle */
[data-testid="stIconMaterial"],
.material-symbols-rounded {
  font-family: 'Material Symbols Rounded' !important;
}
[data-testid="stSidebarCollapseButton"] {
  display: none !important;
}
.sb-brand { padding-bottom: 14px; border-bottom: 1px solid var(--border); }
.sb-brand-name { font: 500 24px/1 var(--serif); letter-spacing: 0.06em; text-transform: uppercase; color: var(--cream); }
.sb-brand-tag { font: 600 9px/1 var(--micro); letter-spacing: 0.12em; text-transform: uppercase; color: var(--red); margin-top: 6px; }
.sb-sec {
  font: 600 10px/1 var(--micro);
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-top: 10px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border);
}
.sb-foot {
  font: 500 9px/1.55 var(--micro);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  padding-top: 12px;
  border-top: 1px solid var(--border);
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--cream) !important;
  font: 500 12px/1 var(--micro) !important;
  transition: border-color 180ms var(--ease) !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
  border-color: var(--border-hi) !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: var(--sand) !important; }
div[data-testid="stSlider"] label, .stCheckbox label {
  font: 500 11px/1.2 var(--micro) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.05em !important;
}
section[data-testid="stSidebar"] .stCheckbox [data-testid="stWidgetLabel"] p {
  font: 500 11px/1.2 var(--micro) !important;
  letter-spacing: 0.04em !important;
  white-space: nowrap !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  background: transparent !important;
  border: none !important;
  border-bottom: 1px solid var(--border) !important;
  padding: 0 !important;
  gap: 28px !important;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  color: var(--muted) !important;
  font: 500 13px/1 var(--serif) !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  padding: 10px 0 12px !important;
  margin-bottom: -1px !important;
  transition: color 200ms var(--ease), border-color 200ms var(--ease) !important;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--cream) !important; }
.stTabs [aria-selected="true"] {
  color: var(--cream) !important;
  border-bottom: 2px solid var(--red) !important;
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 22px !important; }

/* Circular Apple-grade Upload Dropzone (native Streamlit file picker inside a circular + button) */
.stFileUploader label {
  font: 600 10px/1 var(--micro) !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: var(--muted) !important;
  margin-bottom: 8px !important;
}
[data-testid="stFileUploaderDropzone"] {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  justify-content: center !important;
  text-align: center !important;
  gap: 16px !important;
  height: auto !important;
  min-height: 228px !important;
  max-height: none !important;
  overflow: visible !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 20px !important;
  padding: 40px 24px !important;
  transition: border-color 240ms var(--ease), background-color 240ms var(--ease) !important;
  animation: fadeIn 320ms var(--ease);
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: rgba(224, 58, 62, 0.55) !important;
  background: var(--surface-2) !important;
}
/* Wrapper <span> around the native Browse button -> place ABOVE instructions */
[data-testid="stFileUploaderDropzone"] > span {
  order: -1 !important;
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  margin: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
  order: 1 !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  margin: 0 !important;
  gap: 0 !important;
  width: 100% !important;
}
/* Hide Streamlit's default cloud icon wrapper */
[data-testid="stFileUploaderDropzoneInstructions"] > span {
  display: none !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
  gap: 6px !important;
  margin: 0 !important;
  text-align: center !important;
}
/* Primary line: "Drag and drop file here" */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
  font: 500 clamp(18px, 2.1vw, 22px)/1.15 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--cream) !important;
}
/* Secondary line: "Limit 200MB per file • JPG, PNG, JPEG, WEBP" (rendered as <span>, not <small>) */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child,
[data-testid="stFileUploaderDropzoneInstructions"] small {
  font: 500 10px/1.35 var(--micro) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.1em !important;
  color: var(--muted) !important;
}
/* Real clickable circular + button ONLY (never touch uploaded file delete/× button!) */
[data-testid="stFileUploaderDropzone"] > span > button,
[data-testid="stFileUploaderDropzone"] > button {
  position: relative !important;
  width: 72px !important;
  height: 72px !important;
  min-width: 72px !important;
  min-height: 72px !important;
  padding: 0 !important;
  margin: 0 !important;
  border-radius: 50% !important;
  background: var(--red-soft) !important;
  border: 1.5px solid var(--red) !important;
  color: var(--cream) !important;
  font-size: 0 !important;
  line-height: 0 !important;
  overflow: hidden !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  cursor: pointer !important;
  transition: transform 220ms var(--ease), background-color 220ms var(--ease), border-color 220ms var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"] > span > button > *,
[data-testid="stFileUploaderDropzone"] > button > * {
  display: none !important;
}
[data-testid="stFileUploaderDropzone"] > span > button::after,
[data-testid="stFileUploaderDropzone"] > button::after {
  content: '+';
  position: absolute !important;
  inset: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  font-size: 32px;
  font-weight: 300;
  line-height: 1;
  color: var(--cream);
  margin: 0 !important;
}
[data-testid="stFileUploaderDropzone"] > span > button:hover,
[data-testid="stFileUploaderDropzone"] > button:hover {
  background: var(--red) !important;
  border-color: var(--cream) !important;
  transform: scale(1.06) !important;
}
[data-testid="stFileUploaderDropzone"] > span > button:active,
[data-testid="stFileUploaderDropzone"] > button:active {
  transform: scale(0.96) !important;
}
/* Keep uploaded file remove/× buttons normal and never styled as + */
[data-testid="stFileUploaderFile"] button,
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderFileData"] button {
  width: auto !important;
  height: auto !important;
  min-width: 28px !important;
  min-height: 28px !important;
  padding: 4px !important;
  border-radius: 6px !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  font-size: 14px !important;
  line-height: 1 !important;
}
[data-testid="stFileUploaderFile"] button::after,
[data-testid="stFileUploaderDeleteBtn"] button::after,
[data-testid="stFileUploaderFileData"] button::after {
  content: none !important;
  display: none !important;
}
[data-testid="stFileUploaderFile"] button > *,
[data-testid="stFileUploaderDeleteBtn"] button > *,
[data-testid="stFileUploaderFileData"] button > * {
  display: inline-flex !important;
}

/* Segmented preview mode (Apple pill bar) */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: inline-flex !important;
  flex-direction: row !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9999px !important;
  padding: 3px !important;
  gap: 2px !important;
  margin-bottom: 14px !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label {
  background: transparent !important;
  border: none !important;
  border-radius: 9999px !important;
  padding: 7px 18px !important;
  margin: 0 !important;
  font: 500 11px/1 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--muted) !important;
  transition: background-color 180ms var(--ease), color 180ms var(--ease) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
  background: var(--red) !important;
  color: var(--cream) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child { display: none !important; }

/* Frames & Plates */
.plate-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: 6px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.plate-name { font: 500 11px/1 var(--serif); text-transform: uppercase; letter-spacing: 0.1em; color: var(--sand); }
.plate-spec { font: 500 9px/1 var(--micro); text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-variant-numeric: tabular-nums; }
[data-testid="stImage"] img { border-radius: 14px !important; border: 1px solid var(--border); }

/* Buttons (filled Crimson pill for PNG; subtle rounded outlines for rest) */
.stButton > button, .stDownloadButton > button {
  background: var(--surface) !important;
  border: 1px solid var(--border-hi) !important;
  border-radius: 9999px !important;
  color: var(--cream) !important;
  font: 500 12px/1 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  padding: 11px 22px !important;
  min-height: 40px !important;
  transition: background-color 200ms var(--ease), border-color 200ms var(--ease), transform 180ms var(--ease) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background: var(--surface-2) !important;
  border-color: var(--cream) !important;
  transform: translateY(-1px) !important;
}
.cta-primary .stDownloadButton > button {
  background: var(--red) !important;
  border: 1px solid var(--red) !important;
  color: #FFFFFF !important;
}
.cta-primary .stDownloadButton > button:hover {
  background: var(--red-deep) !important;
  border-color: var(--red-deep) !important;
}

/* KPI Strip */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  margin-top: 24px;
  overflow: hidden;
  animation: fadeIn 320ms var(--ease);
}
.kpi-cell {
  padding: 18px 16px;
  border-right: 1px solid var(--border);
  transition: background-color 180ms var(--ease);
}
.kpi-cell:last-child { border-right: none; }
.kpi-cell:hover { background: var(--surface-2); }
.kpi-label { font: 600 9px/1 var(--micro); letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 9px; }
.kpi-val { font: 500 clamp(24px, 2.5vw, 34px)/0.95 var(--serif); color: var(--cream); font-variant-numeric: tabular-nums; }
.kpi-val.red { color: var(--red); }
.kpi-val.sage { color: var(--sage); }
.kpi-val.sand { color: var(--sand); }
.kpi-unit { font: 500 9px/1 var(--micro); color: var(--muted); margin-left: 4px; text-transform: uppercase; }

/* Distribution & Confidence Panels */
.panel {
  margin-top: 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px 22px;
  animation: fadeIn 360ms var(--ease);
}
.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-bottom: 12px;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.panel-title { font: 500 12px/1 var(--serif); letter-spacing: 0.1em; text-transform: uppercase; color: var(--sand); }
.panel-meta { font: 600 9px/1 var(--micro); letter-spacing: 0.1em; text-transform: uppercase; color: var(--red); }
.bar-row {
  display: grid;
  grid-template-columns: minmax(90px, 155px) 1fr 78px;
  gap: 14px;
  align-items: center;
  padding: 7px 0;
  border-bottom: 1px solid rgba(247, 237, 230, 0.05);
}
.bar-row:last-child { border-bottom: none; }
.bar-name { font: 500 12px/1.2 var(--serif); text-transform: uppercase; color: var(--cream); letter-spacing: 0.04em; }
.bar-inst { color: var(--red); margin-left: 6px; font-size: 10px; }
.bar-track { height: 5px; background: rgba(247, 237, 230, 0.08); border-radius: 9999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 9999px; transition: width 360ms var(--ease); }
.bar-stat { font: 500 12px/1 var(--serif); color: var(--sand); text-align: right; font-variant-numeric: tabular-nums; }
.bar-stat em { font-style: normal; color: var(--muted); }

/* Video / Camera readouts */
.live-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 12px; }
.live-cell { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px; }
.live-k { font: 600 8px/1 var(--micro); text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); }
.live-v { font: 500 20px/1 var(--serif); color: var(--sage); margin-top: 6px; font-variant-numeric: tabular-nums; }
.live-row {
  display: flex;
  justify-content: space-between;
  padding: 6px 0;
  border-bottom: 1px solid rgba(247, 237, 230, 0.06);
  font: 500 12px/1 var(--serif);
  text-transform: uppercase;
}
.live-row:last-child { border-bottom: none; }
.live-row span:last-child { color: var(--sand); font-variant-numeric: tabular-nums; }
.prog-head { display: flex; justify-content: space-between; font: 600 9px/1 var(--micro); text-transform: uppercase; color: var(--sand); margin-bottom: 6px; }
.prog-track { height: 4px; background: rgba(247, 237, 230, 0.08); border-radius: 9999px; overflow: hidden; margin-bottom: 12px; }
.prog-fill { height: 100%; background: var(--red); border-radius: 9999px; transition: width 180ms linear; }

.export-label {
  font: 600 10px/1 var(--micro);
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: var(--muted);
  margin: 22px 0 10px;
}

/* Expander, Alerts & Chrome */
[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  margin-top: 16px !important;
}
[data-testid="stExpander"] summary {
  font: 500 12px/1 var(--serif) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  color: var(--sand) !important;
}
.stAlert {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  color: var(--cream) !important;
  font-family: var(--serif) !important;
}
@media (max-width: 1024px) {
  .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .kpi-cell { border-bottom: 1px solid var(--border); }
}
@media (max-width: 640px) {
  .main .block-container { padding: 14px 14px 40px !important; }
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .bar-row { grid-template-columns: minmax(72px, 110px) 1fr 64px; gap: 8px; }
  .stTabs [data-baseweb="tab-list"] { gap: 18px !important; }
  [data-testid="stFileUploaderDropzone"] > span > button,
  [data-testid="stFileUploaderDropzone"] > button { width: 68px !important; min-width: 68px !important; height: 68px !important; min-height: 68px !important; }
}
#MainMenu, footer, .stDeployButton,
[data-testid="stAppDeployButton"],
.viewerBadge_container__1QSob { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
    "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
]

MODES = {
    "all": {
        "title": "ALL OBJECTS",
        "desc": "80 COCO classes · count per class",
        "classes": None,
        "extra": "Count per class",
    },
    "traffic": {
        "title": "TRAFFIC",
        "desc": "Vehicles & signals · vehicle counts",
        "classes": [1, 2, 3, 5, 7, 9, 11],
        "extra": "Vehicle counts",
    },
    "people": {
        "title": "PEOPLE",
        "desc": "Pedestrians & crowds · people count",
        "classes": [0],
        "extra": "People count",
    },
    "plate": {
        "title": "NUMBER PLATE",
        "desc": "OCR plate text · state check",
        "classes": [1, 2, 3, 5, 7],
        "extra": "Plate text & state check",
    },
}

VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck", "bicycle"}

MODEL_CATALOG = {
    "YOLO26-N · Fast (Default)": "yolo26n",
    "YOLO26-S · Balanced": "yolo26s",
    "YOLO26-M · Higher Precision": "yolo26m",
    "YOLO26-L · Heavy (GPU)": "yolo26l",
    "YOLOv11-L · Baseline": "yolo11l",
    "YOLOv11-M · Baseline": "yolo11m",
}
if _HAS_RFDETR:
    MODEL_CATALOG["RF-DETR-Seg M · Transformer"] = "rfdetr-seg-m"
    MODEL_CATALOG["RF-DETR-Seg L · Transformer"] = "rfdetr-seg-l"

# BGR palette matching dark editorial + crimson accent
_PALETTE = [
    (62, 58, 224), (138, 175, 143), (176, 199, 223),
    (230, 237, 247), (132, 140, 154), (72, 92, 198),
]


def _color(idx: int):
    return _PALETTE[idx % len(_PALETTE)]


def _label(cls_id: int) -> str:
    return COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"cls_{cls_id}"


def enhance(bgr: np.ndarray) -> np.ndarray:
    """Adaptive CLAHE lift for dark/low-contrast frames.

    Uses median luminance (not RGB mean) so night scenes with bright headlights
    don't get misclassified, and skips already high-contrast frames to avoid noise amplification.
    """
    sample = bgr[::4, ::4]
    lab_s = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)
    l_s = lab_s[:, :, 0]
    med_l = float(np.median(l_s))
    std_l = float(np.std(l_s))
    if med_l > 140 or (med_l > 105 and std_l > 62):
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _iou(b1, b2) -> float:
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def wbf(boxes_list, scores_list, labels_list, iou_thr=0.55, score_mode="max"):
    """Weighted-coordinate box fusion across multiple inference scales.

    score_mode:
      - "max" (default): uses max(cs) so a weak second-scale confirmation never lowers a
        strong detection's confidence, and single-scale detections keep their original score.
      - "wbf": standard Solovyev et al. sum(cs) / n_models (penalizes single-scale detections;
        compare both on labeled data before switching).
    """
    n_models = max(1, len(boxes_list))
    all_b, all_s, all_l = [], [], []
    for bx, sc, lb in zip(boxes_list, scores_list, labels_list):
        for b, s, l in zip(bx, sc, lb):
            if s > 0.0001:
                all_b.append(b)
                all_s.append(s)
                all_l.append(l)
    if not all_b:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    all_b = np.array(all_b, float)
    all_s = np.array(all_s, float)
    all_l = np.array(all_l, int)
    order = np.argsort(-all_s)
    used = np.zeros(len(all_b), bool)
    fb, fs, fl = [], [], []
    for i in order:
        if used[i]:
            continue
        cb, cs = [all_b[i]], [all_s[i]]
        used[i] = True
        for j in order:
            if not used[j] and all_l[j] == all_l[i] and _iou(all_b[i], all_b[j]) >= iou_thr:
                cb.append(all_b[j])
                cs.append(all_s[j])
                used[j] = True
        w = np.array(cs)
        fb.append(np.average(cb, axis=0, weights=w / w.sum()))
        if score_mode == "wbf":
            fs.append(float(min(1.0, sum(cs) / float(n_models))))
        else:
            fs.append(float(max(cs)))
        fl.append(all_l[i])
    return np.array(fb), np.array(fs), np.array(fl, dtype=int)


def _single(model, img, conf, iou, max_det, sz=640, classes=None, augment=False):
    with torch.inference_mode():
        r = model(
            img,
            conf=conf,
            iou=iou,
            max_det=max_det,
            imgsz=sz,
            classes=classes,
            augment=augment,
            half=_USE_HALF,
            device=_DEVICE,
            verbose=False,
        )[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int), getattr(r, "speed", {})
    return (
        r.boxes.xyxy.cpu().numpy(),
        r.boxes.conf.cpu().numpy(),
        r.boxes.cls.cpu().numpy().astype(int),
        getattr(r, "speed", {}),
    )


def _draw_box(img, x1, y1, x2, y2, color, text):
    h, w = img.shape[:2]
    thick = max(2, int(round(min(h, w) / 420)))
    scale = max(0.46, min(0.68, min(h, w) / 1180))
    text = text.upper()
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    ly1 = max(0, y1 - th - 8)
    ly2 = ly1 + th + 8
    cv2.rectangle(img, (x1, ly1), (min(w, x1 + tw + 12), ly2), (4, 9, 16), -1)
    cv2.rectangle(img, (x1, ly1), (min(w, x1 + tw + 12), ly2), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + 6, ly2 - 4 - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (215, 237, 255), 1, cv2.LINE_AA)


def _hud(img, counts):
    if not counts:
        return
    lines = [f"{k.upper()}  {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])[:6]]
    bw = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0] for t in lines) + 20
    bh = len(lines) * 20 + 10
    ov = img.copy()
    cv2.rectangle(ov, (12, 12), (12 + bw, 12 + bh), (4, 9, 16), -1)
    cv2.addWeighted(ov, 0.78, img, 0.22, 0, img)
    cv2.rectangle(img, (12, 12), (12 + bw, 12 + bh), (46, 55, 64), 1, cv2.LINE_AA)
    for idx, t in enumerate(lines):
        cv2.putText(img, t, (22, 28 + idx * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 237, 255), 1, cv2.LINE_AA)


def _parse_class_thresholds(raw: str) -> dict[str, float]:
    """Parse JSON like {'person': 0.55, 'car': 0.45} or lines 'person: 0.55'."""
    out: dict[str, float] = {}
    text = (raw or "").strip()
    if not text:
        return out
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for k, v in data.items():
                out[str(k).strip().lower()] = max(0.05, min(0.99, float(v)))
            return out
    except Exception:
        pass
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                out[k.strip().lower()] = max(0.05, min(0.99, float(v.strip())))
            except ValueError:
                continue
    return out


def _run_rfdetr(img_bgr, model, eff_conf, class_thr, default_conf, max_det):
    """Unified inference path for optional RF-DETR-Seg models."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    h, w = img_bgr.shape[:2]
    ann = img_bgr.copy()
    sv_det = model.predict(pil_img, threshold=eff_conf)
    if sv_det is None or len(sv_det.xyxy) == 0:
        return ann, {}, []

    masks = getattr(sv_det, "mask", None)
    overlay = np.zeros_like(ann) if masks is not None else None
    mask_any = np.zeros((h, w), dtype=bool) if masks is not None else None

    dets, labels = [], []
    order = np.argsort(-sv_det.confidence)[:max_det]
    for draw_i, idx in enumerate(order):
        cls_id = int(sv_det.class_id[idx])
        score = float(sv_det.confidence[idx])
        lbl = _label(cls_id)
        if score < class_thr.get(lbl.lower(), default_conf):
            continue
        x1, y1, x2, y2 = map(int, sv_det.xyxy[idx])
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        col = _color(draw_i)
        if masks is not None and idx < len(masks):
            m = masks[idx].astype(bool)
            if m.shape[:2] != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            overlay[m] = col
            mask_any |= m
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ann, cnts, -1, col, 2, cv2.LINE_AA)
        _draw_box(ann, x1, y1, x2, y2, col, f"#{draw_i + 1} {lbl} {score * 100:.0f}%")
        labels.append(lbl)
        dets.append({"label": lbl, "confidence": score, "bbox": (x1, y1, x2, y2), "instance": draw_i + 1})

    if overlay is not None and mask_any.any():
        blended = cv2.addWeighted(ann, 0.60, overlay, 0.40, 0)
        ann[mask_any] = blended[mask_any]
    counts = dict(Counter(labels))
    _hud(ann, counts)
    return ann, counts, dets


def run_inference(
    img_bgr,
    model,
    conf=0.35,
    iou=0.50,
    segmentation=False,
    max_det=200,
    use_multiscale=True,
    class_thresholds: dict[str, float] | None = None,
    imgsz: int = 640,
    retina_masks: bool = True,
    use_tta: bool = False,
    classes: list[int] | None = None,
    mask_alpha: float = 0.42,
):
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2BGR)
    img_bgr = enhance(img_bgr)
    class_thr = class_thresholds or {}
    eff_conf = min([conf, *class_thr.values()]) if class_thr else conf

    # Optional RF-DETR-Seg backend
    if not isinstance(model, YOLO):
        return _run_rfdetr(img_bgr, model, eff_conf, class_thr, conf, max_det)

    h, w = img_bgr.shape[:2]
    ann = img_bgr.copy()
    dets, labels = [], []

    if segmentation:
        seg_sz = max(imgsz, 960) if use_multiscale else imgsz
        with torch.inference_mode():
            r = model(
                img_bgr,
                conf=eff_conf,
                iou=iou,
                max_det=max_det,
                imgsz=seg_sz,
                classes=classes,
                retina_masks=retina_masks,
                augment=use_tta,
                half=_USE_HALF,
                device=_DEVICE,
                verbose=False,
            )[0]
        if r.boxes is None or len(r.boxes) == 0:
            return ann, {}, []
        kept = []
        for i, box in enumerate(r.boxes):
            cf, cls = float(box.conf[0]), int(box.cls[0])
            lbl = _label(cls)
            if cf >= class_thr.get(lbl.lower(), conf):
                kept.append((i, box, cf, lbl))
        if not kept:
            return ann, {}, []
        if r.masks is not None:
            overlay = np.zeros_like(ann)
            mask_any = np.zeros((h, w), dtype=bool)
            for out_i, (orig_i, _, _, _) in enumerate(kept):
                if orig_i >= len(r.masks.data):
                    continue
                col = _color(out_i)
                m_raw = r.masks.data[orig_i].cpu().numpy()
                if m_raw.shape[:2] != (h, w):
                    m_raw = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_LINEAR)
                m = m_raw > 0.45
                overlay[m] = col
                mask_any |= m
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(ann, cnts, -1, col, 2, cv2.LINE_AA)
            blended = cv2.addWeighted(ann, 1.0 - mask_alpha, overlay, mask_alpha, 0)
            ann[mask_any] = blended[mask_any]
        for out_i, (_, box, cf, lbl) in enumerate(kept):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            _draw_box(ann, x1, y1, x2, y2, _color(out_i), f"#{out_i + 1} {lbl} {cf * 100:.0f}%")
            labels.append(lbl)
            dets.append({"label": lbl, "confidence": cf, "bbox": (x1, y1, x2, y2), "instance": out_i + 1})
    else:
        if use_multiscale:
            hi_sz = max(imgsz, 1280)
            b1, s1, l1, _ = _single(model, img_bgr, eff_conf, iou, max_det, imgsz, classes=classes, augment=use_tta)
            b2, s2, l2, _ = _single(model, img_bgr, eff_conf, iou, max_det, hi_sz, classes=classes, augment=False)
            fb, fs, fl = wbf([b1, b2], [s1, s2], [l1, l2])
        else:
            fb, fs, fl, _ = _single(model, img_bgr, eff_conf, iou, max_det, imgsz, classes=classes, augment=use_tta)
        for box, score, cls_id in zip(fb, fs, fl):
            lbl = _label(int(cls_id))
            if float(score) < class_thr.get(lbl.lower(), conf):
                continue
            x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            _draw_box(ann, x1, y1, x2, y2, _color(int(cls_id)), f"{lbl} {score * 100:.0f}%")
            labels.append(lbl)
            dets.append({"label": lbl, "confidence": float(score), "bbox": (x1, y1, x2, y2)})

    counts = dict(Counter(labels))
    _hud(ann, counts)
    return ann, counts, dets


@st.cache_resource(max_entries=1, show_spinner="LOADING MODEL…")
def load_model(weights_path: str):
    try:
        if weights_path == "rfdetr-seg-m":
            from rfdetr import RFDETRSegMedium
            return RFDETRSegMedium()
        if weights_path == "rfdetr-seg-l":
            from rfdetr import RFDETRSegLarge
            return RFDETRSegLarge()
        return YOLO(weights_path)
    except Exception as e:
        st.error(f"Could not load {weights_path}: {e}")
        st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# UI SECTIONS
# ══════════════════════════════════════════════════════════════════════════════
def render_controls_header():
    """Primary two-control UI: Task switch (Detect / Segment) + 4 clickable Mode cards."""
    if "app_mode" not in st.session_state:
        st.session_state.app_mode = "all"
    if "app_task" not in st.session_state:
        st.session_state.app_task = "DETECT"

    mode = st.session_state.app_mode
    is_plate = mode == "plate"

    # Control 1: Task switch (disabled in Number Plate mode — uses Show Vehicle Masks checkbox)
    c_task, c_extra = st.columns([2.2, 2.8], gap="medium")
    with c_task:
        st.markdown('<div class="sb-sec" style="margin-top:0">1 · TASK</div>', unsafe_allow_html=True)
        task = st.radio(
            "TASK",
            ["DETECT", "SEGMENT"],
            index=0 if st.session_state.app_task == "DETECT" else 1,
            horizontal=True,
            disabled=is_plate,
            label_visibility="collapsed",
            key="task_switch",
        )
        if not is_plate:
            st.session_state.app_task = task
    with c_extra:
        st.markdown('<div class="sb-sec" style="margin-top:0">MODE OPTIONS</div>', unsafe_allow_html=True)
        if is_plate:
            show_veh_masks = st.checkbox("SHOW VEHICLE MASKS (YOLO26N-SEG)", value=False, key="plate_veh_masks")
        else:
            show_veh_masks = False
            st.caption("Number Plate mode uses vehicle masks only; switch to Number Plate card for OCR plate reading.")

    # Control 2: 4 clickable Mode cards
    st.markdown('<div class="sb-sec" style="margin-top:10px">2 · WHAT TO LOOK FOR</div>', unsafe_allow_html=True)
    cols = st.columns(4, gap="small")
    for col, (m_key, info) in zip(cols, MODES.items()):
        active = mode == m_key
        with col:
            if st.button(
                f"{'● ' if active else ''}{info['title']}",
                key=f"mode_btn_{m_key}",
                type="primary" if active else "secondary",
                use_container_width=True,
                help=info["desc"],
            ):
                st.session_state.app_mode = m_key
                st.rerun()
            st.markdown(
                f'<div style="font:500 10px/1.35 var(--micro);color:{"var(--sand)" if active else "var(--muted)"};'
                f'text-align:center;margin-top:2px;margin-bottom:8px">{info["extra"]}</div>',
                unsafe_allow_html=True,
            )

    return st.session_state.app_mode, (st.session_state.app_task == "SEGMENT"), show_veh_masks


def render_sidebar(mode: str, seg_on: bool, show_veh_masks: bool):
    is_plate = mode == "plate"
    effective_seg = show_veh_masks if is_plate else seg_on
    with st.sidebar:
        st.markdown(
            '<div class="sb-brand"><div class="sb-brand-name">VISION</div>'
            '<div class="sb-brand-tag">DETECT · SEGMENT · ANPR</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sb-sec">MODEL</div>', unsafe_allow_html=True)
        model_label = st.selectbox("MODEL", list(MODEL_CATALOG), index=0, label_visibility="collapsed")
        base = MODEL_CATALOG[model_label]
        is_rfdetr = base.startswith("rfdetr-")
        # Force yolo26n-seg.pt when Segment is selected on default fast model
        active_file = base if is_rfdetr else (f"{base}-seg.pt" if effective_seg else f"{base}.pt")

        st.markdown('<div class="sb-sec">INFERENCE</div>', unsafe_allow_html=True)
        imgsz = st.select_slider("RESOLUTION (IMGSZ)", options=[320, 480, 640, 960, 1280], value=640)
        multi_on = False if (is_rfdetr or is_plate) else st.checkbox("MULTI-SCALE (WBF)", value=False, disabled=is_plate)
        retina_on = False if is_rfdetr else st.checkbox("RETINA MASKS (FULL-RES)", value=True, disabled=not effective_seg)
        tta_on = False if is_rfdetr else st.checkbox("TTA (LOW-LIGHT)", value=False)

        st.markdown('<div class="sb-sec">THRESHOLDS</div>', unsafe_allow_html=True)
        conf = st.slider("CONFIDENCE", 0.10, 0.90, 0.35, 0.05)
        iou = st.slider("IOU THRESHOLD", 0.10, 0.90, 0.50, 0.05)
        maxd = st.slider("MAX DETECTIONS", 10, 500, 200, 10)
        with st.expander("PER-CLASS OVERRIDES", expanded=False):
            st.caption("JSON or `class: 0.55` lines (from `evaluate.py`).")
            raw_thr = st.text_area("Overrides", value="", height=76, placeholder="person: 0.55\ncar: 0.45", label_visibility="collapsed", disabled=is_plate)
        class_thr = {} if is_plate else _parse_class_thresholds(raw_thr)
        note = "* RF-DETR-SEG · LOCAL/GPU" if is_rfdetr else f"* {_DEVICE.upper()}{' · FP16' if _USE_HALF else ''} · LAZY 1-MODEL CACHE"
        st.markdown(f'<div class="sb-foot">{note}<br>* LOCAL-ONLY · IN-MEMORY</div>', unsafe_allow_html=True)
    return {
        "mode": mode,
        "seg": effective_seg,
        "show_veh_masks": show_veh_masks,
        "conf": conf,
        "iou": iou,
        "maxd": maxd,
        "active_file": active_file,
        "multi_on": multi_on,
        "base": base,
        "class_thr": class_thr,
        "imgsz": imgsz,
        "retina_masks": retina_on,
        "use_tta": tta_on,
        "classes": MODES[mode]["classes"],
    }


def render_results(dets, counts, ms, mode: str = "all"):
    if not dets:
        st.warning("NO DETECTIONS FOUND. TRY LOWERING CONFIDENCE.")
        return

    total = len(dets)
    confs = np.array([d["confidence"] for d in dets], dtype=float) * 100.0
    avg_conf = float(np.mean(confs))
    med_conf = float(np.median(confs))
    min_conf = float(np.min(confs))
    max_conf = float(np.max(confs))
    time_str = f"{ms / 1000:.2f}S" if ms >= 1000 else f"{ms:.0f}MS"
    fps = 1000.0 / ms if ms > 0 else 0.0
    fps_str = f"{fps:.1f}" if fps >= 1 else f"{fps:.2f}"

    if mode == "traffic":
        veh_total = sum(v for k, v in counts.items() if k in VEHICLE_LABELS)
        lead_label, lead_val = "VEHICLES", veh_total
    elif mode == "people":
        lead_label, lead_val = "PEOPLE COUNT", counts.get("person", 0)
    else:
        lead_label, lead_val = "DETECTIONS", total

    st.markdown(
        f'<div class="kpi-strip">'
        f'<div class="kpi-cell"><div class="kpi-label">{lead_label}</div><div class="kpi-val red">{lead_val}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">CLASSES</div><div class="kpi-val">{len(counts)}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">MEAN CONF.</div><div class="kpi-val sage">{avg_conf:.1f}<span class="kpi-unit">%</span></div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">INFERENCE</div><div class="kpi-val sand">{time_str}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">THROUGHPUT</div><div class="kpi-val sage">{fps_str}<span class="kpi-unit">FPS</span></div></div>'
        f'</div>'
        f'<div style="font:500 10px/1.4 var(--micro);color:var(--muted);margin-top:8px;letter-spacing:0.06em;text-transform:uppercase">'
        f'CONFIDENCE SPREAD · MIN {min_conf:.1f}% · MEDIAN {med_conf:.1f}% · MAX {max_conf:.1f}%'
        f'</div>',
        unsafe_allow_html=True,
    )

    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    rows = "".join(
        f'<div class="bar-row">'
        f'<div class="bar-name">{obj}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{cnt / total * 100:.1f}%;background:var(--red)"></div></div>'
        f'<div class="bar-stat">{cnt} <em>· {cnt / total * 100:.0f}%</em></div>'
        f'</div>'
        for obj, cnt in sorted_counts
    )
    st.markdown(
        f'<div class="panel"><div class="panel-head">'
        f'<span class="panel-title">CLASS DISTRIBUTION</span>'
        f'<span class="panel-meta">* {len(sorted_counts)} UNIQUE · {total} TOTAL</span>'
        f'</div>{rows}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("PER-DETECTION CONFIDENCE", expanded=False):
        conf_rows = []
        for d in sorted(dets, key=lambda x: -x["confidence"]):
            pct = d["confidence"] * 100
            col = "var(--sage)" if pct >= 70 else "var(--sand)" if pct >= 50 else "var(--red)"
            inst = f'<span class="bar-inst">#{d["instance"]}</span>' if "instance" in d else ""
            conf_rows.append(
                f'<div class="bar-row">'
                f'<div class="bar-name">{d["label"]}{inst}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{col}"></div></div>'
                f'<div class="bar-stat" style="color:{col}">{pct:.1f}%</div>'
                f'</div>'
            )
        st.markdown("".join(conf_rows), unsafe_allow_html=True)


def render_exports(file_name: str, ann_rgb: np.ndarray, dets: list, counts: dict, ms: float):
    if not dets:
        return
    stem = os.path.splitext(file_name)[0]
    png_buf = io.BytesIO()
    Image.fromarray(ann_rgb).save(png_buf, format="PNG")
    payload = json.dumps(
        {"image": file_name, "inference_ms": round(ms, 1), "fps": round(1000.0 / ms, 2) if ms > 0 else 0.0,
         "total_detections": len(dets), "counts": counts, "detections": dets},
        indent=2,
    )
    csv_buf = io.StringIO()
    w = csv.writer(csv_buf)
    w.writerow(["label", "confidence", "x1", "y1", "x2", "y2", "instance"])
    for d in dets:
        w.writerow([d["label"], round(d["confidence"], 4), *d["bbox"], d.get("instance", "")])

    st.markdown('<div class="export-label">EXPORTS</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown('<div class="cta-primary">', unsafe_allow_html=True)
        st.download_button("DOWNLOAD PNG", png_buf.getvalue(), file_name=f"{stem}_annotated.png", mime="image/png", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.download_button("EXPORT JSON", payload, file_name=f"{stem}_detections.json", mime="application/json", use_container_width=True)
    with c3:
        st.download_button("EXPORT CSV", csv_buf.getvalue(), file_name=f"{stem}_detections.csv", mime="text/csv", use_container_width=True)


def tab_image(cfg):
    up = st.file_uploader("IMAGE · JPG, PNG, JPEG, WEBP", type=["jpg", "png", "jpeg", "webp"], key="img_up")
    if up is None:
        return

    model = load_model(cfg["active_file"])
    pil = Image.open(up).convert("RGB")
    w, h = pil.size
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    with st.status("RUNNING INFERENCE…", expanded=False) as status:
        t0 = time.perf_counter()
        ann, counts, dets = run_inference(
            bgr,
            model,
            conf=cfg["conf"],
            iou=cfg["iou"],
            segmentation=cfg["seg"],
            max_det=cfg["maxd"],
            use_multiscale=cfg["multi_on"],
            class_thresholds=cfg["class_thr"],
            imgsz=cfg["imgsz"],
            retina_masks=cfg["retina_masks"],
            use_tta=cfg["use_tta"],
            classes=cfg["classes"],
        )
        ms = (time.perf_counter() - t0) * 1000
        status.update(label=f"DONE · {len(dets)} DETECTIONS · {ms / 1000:.2f}S", state="complete")

    ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
    view = st.radio("VIEW", ["ANNOTATED", "SIDE BY SIDE"], horizontal=True, label_visibility="collapsed", key="img_view")
    if view == "ANNOTATED":
        st.markdown(f'<div class="plate-bar"><span class="plate-name">ANNOTATED</span><span class="plate-spec">{w} × {h} PX · {cfg["active_file"]} · IMGSZ {cfg["imgsz"]}</span></div>', unsafe_allow_html=True)
        st.image(ann_rgb, use_container_width=True)
    else:
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.markdown(f'<div class="plate-bar"><span class="plate-name">ORIGINAL</span><span class="plate-spec">{w} × {h}</span></div>', unsafe_allow_html=True)
            st.image(pil, use_container_width=True)
        with col2:
            st.markdown(f'<div class="plate-bar"><span class="plate-name">DETECTED</span><span class="plate-spec">{len(dets)} OBJECTS</span></div>', unsafe_allow_html=True)
            st.image(ann_rgb, use_container_width=True)

    render_results(dets, counts, ms, mode=cfg["mode"])
    render_exports(up.name, ann_rgb, dets, counts, ms)


def tab_anpr(cfg):
    """Confidential Traffic Enforcement — Automatic Number Plate Recognition (ANPR)."""
    ocr_ready = has_ocr()
    st.markdown(
        '<div class="panel" style="margin-top:0;margin-bottom:16px;padding:16px 20px">'
        '<div class="panel-head" style="margin-bottom:6px;padding-bottom:8px">'
        '<span class="panel-title">TRAFFIC ENFORCEMENT · ANPR ENGINE</span>'
        f'<span class="panel-meta">{"OCR READY · ONNXRUNTIME" if ocr_ready else "OCR PACKAGE MISSING"}</span>'
        '</div>'
        '<div style="font:400 12px/1.5 -apple-system,Arial,sans-serif;color:#9A8C84">'
        'CONFIDENTIAL MODE: 100% local in-memory inference · zero external API calls · SHA-256 tamper-evident audit digest · optional plate redaction.'
        '</div></div>',
        unsafe_allow_html=True,
    )

    c_opt1, c_opt2, c_opt3 = st.columns([1.2, 1.2, 2.2], gap="medium")
    with c_opt1:
        redact_on = st.checkbox("REDACT PLATES", value=False, key="anpr_redact")
    with c_opt2:
        redact_mode = st.selectbox("REDACTION STYLE", ["blur", "solid"], index=0, disabled=not redact_on, key="anpr_rmode")
    with c_opt3:
        plate_weights = st.text_input(
            "CUSTOM PLATE MODEL (.PT / .ONNX, OPTIONAL)",
            value=os.getenv("PLATE_MODEL_PATH", ""),
            placeholder="/path/to/license_plate_best.pt",
            key="anpr_weights",
        )

    up = st.file_uploader("TRAFFIC IMAGE · JPG, PNG, JPEG, WEBP", type=["jpg", "png", "jpeg", "webp"], key="anpr_up")
    if up is None:
        return

    raw_bytes = up.getvalue()
    sha256_hash = compute_sha256(raw_bytes)
    ts_utc = utc_timestamp()
    pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = pil.size
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    model = load_model(cfg["active_file"])
    with st.status("SCANNING VEHICLES & NUMBER PLATES…", expanded=False) as status:
        t0 = time.perf_counter()
        ann, plates, vehicles, telem = detect_number_plates(
            bgr,
            vehicle_model=model,
            conf=min(cfg["conf"], 0.35),
            iou=cfg["iou"],
            imgsz=max(cfg["imgsz"], 640),
            redact=redact_on,
            redact_mode=redact_mode,
            plate_weights_path=plate_weights or None,
            use_tta=cfg["use_tta"],
            device=_DEVICE,
            half=_USE_HALF,
            show_vehicle_masks=cfg["show_veh_masks"],
            retina_masks=cfg["retina_masks"],
        )
        ms = (time.perf_counter() - t0) * 1000
        status.update(label=f"DONE · {telem['vehicles_found']} VEHICLES · {telem['plates_read']} PLATES READ · {ms / 1000:.2f}S", state="complete")

    for err in telem.get("errors", []):
        st.warning(f"ANPR DIAGNOSTIC: {err}")

    ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
    st.markdown(
        f'<div class="plate-bar"><span class="plate-name">ANPR EVIDENCE FRAME</span>'
        f'<span class="plate-spec">{w} × {h} PX · {telem["detector"]} · SHA-256 {sha256_hash[:12]}…</span></div>',
        unsafe_allow_html=True,
    )
    st.image(ann_rgb, use_container_width=True)

    time_str = f"{ms / 1000:.2f}S" if ms >= 1000 else f"{ms:.0f}MS"
    st.markdown(
        f'<div class="kpi-strip">'
        f'<div class="kpi-cell"><div class="kpi-label">VEHICLES</div><div class="kpi-val">{telem["vehicles_found"]}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">PLATES FOUND</div><div class="kpi-val red">{telem["plates_localized"]}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">PLATES READ</div><div class="kpi-val sage">{telem["plates_read"]}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">VERIFIED FMT</div><div class="kpi-val sage">{telem["verified_plates"]}</div></div>'
        f'<div class="kpi-cell"><div class="kpi-label">LATENCY</div><div class="kpi-val sand">{time_str}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not plates:
        st.warning("NO NUMBER PLATES LOCALIZED. TRY A HIGHER RESOLUTION (960 / 1280), A CLOSER TRAFFIC SHOT, OR PLUG IN A DEDICATED PLATE `.PT` MODEL.")
        return

    if not telem["ocr_available"]:
        st.info("Plate regions were localized, but `rapidocr-onnxruntime` is not installed in this environment so OCR text decoding was skipped.")

    st.markdown('<div class="export-label">EXTRACTED PLATE CROPS &amp; DECODING</div>', unsafe_allow_html=True)
    for idx, p in enumerate(plates, start=1):
        c1, c2, c3 = st.columns([1.2, 1.2, 2.6], gap="medium")
        with c1:
            st.image(p["crop_rgb"], caption=f"RAW #{idx}", use_container_width=True)
        with c2:
            st.image(p["enh_rgb"], caption=f"ENHANCED #{idx}", use_container_width=True)
        with c3:
            display_txt = "REDACTED" if redact_on else (p["text"] or "UNREADABLE")
            verified = bool(p.get("state_verified"))
            badge_col = "var(--sage)" if verified else "var(--sand)"
            ver_txt = "STATE VERIFIED" if verified else "UNVERIFIED PREFIX"
            pct = p["ocr_conf"] * 100
            st.markdown(
                f'<div class="panel" style="margin-top:0;padding:16px">'
                f'<div class="panel-head"><span class="panel-title">{display_txt}</span>'
                f'<span class="panel-meta" style="color:{badge_col}">{p["format"]} · {ver_txt} · {p["vehicle_class"].upper()}</span></div>'
                f'<div class="live-row"><span>OCR CONFIDENCE</span><span>{pct:.1f}%</span></div>'
                f'<div class="live-row"><span>DETECTOR SOURCE</span><span>{p.get("source", "HYBRID")} · {p["det_conf"] * 100:.1f}%</span></div>'
                f'<div class="live-row"><span>BOUNDING BOX</span><span>{p["bbox"]}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Tamper-evident Audit Exports
    stem = os.path.splitext(up.name)[0]
    png_buf = io.BytesIO()
    Image.fromarray(ann_rgb).save(png_buf, format="PNG")
    audit_records = [
        {
            "timestamp_utc": ts_utc,
            "evidence_sha256": sha256_hash,
            "plate_text": "REDACTED" if redact_on else p["text"],
            "format": p["format"],
            "state_verified": bool(p.get("state_verified")),
            "source": p.get("source", "HYBRID"),
            "ocr_confidence": p["ocr_conf"],
            "detector_confidence": p["det_conf"],
            "vehicle_class": p["vehicle_class"],
            "bbox": p["bbox"],
        }
        for p in plates
    ]
    audit_json = json.dumps(
        {
            "classification": "CONFIDENTIAL-TRAFFIC-AUDIT",
            "timestamp_utc": ts_utc,
            "image": up.name,
            "evidence_sha256": sha256_hash,
            "detector": telem["detector"],
            "redacted": redact_on,
            "latency_ms": round(ms, 1),
            "vehicles_count": len(vehicles),
            "plates": audit_records,
        },
        indent=2,
    )
    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf)
    cw.writerow(["timestamp_utc", "evidence_sha256", "plate_text", "format", "state_verified", "source", "ocr_confidence", "detector_confidence", "vehicle_class", "x1", "y1", "x2", "y2"])
    for rec in audit_records:
        cw.writerow([
            rec["timestamp_utc"],
            rec["evidence_sha256"],
            rec["plate_text"],
            rec["format"],
            rec["state_verified"],
            rec["source"],
            rec["ocr_confidence"],
            rec["detector_confidence"],
            rec["vehicle_class"],
            *rec["bbox"],
        ])

    st.markdown('<div class="export-label">CONFIDENTIAL AUDIT EXPORTS</div>', unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3, gap="medium")
    with e1:
        st.markdown('<div class="cta-primary">', unsafe_allow_html=True)
        st.download_button("DOWNLOAD ANPR PNG", png_buf.getvalue(), file_name=f"{stem}_anpr.png", mime="image/png", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with e2:
        st.download_button("EXPORT AUDIT JSON", audit_json, file_name=f"{stem}_anpr_audit.json", mime="application/json", use_container_width=True)
    with e3:
        st.download_button("EXPORT AUDIT CSV", csv_buf.getvalue(), file_name=f"{stem}_anpr_audit.csv", mime="text/csv", use_container_width=True)


def tab_video(cfg):
    up = st.file_uploader("VIDEO · MP4, AVI, MOV", type=["mp4", "avi", "mov"], key="vid_up")
    if up is None:
        return

    model = load_model(cfg["active_file"])

    c1, c2 = st.columns([3, 1])
    with c1:
        skip = st.slider("FRAME STRIDE", 1, 8, 2, 1)
    with c2:
        st.markdown('<div style="height:22px"></div>', unsafe_allow_html=True)
        stop_btn = st.button("STOP", key="vstop", use_container_width=True)

    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1] or ".mp4", delete=False) as tmp:
        tmp.write(up.read())
        path = tmp.name

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vcol, scol = st.columns([3, 1], gap="medium")
    with vcol:
        fslot = st.empty()
    with scol:
        prog_slot, kpi_slot, stat_slot = st.empty(), st.empty(), st.empty()

    fidx = processed = 0
    cumul = defaultdict(int)
    t_start = time.perf_counter()
    try:
        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break
            fidx += 1
            if fidx % skip != 0:
                continue
            tf0 = time.perf_counter()
            ann, cnts, _ = run_inference(
                frame,
                model,
                conf=cfg["conf"],
                iou=cfg["iou"],
                segmentation=cfg["seg"],
                max_det=cfg["maxd"],
                use_multiscale=cfg["multi_on"],
                class_thresholds=cfg["class_thr"],
                imgsz=cfg["imgsz"],
                retina_masks=cfg["retina_masks"],
                use_tta=cfg["use_tta"],
                classes=cfg["classes"],
            )
            f_ms = (time.perf_counter() - tf0) * 1000
            processed += 1
            fps = processed / max(time.perf_counter() - t_start, 1e-6)
            for k, v in cnts.items():
                cumul[k] += v
            fslot.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
            if total > 0:
                pct = min(fidx / total, 1.0) * 100
                prog_slot.markdown(f'<div class="prog-head"><span>PROGRESS</span><span>{fidx}/{total} ({pct:.0f}%)</span></div><div class="prog-track"><div class="prog-fill" style="width:{pct:.1f}%"></div></div>', unsafe_allow_html=True)
            kpi_slot.markdown(f'<div class="live-grid"><div class="live-cell"><div class="live-k">FPS</div><div class="live-v">{fps:.1f}</div></div><div class="live-cell"><div class="live-k">FRAME</div><div class="live-v">{f_ms:.0f}MS</div></div></div>', unsafe_allow_html=True)
            rows = "".join(f'<div class="live-row"><span>{o}</span><span>{c}</span></div>' for o, c in sorted(cumul.items(), key=lambda x: -x[1])[:12])
            stat_slot.markdown(f'<div class="panel" style="margin-top:0;padding:14px"><div class="panel-head"><span class="panel-title">COUNTS</span><span class="panel-meta">{sum(cumul.values())}</span></div>{rows}</div>', unsafe_allow_html=True)
    finally:
        cap.release()
        if os.path.exists(path):
            os.unlink(path)
    st.success(f"DONE — {processed} FRAMES IN {time.perf_counter() - t_start:.1f}S.")


def tab_webcam(model, seg, conf, iou, maxd, multi_on, class_thr=None):
    """Live camera stream with explicit Start/Stop permission control (runs in browser on cloud)."""
    import streamlit.components.v1 as components

    if "live_cam_on" not in st.session_state:
        st.session_state.live_cam_on = False

    b1, b2, _ = st.columns([2.4, 1.2, 3.4])
    with b1:
        if st.button("START LIVE CAMERA", type="primary", use_container_width=True, key="live_start"):
            st.session_state.live_cam_on = True
            st.rerun()
    with b2:
        if st.button("STOP", use_container_width=True, key="live_stop", disabled=not st.session_state.live_cam_on):
            st.session_state.live_cam_on = False
            st.rerun()

    if st.session_state.live_cam_on:
        conf_js = f"{conf:.2f}"
        maxd_js = int(maxd)
        components.html(
            f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0C0908;
    color: #F7EDE6;
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Text', Arial, sans-serif;
    padding: 4px;
  }}
  .wrap {{
    display: grid;
    grid-template-columns: minmax(0, 3fr) minmax(190px, 1fr);
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 720px) {{
    .wrap {{ grid-template-columns: 1fr; }}
  }}
  .stage {{
    position: relative;
    width: 100%;
    background: #1B1413;
    border: 1px solid rgba(247, 237, 230, 0.12);
    border-radius: 14px;
    overflow: hidden;
    aspect-ratio: 16 / 9;
  }}
  video, canvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }}
  .status {{
    position: absolute;
    top: 12px;
    left: 12px;
    background: rgba(12, 9, 8, 0.78);
    border: 1px solid rgba(224, 58, 62, 0.45);
    color: #F7EDE6;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 5px 10px;
    border-radius: 999px;
    z-index: 3;
  }}
  .panel {{
    background: #1B1413;
    border: 1px solid rgba(247, 237, 230, 0.10);
    border-radius: 14px;
    padding: 14px;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .kpi {{
    background: #120E0D;
    border: 1px solid rgba(247, 237, 230, 0.08);
    border-radius: 10px;
    padding: 8px 10px;
  }}
  .kpi-l {{ font-size: 9px; letter-spacing: 0.1em; color: #9A8C84; text-transform: uppercase; }}
  .kpi-v {{ font-size: 20px; font-weight: 600; color: #E03A3E; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .kpi-v.sage {{ color: #8FAF8A; }}
  .h {{
    font-size: 10px;
    letter-spacing: 0.12em;
    color: #DFC7B0;
    text-transform: uppercase;
    padding-bottom: 6px;
    margin-bottom: 6px;
    border-bottom: 1px solid rgba(247, 237, 230, 0.10);
  }}
  .row {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    padding: 4px 0;
    border-bottom: 1px solid rgba(247, 237, 230, 0.05);
    text-transform: uppercase;
  }}
  .row:last-child {{ border-bottom: none; }}
  .row span:last-child {{ color: #DFC7B0; font-variant-numeric: tabular-nums; }}
  .err {{
    padding: 20px;
    color: #E03A3E;
    font-size: 13px;
    line-height: 1.5;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="stage" id="stage">
      <div class="status" id="status">Requesting camera permission…</div>
      <video id="vid" autoplay playsinline muted></video>
      <canvas id="cv"></canvas>
    </div>
    <div class="panel">
      <div class="kpis">
        <div class="kpi"><div class="kpi-l">FPS</div><div class="kpi-v sage" id="fps">0.0</div></div>
        <div class="kpi"><div class="kpi-l">OBJECTS</div><div class="kpi-v" id="cnt">0</div></div>
      </div>
      <div class="h">Live counts</div>
      <div id="list"><div class="row"><span>Waiting…</span><span>—</span></div></div>
    </div>
  </div>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js"></script>
  <script>
    const MIN_SCORE = {conf_js};
    const MAX_DET = {maxd_js};
    const video = document.getElementById('vid');
    const canvas = document.getElementById('cv');
    const ctx = canvas.getContext('2d');
    const statusEl = document.getElementById('status');
    const fpsEl = document.getElementById('fps');
    const cntEl = document.getElementById('cnt');
    const listEl = document.getElementById('list');
    let stream = null;
    let model = null;
    let running = true;
    let frames = 0;
    let lastT = performance.now();

    function stopAll() {{
      running = false;
      if (stream) {{
        stream.getTracks().forEach(t => t.stop());
        stream = null;
      }}
    }}
    window.addEventListener('beforeunload', stopAll);
    window.addEventListener('pagehide', stopAll);

    async function loop() {{
      if (!running || !model || video.readyState < 2) {{
        if (running) requestAnimationFrame(loop);
        return;
      }}
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {{
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }}
      const preds = await model.detect(video, MAX_DET, MIN_SCORE);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const counts = {{}};
      preds.forEach(p => {{
        const [x, y, w, h] = p.bbox;
        const lbl = `${{p.class.toUpperCase()}} ${{Math.round(p.score * 100)}}%`;
        counts[p.class] = (counts[p.class] || 0) + 1;
        ctx.strokeStyle = '#E03A3E';
        ctx.lineWidth = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 280));
        ctx.strokeRect(x, y, w, h);
        ctx.font = '600 13px -apple-system, BlinkMacSystemFont, Arial, sans-serif';
        const tw = ctx.measureText(lbl).width + 12;
        const ly = Math.max(0, y - 22);
        ctx.fillStyle = 'rgba(12, 9, 8, 0.85)';
        ctx.fillRect(x, ly, tw, 22);
        ctx.strokeStyle = '#E03A3E';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, ly, tw, 22);
        ctx.fillStyle = '#F7EDE6';
        ctx.fillText(lbl, x + 6, ly + 15);
      }});
      cntEl.textContent = preds.length;
      const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
      listEl.innerHTML = entries.length
        ? entries.map(([k, v]) => `<div class="row"><span>${{k}}</span><span>${{v}}</span></div>`).join('')
        : '<div class="row"><span>No objects</span><span>0</span></div>';
      frames++;
      const now = performance.now();
      if (now - lastT >= 750) {{
        fpsEl.textContent = ((frames * 1000) / (now - lastT)).toFixed(1);
        frames = 0;
        lastT = now;
      }}
      if (running) requestAnimationFrame(loop);
    }}

    (async () => {{
      try {{
        stream = await navigator.mediaDevices.getUserMedia({{
          video: {{ facingMode: 'environment', width: {{ ideal: 1280 }}, height: {{ ideal: 720 }} }},
          audio: false,
        }});
        video.srcObject = stream;
        statusEl.textContent = 'Loading detector…';
        model = await cocoSsd.load({{ base: 'lite_mobilenet_v2' }});
        statusEl.textContent = 'LIVE · 80 COCO CLASSES';
        loop();
      }} catch (e) {{
        statusEl.textContent = 'Camera blocked';
        document.getElementById('stage').innerHTML =
          `<div class="err">Camera access denied or unavailable: ${{e.message || e}}. Allow camera permission in your browser and press Start again.</div>`;
      }}
    }})();
  </script>
</body>
</html>
            """,
            height=480,
        )
        st.caption("Click STOP above to release the camera immediately. Note: the live browser preview uses lightweight TF.js COCO-SSD (80 classes) — it ignores sidebar YOLO26/IMGSZ/ANPR settings. Use the IMAGE, NUMBER PLATES, or VIDEO tabs for full server-side YOLO26/11 + ANPR inference.")
    else:
        st.markdown(
            '<div class="panel" style="padding:36px 24px;text-align:center;margin-top:10px">'
            '<div style="font:500 20px/1.2 Times New Roman,serif;text-transform:uppercase;color:#F7EDE6;margin-bottom:8px">LIVE CAMERA DETECTION</div>'
            '<div style="font:400 12px/1.5 -apple-system,Arial,sans-serif;color:#9A8C84">Press START LIVE CAMERA to grant browser camera permission and detect objects in real time.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with st.expander("DESKTOP PYTHON OPENCV STREAM (LOCAL ONLY)", expanded=False):
        st.caption("Uses your local YOLOv11 weights with OpenCV VideoCapture(0) when running on your computer.")
        if "wc" not in st.session_state:
            st.session_state.wc = False
        c1, c2, _ = st.columns([1.5, 1.5, 3.5])
        with c1:
            if st.button("START LOCAL", use_container_width=True, key="wstart"):
                st.session_state.wc = True
        with c2:
            if st.button("STOP LOCAL", use_container_width=True, key="wstop"):
                st.session_state.wc = False
        if not st.session_state.wc:
            return
        if model is None:
            model = load_model("yolo26n.pt")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("COULD NOT OPEN LOCAL CAMERA.")
            st.session_state.wc = False
            return
        vcol, scol = st.columns([3, 1], gap="medium")
        with vcol:
            fslot = st.empty()
        with scol:
            kpi_slot, sslot = st.empty(), st.empty()
        prev, fc, fps_v = time.time(), 0, 0.0
        try:
            while st.session_state.wc:
                ret, frame = cap.read()
                if not ret:
                    break
                tf0 = time.perf_counter()
                ann, cnts, _ = run_inference(frame, model, conf, iou, seg, maxd, multi_on, class_thr)
                f_ms = (time.perf_counter() - tf0) * 1000
                fc += 1
                now = time.time()
                if now - prev >= 1.0:
                    fps_v, fc, prev = fc / (now - prev), 0, now
                fslot.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                kpi_slot.markdown(f'<div class="live-grid"><div class="live-cell"><div class="live-k">FPS</div><div class="live-v">{fps_v:.1f}</div></div><div class="live-cell"><div class="live-k">LATENCY</div><div class="live-v">{f_ms:.0f}MS</div></div></div>', unsafe_allow_html=True)
                rows = "".join(f'<div class="live-row"><span>{o}</span><span>{c}</span></div>' for o, c in sorted(cnts.items(), key=lambda x: -x[1]))
                sslot.markdown(f'<div class="panel" style="margin-top:0;padding:14px"><div class="panel-head"><span class="panel-title">LIVE</span></div>{rows}</div>', unsafe_allow_html=True)
        finally:
            cap.release()
            sslot.empty()


def main():
    st.markdown(
        '<div class="masthead">'
        '<div class="masthead-top"><span class="wordmark">VISION</span>'
        '<span class="kicker"><b>●</b> IN-MEMORY · LAZY 1-MODEL CACHE</span></div>'
        '<h1>OBJECT DETECTION &amp; <span class="hl">SEGMENTATION</span></h1>'
        '</div>',
        unsafe_allow_html=True,
    )

    mode, seg_on, show_veh_masks = render_controls_header()
    cfg = render_sidebar(mode, seg_on, show_veh_masks)

    st.markdown(
        f'<div class="masthead-meta" style="margin-top:4px;margin-bottom:16px">'
        f'<span class="meta">MODE<b>{MODES[mode]["title"]}</b></span>'
        f'<span class="meta">MODEL<b>{cfg["active_file"]}</b></span>'
        f'<span class="meta">TASK<b class="ok">{"VEHICLE MASKS + OCR" if (mode == "plate" and show_veh_masks) else ("ANPR OCR" if mode == "plate" else ("SEGMENT" if cfg["seg"] else "DETECT"))}</b></span>'
        f'<span class="meta">IMGSZ<b>{cfg["imgsz"]}</b></span>'
        f'<span class="meta">DEVICE<b class="ok">{_DEVICE.upper()}{" FP16" if _USE_HALF else ""}</b></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    t_img, t_vid, t_cam = st.tabs(["IMAGE", "VIDEO", "CAMERA"])
    with t_img:
        if mode == "plate":
            try:
                tab_anpr(cfg)
            except Exception as exc:
                st.error(f"Number Plate pipeline error: {exc}")
        else:
            tab_image(cfg)
    with t_vid:
        if mode == "plate":
            st.info("Video ANPR runs frame-by-frame best on a local GPU. Switch to IMAGE for Number Plate OCR, or choose All Objects / Traffic / People for video.")
        else:
            tab_video(cfg)
    with t_cam:
        st.caption("Live browser camera uses lightweight TF.js COCO-SSD (80 classes) — Detect/Segment, YOLO26 weights, IMGSZ, and Number Plate OCR are disabled in browser preview.")
        tab_webcam(
            None,
            False,
            cfg["conf"],
            cfg["iou"],
            cfg["maxd"],
            False,
            cfg["class_thr"],
        )


if __name__ == "__main__":
    main()
