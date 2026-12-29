"""
Vision Studio — YOLOv11 Object Detection & Segmentation
  • Multi-scale inference (640 + 1280) with Weighted Box Fusion
  • CLAHE contrast pre-processing for hazy or low-light frames
  • Per-instance segmentation masks with clean alpha blending
  • Tri-color studio UI (charcoal, warm amber, verdigris teal)
"""
 
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO
import torch
import time
import logging
from collections import Counter, defaultdict
import io
import json
import csv
import tempfile
import os
 
torch.classes.__path__ = []
 
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
 
# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Vision Studio — YOLOv11",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# UI THEME — Warm Studio Darkroom (Charcoal / Amber Copper / Verdigris Teal)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap');

:root {
  --bg-canvas:   #111214;
  --bg-surface:  #181A1E;
  --bg-elevated: #1F2227;
  --bg-sidebar:  #141619;
  --border:      #282B31;
  --border-soft: #212429;
  --text-main:   #EDEAE4;
  --text-muted:  #9C978E;
  --text-dim:    #6E6A63;
  --amber:       #D97736;
  --amber-soft:  rgba(217, 119, 54, 0.14);
  --amber-line:  rgba(217, 119, 54, 0.35);
  --teal:        #4A9B8E;
  --teal-soft:   rgba(74, 155, 142, 0.14);
  --clay:        #C95D4B;
}

/* Base */
*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
  background-color: var(--bg-canvas) !important;
  color: var(--text-main) !important;
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.main .block-container {
  padding: 2rem 2.4rem 3.5rem !important;
  max-width: 1320px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-canvas); }
::-webkit-scrollbar-thumb { background: #31353D; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--amber); }

/* Editorial Masthead (no card box, no glow, pure typographic hierarchy) */
.masthead {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  padding: 0 0 1.35rem 0;
  margin-bottom: 1.65rem;
  border-bottom: 1px solid var(--border);
  flex-wrap: nowrap;
}
.masthead > div:first-child { min-width: 0; }
.masthead-eyebrow {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--amber);
  margin-bottom: 0.4rem;
}
.masthead h1 {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 3rem !important;
  font-weight: 400 !important;
  line-height: 1.02 !important;
  letter-spacing: -0.015em !important;
  color: var(--text-main) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.masthead-sub {
  font-size: 0.94rem;
  color: var(--text-muted);
  margin-top: 0.45rem;
  max-width: 540px;
  line-height: 1.5;
}
.masthead-meta {
  display: flex;
  gap: 1.15rem;
  align-items: center;
  padding-bottom: 0.35rem;
  flex-shrink: 0;
  white-space: nowrap;
}
.meta-item {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  color: var(--text-dim);
  letter-spacing: 0.04em;
}
.meta-item strong {
  color: var(--teal);
  font-weight: 500;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] > div { padding: 1.25rem 1.15rem !important; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label { color: var(--text-muted) !important; }

.sb-brand {
  padding-bottom: 0.9rem;
  margin-bottom: 0.9rem;
  border-bottom: 1px solid var(--border);
}
.sb-brand-mark {
  font-family: 'Instrument Serif', Georgia, serif;
  font-size: 1.55rem;
  color: var(--text-main) !important;
  line-height: 1.1;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}
.sb-mark-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--amber);
  display: inline-block;
  flex-shrink: 0;
}
.sb-brand-sub {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--text-dim) !important;
  margin-top: 0.3rem;
}

.sb-section {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.66rem;
  font-weight: 500;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--text-dim) !important;
  margin: 0.95rem 0 0.45rem;
  padding-bottom: 0.25rem;
  border-bottom: 1px solid var(--border-soft);
}

.weights-readout {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--teal);
  border-radius: 6px;
  padding: 0.6rem 0.8rem;
  margin: 0.55rem 0 0.3rem;
}
.weights-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.6rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim) !important;
}
.weights-value {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  color: var(--text-main) !important;
  margin-top: 0.2rem;
  white-space: nowrap;
}
.weights-mode {
  font-size: 0.66rem;
  letter-spacing: 0.04em;
  color: var(--teal) !important;
  background: var(--teal-soft);
  border-radius: 3px;
  padding: 0.12rem 0.4rem;
}

.sb-notes {
  font-size: 0.78rem;
  color: var(--text-dim) !important;
  line-height: 1.75;
  margin-top: 0.3rem;
}

/* Tabs — crisp architectural underline */
.stTabs [data-baseweb="tab-list"] {
  background: transparent !important;
  border: none !important;
  border-bottom: 1px solid var(--border) !important;
  border-radius: 0 !important;
  padding: 0 !important;
  gap: 1.8rem !important;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  color: var(--text-dim) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.92rem !important;
  font-weight: 500 !important;
  padding: 0.65rem 0.1rem 0.75rem !important;
  margin-bottom: -1px !important;
  transition: color 0.15s ease, border-color 0.15s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--text-main) !important;
}
.stTabs [aria-selected="true"] {
  background: transparent !important;
  color: var(--text-main) !important;
  border-bottom: 2px solid var(--amber) !important;
  box-shadow: none !important;
}
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] { display: none !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.6rem !important; }

/* Upload zone — viewfinder aesthetic */
[data-testid="stFileUploaderDropzone"] {
  background: var(--bg-surface) !important;
  border: 1px dashed #3A3D45 !important;
  border-radius: 8px !important;
  padding: 1.25rem 1.4rem !important;
  transition: border-color 0.2s ease, background-color 0.2s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--amber) !important;
  background: #1C1E22 !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small { color: var(--text-muted) !important; }
.stFileUploader label {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.74rem !important;
  letter-spacing: 0.06em !important;
  text-transform: uppercase !important;
  color: var(--text-dim) !important;
}

/* Empty state frame */
.empty-frame {
  margin-top: 1.25rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--bg-surface);
  padding: 3.4rem 1.5rem;
  text-align: center;
}
.empty-title {
  font-family: 'Instrument Serif', Georgia, serif;
  font-size: 1.45rem;
  color: var(--text-main);
  margin-bottom: 0.35rem;
}
.empty-hint {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.73rem;
  color: var(--text-dim);
  letter-spacing: 0.06em;
}

/* Buttons — crisp matte studio style */
.stButton > button,
.stDownloadButton > button {
  background: var(--bg-elevated) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  color: var(--text-main) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.84rem !important;
  font-weight: 500 !important;
  padding: 0.52rem 1rem !important;
  box-shadow: none !important;
  transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--amber) !important;
  color: #FFFFFF !important;
  background: var(--amber-soft) !important;
  transform: none !important;
}
.stDownloadButton > button:focus,
.stButton > button:focus {
  border-color: var(--amber) !important;
  box-shadow: 0 0 0 2px var(--amber-soft) !important;
}

/* KPI strip — editorial hairline dividers */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  margin: 1.5rem 0 1rem;
  overflow: hidden;
}
.kpi-cell {
  padding: 1.15rem 1.35rem;
  border-right: 1px solid var(--border);
}
.kpi-cell:last-child { border-right: none; }
.kpi-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.66rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim);
  margin-bottom: 0.35rem;
}
.kpi-value {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.75rem;
  font-weight: 500;
  color: var(--text-main);
  line-height: 1.1;
}
.kpi-cell.accent-amber .kpi-value { color: var(--amber); }
.kpi-cell.accent-teal .kpi-value { color: var(--teal); }

/* Detected classes panel */
.class-panel {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.15rem 1.35rem;
  margin-bottom: 1rem;
}
.class-panel-title {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim);
  margin-bottom: 0.85rem;
}
.tag-list { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.tag-item {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.34rem 0.7rem;
  font-size: 0.82rem;
  color: var(--text-main);
}
.tag-count {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--amber);
}

/* Confidence breakdown */
.conf-row {
  padding: 0.55rem 0;
  border-bottom: 1px solid var(--border-soft);
}
.conf-row:last-child { border-bottom: none; }
.conf-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.3rem;
}
.conf-name { font-size: 0.84rem; color: var(--text-main); }
.conf-inst { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: var(--text-dim); margin-left: 0.35rem; }
.conf-pct  { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; font-weight: 500; }
.conf-track { height: 4px; background: var(--bg-elevated); border-radius: 2px; overflow: hidden; }
.conf-fill  { height: 100%; border-radius: 2px; }

/* Frame comparison labels */
.frame-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim);
  margin-bottom: 0.45rem;
  display: flex;
  align-items: center;
  gap: 0.45rem;
}
.frame-label .dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--text-dim);
}
.frame-label.out .dot { background: var(--amber); }

/* Image frames */
[data-testid="stImage"] img {
  border-radius: 6px;
  border: 1px solid var(--border);
}

/* Live video / camera stats */
.stat-box {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  margin-bottom: 0.75rem;
}
.stat-title {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim);
  margin-bottom: 0.65rem;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid var(--border-soft);
}
.stat-row {
  display: flex;
  justify-content: space-between;
  padding: 0.25rem 0;
  font-size: 0.82rem;
}
.stat-row .k { color: var(--text-muted); }
.stat-row .v { font-family: 'IBM Plex Mono', monospace; color: var(--amber); font-weight: 500; }

/* Sliders & checkboxes */
div[data-testid="stSlider"] label {
  font-size: 0.82rem !important;
  color: var(--text-muted) !important;
}
.stSlider [role="slider"] {
  background-color: var(--amber) !important;
  border-color: var(--amber) !important;
}
.stSlider [data-baseweb="slider"] > div > div > div:nth-child(2) {
  background-color: var(--amber) !important;
}
.stCheckbox label { color: var(--text-main) !important; font-size: 0.86rem !important; }

/* Expander */
[data-testid="stExpander"] {
  background: var(--bg-surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
  font-size: 0.84rem !important;
  color: var(--text-muted) !important;
}

/* Alerts */
.stAlert {
  border-radius: 6px !important;
  border: 1px solid var(--border) !important;
  background: var(--bg-surface) !important;
  color: var(--text-main) !important;
}

/* Export divider label */
.export-label {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.66rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--text-dim);
  margin: 1.15rem 0 0.5rem;
}

/* Responsive KPI grid */
@media (max-width: 900px) {
  .masthead { flex-wrap: wrap; }
}
@media (max-width: 780px) {
  .kpi-strip { grid-template-columns: repeat(2, 1fr); }
  .kpi-cell { border-bottom: 1px solid var(--border); }
  .masthead h1 { font-size: 2.25rem !important; }
}

/* Hide default Streamlit chrome */
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.viewerBadge_container__1QSob { display: none !important; }
</style>
""", unsafe_allow_html=True)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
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
 
# 20 visually distinct BGR instance colours
_INSTANCE_PALETTE = [
    (255,56,56),(255,157,151),(255,112,31),(255,178,29),(207,210,49),
    (72,249,10),(146,204,23),(61,219,134),(26,147,52),(0,212,187),
    (44,153,168),(0,194,255),(52,69,147),(100,115,255),(0,24,236),
    (132,56,255),(82,0,133),(203,56,255),(255,149,200),(255,55,199),
]
def instance_color(idx): return _INSTANCE_PALETTE[idx % len(_INSTANCE_PALETTE)]
 
_CLASS_COLORS: dict = {}
def class_color(cls_id):
    if cls_id not in _CLASS_COLORS:
        rng = np.random.default_rng(42 + cls_id)
        _CLASS_COLORS[cls_id] = tuple(int(c) for c in rng.integers(80,230,size=3))
    return _CLASS_COLORS[cls_id]
 
 
# ══════════════════════════════════════════════════════════════════════════════
# PRE-PROCESSING  — CLAHE in LAB space
# ══════════════════════════════════════════════════════════════════════════════
def enhance(bgr: np.ndarray) -> np.ndarray:
    """Lift contrast in low-light / hazy / overcast frames. No-op if already bright."""
    if float(np.mean(bgr)) > 145:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# WEIGHTED BOX FUSION  — pure numpy, no extra dependency
# ══════════════════════════════════════════════════════════════════════════════
def _iou(b1, b2):
    xi1,yi1 = max(b1[0],b2[0]),max(b1[1],b2[1])
    xi2,yi2 = min(b1[2],b2[2]),min(b1[3],b2[3])
    inter = max(0,xi2-xi1)*max(0,yi2-yi1)
    return inter/(((b1[2]-b1[0])*(b1[3]-b1[1]))+((b2[2]-b2[0])*(b2[3]-b2[1]))-inter+1e-6)
 
def wbf(boxes_list, scores_list, labels_list, iou_thr=0.55):
    all_b,all_s,all_l = [],[],[]
    for bx,sc,lb in zip(boxes_list,scores_list,labels_list):
        for b,s,l in zip(bx,sc,lb):
            if s>0.0001: all_b.append(b); all_s.append(s); all_l.append(l)
    if not all_b:
        return np.empty((0,4)),np.empty(0),np.empty(0,dtype=int)
    all_b=np.array(all_b,float); all_s=np.array(all_s); all_l=np.array(all_l,int)
    order=np.argsort(-all_s); used=np.zeros(len(all_b),bool)
    fb,fs,fl=[],[],[]
    for i in order:
        if used[i]: continue
        cb,cs=[all_b[i]],[all_s[i]]; used[i]=True
        for j in order:
            if used[j] or all_l[j]!=all_l[i]: continue
            if _iou(all_b[i],all_b[j])>=iou_thr:
                cb.append(all_b[j]); cs.append(all_s[j]); used[j]=True
        w=np.array(cs); w/=w.sum()
        fb.append(np.average(cb,axis=0,weights=w))
        fs.append(np.mean(cs)); fl.append(all_l[i])
    return np.array(fb),np.array(fs),np.array(fl,dtype=int)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# MULTI-SCALE INFERENCE  — 640 + 1280 always, fused with WBF
# ══════════════════════════════════════════════════════════════════════════════
def _single(model, img, conf, iou, max_det, sz=640):
    r = model(img, conf=conf, iou=iou, max_det=max_det, imgsz=sz, verbose=False)[0]
    if r.boxes is None or len(r.boxes)==0:
        return np.empty((0,4)),np.empty(0),np.empty(0,dtype=int)
    return (r.boxes.xyxy.cpu().numpy(),
            r.boxes.conf.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int))
 
def multiscale(model, img, conf, iou, max_det):
    b1,s1,l1 = _single(model, img, conf, iou, max_det, 640)
    b2,s2,l2 = _single(model, img, conf, iou, max_det, 1280)
    return wbf([b1,b2],[s1,s2],[l1,l2])
 
 
# ══════════════════════════════════════════════════════════════════════════════
# DRAW HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _draw_box(img, x1,y1,x2,y2, color, label):
    cv2.rectangle(img,(x1,y1),(x2,y2),color,2)
    (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.56,1)
    cv2.rectangle(img,(x1,y1-th-8),(x1+tw+6,y1),color,-1)
    cv2.putText(img,label,(x1+3,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.56,(255,255,255),1,cv2.LINE_AA)
 
def _hud(img, counts):
    y=28
    for obj,cnt in sorted(counts.items(),key=lambda x:-x[1]):
        cv2.putText(img,f"  {obj}: {cnt}",(10,y),cv2.FONT_HERSHEY_SIMPLEX,0.62,(0,255,100),2,cv2.LINE_AA)
        y+=24
 
 
# ══════════════════════════════════════════════════════════════════════════════
# SEGMENTATION INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
def seg_infer(model, img_bgr, conf, iou, max_det, use_multiscale=True):
    h,w = img_bgr.shape[:2]
    ann = img_bgr.copy()
    dets,labels=[],[]
    sz = 1280 if use_multiscale else 640
    r = model(img_bgr, conf=conf, iou=iou, max_det=max_det, imgsz=sz, verbose=False)[0]
    if r.boxes is None or len(r.boxes)==0: return ann,{},[]
    boxes,masks=r.boxes,r.masks
    if masks is not None:
        ov=ann.copy()
        for i,mt in enumerate(masks.data):
            col=instance_color(i)
            m=cv2.resize(mt.cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR)
            bin_m=(m>0.35).astype(np.uint8)
            colored=np.zeros_like(ann,dtype=np.uint8)
            for c,v in enumerate(col): colored[:,:,c]=bin_m*v
            ov=cv2.addWeighted(ov,1.0,colored,0.48,0)
            cnts,_=cv2.findContours(bin_m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov,cnts,-1,col,2)
        ann=ov
    for i,box in enumerate(boxes):
        x1,y1,x2,y2=map(int,box.xyxy[0])
        cf=float(box.conf[0]); cls=int(box.cls[0])
        lbl=COCO_CLASSES[cls] if cls<len(COCO_CLASSES) else f"cls_{cls}"
        _draw_box(ann,x1,y1,x2,y2,instance_color(i),f"#{i+1} {lbl} {cf*100:.1f}%")
        labels.append(lbl)
        dets.append({"label":lbl,"confidence":cf,"bbox":(x1,y1,x2,y2),"instance":i+1})
    counts=dict(Counter(labels))
    _hud(ann,counts)
    return ann,counts,dets
 
 
# ══════════════════════════════════════════════════════════════════════════════
# DETECTION INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
def det_infer(model, img_bgr, conf, iou, max_det, use_multiscale=True):
    h,w=img_bgr.shape[:2]
    ann=img_bgr.copy()
    dets,labels=[],[]
    if use_multiscale:
        fb,fs,fl=multiscale(model,img_bgr,conf,iou,max_det)
    else:
        fb,fs,fl=_single(model,img_bgr,conf,iou,max_det,640)
    for box,score,cls_id in zip(fb,fs,fl):
        x1,y1,x2,y2=map(int,box)
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
        if x2<=x1 or y2<=y1: continue
        lbl=COCO_CLASSES[cls_id] if cls_id<len(COCO_CLASSES) else f"cls_{cls_id}"
        col=class_color(cls_id)
        _draw_box(ann,x1,y1,x2,y2,col,f"{lbl} {score*100:.1f}%")
        labels.append(lbl)
        dets.append({"label":lbl,"confidence":float(score),"bbox":(x1,y1,x2,y2)})
    counts=dict(Counter(labels))
    _hud(ann,counts)
    return ann,counts,dets
 
 
# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED RUN INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
def run_inference(img_bgr, model, conf=0.35, iou=0.45, segmentation=False, max_det=200, use_multiscale=True):
    if img_bgr.ndim==2: img_bgr=cv2.cvtColor(img_bgr,cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2]==4: img_bgr=cv2.cvtColor(img_bgr,cv2.COLOR_RGBA2BGR)
    img_bgr=enhance(img_bgr)
    if segmentation: return seg_infer(model,img_bgr,conf,iou,max_det,use_multiscale)
    return det_infer(model,img_bgr,conf,iou,max_det,use_multiscale)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING  — lazy single-model cache (lower RAM, faster startup)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading model weights…")
def load_model(weights_path: str):
    try:
        return YOLO(weights_path)
    except Exception as e:
        st.error(f"Model load failed ({weights_path}): {e}"); st.stop()
 
 
# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sb-brand">
          <div class="sb-brand-mark"><span class="sb-mark-dot"></span>Vision Studio</div>
          <div class="sb-brand-sub">YOLOv11 Detection Suite</div>
        </div>""", unsafe_allow_html=True)
 
        st.markdown('<div class="sb-section">Mode</div>', unsafe_allow_html=True)
        seg_on = st.checkbox("Segmentation masks", value=False,
            help="Overlays per-instance polygon masks around each detected object.")
        multi_on = st.checkbox("Multi-scale (640 + 1280)", value=True,
            help="Runs 640 and 1280 inference fused with WBF. Disable for faster CPU or video scans.")
        active = "Seg" if seg_on else "Det"
        active_file = "yolo11l-seg.pt" if seg_on else "yolo11l.pt"
        st.markdown(f"""
        <div class="weights-readout">
          <div class="weights-label">Active weights</div>
          <div class="weights-value"><span>{active_file}</span><span class="weights-mode">{active}</span></div>
        </div>""", unsafe_allow_html=True)
 
        st.markdown('<div class="sb-section">Thresholds</div>', unsafe_allow_html=True)
        conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05,
            help="Minimum score required to keep a detection.")
        iou  = st.slider("Overlap threshold (IoU)", 0.10, 0.90, 0.50, 0.05,
            help="Controls duplicate box suppression for nearby objects.")
        maxd = st.slider("Max detections", 10, 500, 200, 10,
            help="Upper limit on objects returned per frame.")
 
        st.markdown('<div class="sb-section">Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="sb-notes">
          Dual-scale 640 / 1280 inference<br>
          Weighted Box Fusion merging<br>
          CLAHE low-light contrast lift<br>
          80 COCO object categories
        </div>""", unsafe_allow_html=True)
 
    return seg_on, conf, iou, maxd, active_file, multi_on
 
 
 
# ══════════════════════════════════════════════════════════════════════════════
# RESULTS PANEL
# ══════════════════════════════════════════════════════════════════════════════
def render_results(dets, counts, ms):
    if not dets:
        st.warning("No objects found above the current confidence threshold. Lower the threshold or try another image.")
        return
 
    avg_conf = np.mean([d["confidence"] for d in dets])*100
    time_str = f"{ms/1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"
 
    st.markdown(f"""
    <div class="kpi-strip">
      <div class="kpi-cell accent-amber">
        <div class="kpi-label">Detections</div>
        <div class="kpi-value">{len(dets)}</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Unique classes</div>
        <div class="kpi-value">{len(counts)}</div>
      </div>
      <div class="kpi-cell accent-teal">
        <div class="kpi-label">Mean confidence</div>
        <div class="kpi-value">{avg_conf:.1f}%</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Inference time</div>
        <div class="kpi-value">{time_str}</div>
      </div>
    </div>""", unsafe_allow_html=True)
 
    tags = "".join(
        f'<div class="tag-item"><span>{obj}</span><span class="tag-count">{cnt}</span></div>'
        for obj, cnt in sorted(counts.items(), key=lambda x: -x[1])
    )
    st.markdown(
        f'<div class="class-panel">'
        f'<div class="class-panel-title">Detected classes</div>'
        f'<div class="tag-list">{tags}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
 
    with st.expander("Confidence breakdown", expanded=False):
        rows_html = []
        for d in sorted(dets, key=lambda x: -x["confidence"]):
            pct = d["confidence"] * 100
            col = "#4A9B8E" if pct >= 70 else "#D97736" if pct >= 50 else "#C95D4B"
            inst = f'<span class="conf-inst">#{d["instance"]}</span>' if "instance" in d else ""
            rows_html.append(
                f'<div class="conf-row">'
                f'<div class="conf-header">'
                f'<span class="conf-name">{d["label"]}{inst}</span>'
                f'<span class="conf-pct" style="color:{col}">{pct:.1f}%</span>'
                f'</div>'
                f'<div class="conf-track"><div class="conf-fill" style="width:{pct}%;background:{col}"></div></div>'
                f'</div>'
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# IMAGE TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_image(model, seg, conf, iou, maxd, multi_on):
    up = st.file_uploader(
        "Image file (JPG, PNG, JPEG, WEBP)",
        type=["jpg","png","jpeg","webp"], key="img_up",
        label_visibility="visible"
    )
    if up is None:
        st.markdown("""
        <div class="empty-frame">
          <div class="empty-title">Upload an image to inspect</div>
          <div class="empty-hint">JPG &middot; PNG &middot; JPEG &middot; WEBP</div>
        </div>""", unsafe_allow_html=True)
        return
 
    pil = Image.open(up).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
 
    with st.spinner("Running inference…"):
        t0=time.perf_counter()
        ann,counts,dets=run_inference(bgr,model,conf,iou,seg,maxd,multi_on)
        ms=(time.perf_counter()-t0)*1000
 
    ann_rgb = cv2.cvtColor(ann,cv2.COLOR_BGR2RGB)
    col1,col2=st.columns(2,gap="medium")
    with col1:
        st.markdown('<div class="frame-label"><span class="dot"></span>Source frame</div>',unsafe_allow_html=True)
        st.image(pil, use_container_width=True)
    with col2:
        st.markdown('<div class="frame-label out"><span class="dot"></span>Annotated output</div>',unsafe_allow_html=True)
        st.image(ann_rgb, use_container_width=True)
 
    render_results(dets,counts,ms)

    if dets:
        stem = os.path.splitext(up.name)[0]
        png_buf = io.BytesIO()
        Image.fromarray(ann_rgb).save(png_buf, format="PNG")
        json_data = json.dumps({"image": up.name, "inference_ms": round(ms, 1), "counts": counts, "detections": dets}, indent=2)
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["label", "confidence", "x1", "y1", "x2", "y2", "instance"])
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            writer.writerow([d["label"], round(d["confidence"], 4), x1, y1, x2, y2, d.get("instance", "")])

        st.markdown('<div class="export-label">Exports</div>', unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Download PNG", png_buf.getvalue(), file_name=f"{stem}_detected.png", mime="image/png", use_container_width=True)
        with d2:
            st.download_button("Export JSON", json_data, file_name=f"{stem}_detections.json", mime="application/json", use_container_width=True)
        with d3:
            st.download_button("Export CSV", csv_buf.getvalue(), file_name=f"{stem}_detections.csv", mime="text/csv", use_container_width=True)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# VIDEO TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_video(model, seg, conf, iou, maxd, multi_on):
    up = st.file_uploader(
        "Video file (MP4, AVI, MOV)",
        type=["mp4","avi","mov"], key="vid_up",
        label_visibility="visible"
    )
    if up is None:
        st.markdown("""
        <div class="empty-frame">
          <div class="empty-title">Upload a video to scan</div>
          <div class="empty-hint">MP4 &middot; AVI &middot; MOV</div>
        </div>""", unsafe_allow_html=True)
        return
 
    skip = st.slider("Frame stride", 1, 8, 2, 1,
                     help="1 analyses every frame. Higher values trade temporal detail for speed.")
 
    suffix = os.path.splitext(up.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(up.read()); path=tmp.name
 
    cap=cv2.VideoCapture(path)
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
 
    vcol,scol=st.columns([3,1],gap="medium")
    with vcol: fslot=st.empty()
    with scol:
        prog_slot=st.empty()
        stat_slot=st.empty()
 
    stop_btn=st.button("Stop", key="vstop")
    fidx=0; cumul=defaultdict(int)
 
    try:
        while cap.isOpened() and not stop_btn:
            ret,frame=cap.read()
            if not ret: break
            fidx+=1
            if fidx%skip!=0: continue
            ann,cnts,_=run_inference(frame,model,conf,iou,seg,maxd,multi_on)
            for k,v in cnts.items(): cumul[k]+=v
            fslot.image(cv2.cvtColor(ann,cv2.COLOR_BGR2RGB),use_container_width=True)
            if total>0:
                pct=min(fidx/total,1.0)
                prog_slot.markdown(f"""
                <div style="margin-bottom:0.85rem">
                  <div class="stat-title" style="border:none;margin-bottom:4px">Progress</div>
                  <div style="background:#212429;border-radius:3px;height:5px;overflow:hidden">
                    <div style="width:{pct*100:.1f}%;height:100%;background:#D97736;border-radius:3px"></div>
                  </div>
                  <div style="font-size:0.72rem;color:#9C978E;font-family:'IBM Plex Mono',monospace;margin-top:4px">{fidx} / {total} frames</div>
                </div>""", unsafe_allow_html=True)
            rows="".join(f'<div class="stat-row"><span class="k">{o}</span><span class="v">{c}</span></div>'
                         for o,c in sorted(cumul.items(),key=lambda x:-x[1])[:12])
            stat_slot.markdown(f"""
            <div class="stat-box">
              <div class="stat-title">Cumulative counts</div>
              {rows}
            </div>""", unsafe_allow_html=True)
    finally:
        cap.release()
        if os.path.exists(path):
            os.unlink(path)
    st.success(f"Completed — processed {fidx} frames.")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# WEBCAM TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_webcam(model, seg, conf, iou, maxd, multi_on):
    st.info("Live camera capture requires running this app locally with an attached camera.")
 
    if "wc" not in st.session_state: st.session_state.wc=False
    c1,c2,_=st.columns([1,1,4])
    with c1:
        if st.button("Start", use_container_width=True, key="wstart"):
            st.session_state.wc=True
    with c2:
        if st.button("Stop", use_container_width=True, key="wstop"):
            st.session_state.wc=False
    if not st.session_state.wc: return
 
    cap=cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not open camera. Confirm it is connected and not in use by another application.")
        st.session_state.wc=False; return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    cap.set(cv2.CAP_PROP_FPS,30)
 
    vcol,scol=st.columns([3,1],gap="medium")
    with vcol: fslot=st.empty()
    with scol: sslot=st.empty()
    prev=time.time(); fc=0
 
    try:
        while st.session_state.wc:
            ret,frame=cap.read()
            if not ret: break
            ann,cnts,_=run_inference(frame,model,conf,iou,seg,maxd,multi_on)
            fc+=1; now=time.time()
            if now-prev>=1.0:
                fps_v=fc/(now-prev); fc=0; prev=now
                cv2.putText(ann,f"FPS {fps_v:.1f}",(ann.shape[1]-130,28),
                            cv2.FONT_HERSHEY_SIMPLEX,0.8,(228,234,237),2,cv2.LINE_AA)
            fslot.image(cv2.cvtColor(ann,cv2.COLOR_BGR2RGB),use_container_width=True)
            rows="".join(f'<div class="stat-row"><span class="k">{o}</span><span class="v">{c}</span></div>'
                         for o,c in sorted(cnts.items(),key=lambda x:-x[1]))
            sslot.markdown(f'<div class="stat-box"><div class="stat-title">Live counts</div>{rows}</div>',
                           unsafe_allow_html=True)
    finally:
        cap.release(); sslot.empty()
 
 
# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    seg,conf,iou,maxd,active_file,multi_on=render_sidebar()
 
    st.markdown("""
    <div class="masthead">
      <div>
        <div class="masthead-eyebrow">Computer Vision &middot; YOLOv11</div>
        <h1>Object Detection &amp; Segmentation</h1>
        <p class="masthead-sub">Upload a frame, video clip, or live feed to inspect detections, polygon masks, and structured export reports.</p>
      </div>
      <div class="masthead-meta">
        <span class="meta-item">Model <strong>yolo11l</strong></span>
        <span class="meta-item">Fusion <strong>WBF</strong></span>
        <span class="meta-item">Classes <strong>80 COCO</strong></span>
      </div>
    </div>""", unsafe_allow_html=True)
 
    model=load_model(active_file)
 
    t_img,t_vid,t_cam=st.tabs(["Image","Video","Camera"])
    with t_img: tab_image(model,seg,conf,iou,maxd,multi_on)
    with t_vid: tab_video(model,seg,conf,iou,maxd,multi_on)
    with t_cam: tab_webcam(model,seg,conf,iou,maxd,multi_on)
 
if __name__=="__main__":
    main()
 
