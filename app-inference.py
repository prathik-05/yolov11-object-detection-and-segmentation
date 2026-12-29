"""
🎯 YOLOv11 Object Detection & Segmentation
  • Multi-scale inference (640 + 1280) always on — no crowd mode toggle needed
  • Weighted Box Fusion replaces plain NMS — accurate on overlapping objects
  • CLAHE pre-processing always active — handles haze, overcast, low-light
  • Per-instance segmentation colours — every object uniquely coloured
  • Mask threshold 0.35 — preserves fine edges (fur, hair, leaves)
  • Premium dark UI — glassmorphism sidebar, neon accents, smooth transitions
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
    page_title="VisionAI · YOLOv11",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
# ══════════════════════════════════════════════════════════════════════════════
# PREMIUM UI  —  full dark glassmorphism theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
 
/* ── Reset & base ─────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif !important;
  background: #080b14 !important;
  color: #e2e8f0 !important;
}
.main .block-container { padding: 1.5rem 2rem 3rem !important; max-width: 1400px !important; }
 
/* ── Scrollbar ────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 4px; }
 
/* ── Hero header ──────────────────────────────────────────────────────────── */
.hero {
  position: relative;
  background: linear-gradient(135deg, #0d1117 0%, #0a0f1e 40%, #060d1f 100%);
  border: 1px solid rgba(99,179,237,0.12);
  border-radius: 20px;
  padding: 2.8rem 3rem 2.4rem;
  margin-bottom: 1.8rem;
  overflow: hidden;
  text-align: center;
}
.hero::before {
  content: '';
  position: absolute;
  top: -60px; left: 50%; transform: translateX(-50%);
  width: 600px; height: 180px;
  background: radial-gradient(ellipse, rgba(99,102,241,0.18) 0%, transparent 70%);
  pointer-events: none;
}
.hero::after {
  content: '';
  position: absolute;
  bottom: 0; left: 0; right: 0; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(99,102,241,0.4), rgba(236,72,153,0.4), transparent);
}
.hero-badge {
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(99,102,241,0.12);
  border: 1px solid rgba(99,102,241,0.25);
  border-radius: 20px;
  padding: 4px 14px;
  font-size: 0.72rem; font-weight: 600;
  letter-spacing: 1.5px; text-transform: uppercase;
  color: #818cf8; margin-bottom: 1rem;
}
.hero-badge::before { content: '●'; color: #4ade80; font-size: 8px; }
.hero h1 {
  font-size: 2.8rem; font-weight: 700; letter-spacing: -1.5px;
  background: linear-gradient(135deg, #e2e8f0 0%, #818cf8 50%, #c084fc 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text; margin-bottom: 0.6rem; line-height: 1.1;
}
.hero p {
  font-size: 0.92rem; color: #64748b; font-weight: 400; letter-spacing: 0.2px;
  max-width: 560px; margin: 0 auto;
}
.hero-chips {
  display: flex; gap: 8px; flex-wrap: wrap;
  justify-content: center; margin-top: 1.4rem;
}
.chip {
  background: rgba(15,23,42,0.8);
  border: 1px solid rgba(99,102,241,0.2);
  border-radius: 8px; padding: 4px 12px;
  font-size: 0.72rem; color: #94a3b8; font-family: 'JetBrains Mono', monospace;
}
 
/* ── Sidebar ──────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0a0f1e 0%, #080b14 100%) !important;
  border-right: 1px solid rgba(99,102,241,0.1) !important;
}
section[data-testid="stSidebar"] > div { padding-top: 1.5rem !important; }
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stSlider > div > div > div {
  background: #818cf8 !important;
}
section[data-testid="stSidebar"] hr { border-color: rgba(99,102,241,0.15) !important; }
 
/* Sidebar logo block */
.sb-logo {
  display: flex; align-items: center; gap: 10px;
  padding: 0 0.5rem 1.2rem;
  border-bottom: 1px solid rgba(99,102,241,0.12);
  margin-bottom: 1.2rem;
}
.sb-logo-icon {
  width: 36px; height: 36px; border-radius: 10px;
  background: linear-gradient(135deg, #6366f1, #c084fc);
  display: flex; align-items: center; justify-content: center;
  font-size: 18px; flex-shrink: 0;
}
.sb-logo-text { font-size: 1rem; font-weight: 700; color: #e2e8f0 !important; letter-spacing: -0.3px; }
.sb-logo-sub  { font-size: 0.68rem; color: #475569 !important; font-family: 'JetBrains Mono', monospace; }
 
/* Sidebar section headers */
.sb-section {
  font-size: 0.65rem; font-weight: 600; letter-spacing: 1.8px;
  text-transform: uppercase; color: #475569 !important;
  padding: 0 0.5rem; margin: 1.2rem 0 0.4rem;
}
 
/* Model badge in sidebar */
.model-badge {
  background: rgba(99,102,241,0.08);
  border: 1px solid rgba(99,102,241,0.2);
  border-radius: 10px; padding: 10px 12px; margin: 0.8rem 0;
}
.model-badge .mb-label { font-size: 0.65rem; color: #475569 !important; text-transform: uppercase; letter-spacing: 1px; }
.model-badge .mb-name  { font-size: 0.82rem; font-family: 'JetBrains Mono', monospace; color: #818cf8 !important; font-weight: 500; margin-top: 2px; }
.model-badge .mb-dot   { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #4ade80; margin-right: 6px; box-shadow: 0 0 6px #4ade80; }
 
/* ── Tabs ─────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  background: rgba(15,23,42,0.6) !important;
  border: 1px solid rgba(99,102,241,0.12) !important;
  border-radius: 14px !important;
  padding: 5px !important; gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  border-radius: 10px !important;
  color: #64748b !important;
  font-weight: 500 !important; font-size: 0.88rem !important;
  padding: 8px 20px !important; transition: all 0.2s !important;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
  color: white !important; box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem !important; }
 
/* ── Upload zone ──────────────────────────────────────────────────────────── */
.stFileUploader > div {
  background: rgba(15,23,42,0.5) !important;
  border: 2px dashed rgba(99,102,241,0.25) !important;
  border-radius: 16px !important; transition: all 0.3s !important;
}
.stFileUploader > div:hover {
  border-color: rgba(99,102,241,0.55) !important;
  background: rgba(99,102,241,0.06) !important;
}
.stFileUploader label { color: #94a3b8 !important; }
 
/* ── Buttons ──────────────────────────────────────────────────────────────── */
.stButton > button {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
  border: none !important; border-radius: 10px !important;
  color: white !important; font-weight: 600 !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.85rem !important; letter-spacing: 0.3px !important;
  padding: 0.55rem 1.2rem !important;
  transition: all 0.25s !important; box-shadow: 0 4px 15px rgba(99,102,241,0.25) !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 25px rgba(99,102,241,0.4) !important;
  filter: brightness(1.1) !important;
}
.stButton > button:active { transform: translateY(0px) !important; }
 
/* Stop button — red variant */
.stop-btn > button {
  background: linear-gradient(135deg, #ef4444, #dc2626) !important;
  box-shadow: 0 4px 15px rgba(239,68,68,0.25) !important;
}
.stop-btn > button:hover { box-shadow: 0 8px 25px rgba(239,68,68,0.4) !important; }
 
/* ── Metric cards ─────────────────────────────────────────────────────────── */
.metrics-row { display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; margin: 1.5rem 0; }
.m-card {
  background: rgba(15,23,42,0.7);
  border: 1px solid rgba(99,102,241,0.14);
  border-radius: 14px; padding: 1.1rem 1.2rem;
  position: relative; overflow: hidden;
  transition: border-color 0.2s, transform 0.2s;
}
.m-card:hover { border-color: rgba(99,102,241,0.35); transform: translateY(-2px); }
.m-card::before {
  content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, #6366f1, #c084fc);
}
.m-card .m-val {
  font-size: 2rem; font-weight: 700; letter-spacing: -1px;
  background: linear-gradient(135deg, #e2e8f0, #818cf8);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text; line-height: 1;
}
.m-card .m-lbl {
  font-size: 0.68rem; color: #475569; text-transform: uppercase;
  letter-spacing: 1.2px; margin-top: 4px; font-weight: 500;
}
.m-card .m-icon {
  position: absolute; top: 1rem; right: 1rem;
  font-size: 1.3rem; opacity: 0.3;
}
 
/* ── Detection panel ──────────────────────────────────────────────────────── */
.det-panel {
  background: rgba(15,23,42,0.5);
  border: 1px solid rgba(99,102,241,0.12);
  border-radius: 16px; padding: 1.5rem;
  margin-top: 1rem;
}
.det-panel-title {
  font-size: 0.72rem; font-weight: 600; letter-spacing: 1.5px;
  text-transform: uppercase; color: #475569; margin-bottom: 1rem;
  display: flex; align-items: center; gap: 8px;
}
.det-panel-title::after {
  content: ''; flex: 1; height: 1px;
  background: linear-gradient(90deg, rgba(99,102,241,0.2), transparent);
}
 
/* Class pills */
.pills-wrap { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(99,102,241,0.1);
  border: 1px solid rgba(99,102,241,0.22);
  border-radius: 20px; padding: 5px 13px;
  font-size: 0.78rem; font-weight: 500; color: #a5b4fc;
  transition: all 0.2s;
}
.pill:hover { background: rgba(99,102,241,0.2); border-color: rgba(99,102,241,0.4); }
.pill .pill-count {
  background: rgba(99,102,241,0.25);
  border-radius: 10px; padding: 1px 7px;
  font-size: 0.72rem; font-weight: 700; color: #818cf8;
}
 
/* Confidence rows */
.conf-row { padding: 7px 0; border-bottom: 1px solid rgba(99,102,241,0.07); }
.conf-row:last-child { border-bottom: none; }
.conf-header {
  display: flex; justify-content: space-between; align-items: center;
  margin-bottom: 5px;
}
.conf-name  { font-size: 0.8rem; color: #cbd5e1; font-weight: 500; }
.conf-inst  { font-size: 0.68rem; color: #475569; font-family: 'JetBrains Mono', monospace; }
.conf-pct   { font-size: 0.78rem; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.conf-track { height: 5px; background: rgba(99,102,241,0.1); border-radius: 3px; overflow: hidden; }
.conf-fill  { height: 100%; border-radius: 3px; transition: width 0.4s ease; }
 
/* Image comparison labels */
.img-label {
  font-size: 0.68rem; font-weight: 600; letter-spacing: 1.5px;
  text-transform: uppercase; color: #475569; margin-bottom: 6px;
  display: flex; align-items: center; gap: 6px;
}
.img-label span { width: 6px; height: 6px; border-radius: 50%; background: #6366f1; display: inline-block; }
 
/* Progress bar for video */
.stProgress > div > div > div { background: linear-gradient(90deg, #6366f1, #c084fc) !important; }
 
/* Spinner */
.stSpinner > div { border-top-color: #6366f1 !important; }
 
/* Alerts */
.stAlert { border-radius: 12px !important; border: none !important; }
.stSuccess { background: rgba(74,222,128,0.08) !important; border: 1px solid rgba(74,222,128,0.2) !important; }
.stWarning { background: rgba(251,191,36,0.08) !important; border: 1px solid rgba(251,191,36,0.2) !important; }
.stInfo    { background: rgba(99,102,241,0.08) !important; border: 1px solid rgba(99,102,241,0.2) !important; }
.stError   { background: rgba(239,68,68,0.08) !important; border: 1px solid rgba(239,68,68,0.2) !important; }
 
/* Video stats panel */
.live-stat {
  background: rgba(15,23,42,0.6);
  border: 1px solid rgba(99,102,241,0.12);
  border-radius: 12px; padding: 1rem; margin-bottom: 0.5rem;
}
.live-stat-title { font-size: 0.65rem; color: #475569; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 8px; font-weight: 600; }
.live-stat-row   { display: flex; justify-content: space-between; padding: 3px 0; font-size: 0.8rem; }
.live-stat-row .k { color: #64748b; }
.live-stat-row .v { color: #a5b4fc; font-family: 'JetBrains Mono', monospace; font-weight: 500; }
 
/* Webcam controls */
.cam-controls { display: flex; gap: 10px; margin-bottom: 1rem; }
 
/* ── Slider custom ────────────────────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] > div > div > div:last-child {
  background: rgba(99,102,241,0.1) !important;
  border: 1px solid rgba(99,102,241,0.25) !important;
  color: #818cf8 !important;
}
div[data-testid="stSlider"] label { color: #94a3b8 !important; font-size: 0.82rem !important; }
 
/* Checkbox styling */
.stCheckbox label { color: #94a3b8 !important; font-size: 0.85rem !important; }
.stCheckbox [data-testid="stCheckbox"] > label > div:first-child {
  background: rgba(99,102,241,0.1) !important;
  border-color: rgba(99,102,241,0.3) !important;
}
 
/* Fix misaligned default Streamlit tab underline */
[data-baseweb="tab-highlight"] { display: none !important; }
[data-baseweb="tab-border"] { background-color: rgba(99,102,241,0.12) !important; }

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden !important; }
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
@st.cache_resource(show_spinner="⚡ Loading AI model, please wait…")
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
        # Logo
        st.markdown("""
        <div class="sb-logo">
          <div class="sb-logo-icon">🎯</div>
          <div>
            <div class="sb-logo-text">VisionAI</div>
            <div class="sb-logo-sub">Object Detection & Segmentation</div>
          </div>
        </div>""", unsafe_allow_html=True)
 
        # Mode
        st.markdown('<div class="sb-section">Detection Mode</div>', unsafe_allow_html=True)
        seg_on = st.checkbox("Enable segmentation masks", value=False,
            help="Draws a coloured shape around each detected object — great for seeing exactly where each one is, especially when objects overlap")
        multi_on = st.checkbox("Multi-scale (640 + 1280)", value=True,
            help="Runs both 640 and 1280 passes and fuses boxes with WBF. Uncheck for faster speed on video or CPU.")
        active = "Outline mode" if seg_on else "Box mode"
        active_file = "yolo11l-seg.pt" if seg_on else "yolo11l.pt"
        st.markdown(f"""
        <div class="model-badge">
          <div class="mb-label">Active model</div>
          <div class="mb-name"><span class="mb-dot"></span>{active}</div>
        </div>""", unsafe_allow_html=True)
 
        # Accuracy controls
        st.markdown('<div class="sb-section">Accuracy Controls</div>', unsafe_allow_html=True)
        conf = st.slider("Confidence", 0.10, 0.90, 0.35, 0.05,
            help="How sure the AI must be before labelling something. Lower = finds more objects (may include uncertain ones). Higher = only shows objects it is very confident about.")
        iou  = st.slider("Duplicate removal (IoU/NMS)", 0.10, 0.90, 0.50, 0.05,
            help="Controls how aggressively duplicate boxes are removed. Lower = removes more overlapping boxes. Higher = keeps more separate detections when objects are close together.")
        maxd = st.slider("Max objects to find", 10, 500, 200, 10,
            help="The maximum number of objects the AI will label in one image or frame. Increase this if you have a very busy scene with lots of objects.")
 
        # How it works
        st.markdown('<div class="sb-section">Pipeline</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.75rem;color:#475569;line-height:1.8;padding:0 0.2rem">
          ✦ Scans image at two zoom levels<br>
          ✦ Merges overlapping detections<br>
          ✦ Auto-brightens dark/hazy images<br>
          ✦ Detects 80 everyday object types
        </div>""", unsafe_allow_html=True)
 
    return seg_on, conf, iou, maxd, active_file, multi_on
 
 
 
# ══════════════════════════════════════════════════════════════════════════════
# RESULTS PANEL
# ══════════════════════════════════════════════════════════════════════════════
def render_results(dets, counts, ms):
    if not dets:
        st.warning("Nothing detected — try moving the 'Confidence' slider lower, or check the image has clearly visible objects.")
        return
 
    avg_conf = np.mean([d["confidence"] for d in dets])*100
    time_str = f"{ms/1000:.1f}s" if ms >= 1000 else f"{ms:.0f}ms"
 
    # Metric cards
    st.markdown(f"""
    <div class="metrics-row">
      <div class="m-card">
        <div class="m-icon">📦</div>
        <div class="m-val">{len(dets)}</div>
        <div class="m-lbl">Objects found</div>
      </div>
      <div class="m-card">
        <div class="m-icon">🏷</div>
        <div class="m-val">{len(counts)}</div>
        <div class="m-lbl">Types of objects</div>
      </div>
      <div class="m-card">
        <div class="m-icon">📊</div>
        <div class="m-val">{avg_conf:.1f}%</div>
        <div class="m-lbl">Avg confidence</div>
      </div>
      <div class="m-card">
        <div class="m-icon">⚡</div>
        <div class="m-val">{time_str}</div>
        <div class="m-lbl">Time to analyse</div>
      </div>
    </div>""", unsafe_allow_html=True)
 
    # Class pills (single st.markdown call so container wraps cleanly)
    pills = "".join(
        f'<div class="pill">{obj}<span class="pill-count">{cnt}</span></div>'
        for obj,cnt in sorted(counts.items(),key=lambda x:-x[1])
    )
    st.markdown(
        f'<div class="det-panel">'
        f'<div class="det-panel-title">Detected classes</div>'
        f'<div class="pills-wrap">{pills}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
 
    # Per-detection confidence bars
    with st.expander("How certain was the AI for each object?", expanded=False):
        st.markdown('<div style="margin-top:4px">', unsafe_allow_html=True)
        for d in sorted(dets, key=lambda x:-x["confidence"]):
            pct=d["confidence"]*100
            col="#6366f1" if pct>=70 else "#f59e0b" if pct>=50 else "#ef4444"
            inst=f'<span class="conf-inst">  #{d["instance"]}</span>' if "instance" in d else ""
            st.markdown(f"""
            <div class="conf-row">
              <div class="conf-header">
                <span class="conf-name">{d['label']}{inst}</span>
                <span class="conf-pct" style="color:{col}">{pct:.1f}%</span>
              </div>
              <div class="conf-track">
                <div class="conf-fill" style="width:{pct}%;background:{col}"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# IMAGE TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_image(model, seg, conf, iou, maxd, multi_on):
    up = st.file_uploader(
        "Drop an image here or click to browse  ·  JPG  PNG  JPEG  WEBP",
        type=["jpg","png","jpeg","webp"], key="img_up",
        label_visibility="visible"
    )
    if up is None:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem;color:#334155">
          <div style="font-size:2.5rem;margin-bottom:0.8rem">📂</div>
          <div style="font-size:0.9rem;font-weight:500;color:#475569">Upload an image to begin detection</div>
          <div style="font-size:0.78rem;color:#334155;margin-top:0.3rem">Supports JPG, PNG, JPEG, WEBP</div>
        </div>""", unsafe_allow_html=True)
        return
 
    pil = Image.open(up).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
 
    with st.spinner("Analysing your image…"):
        t0=time.perf_counter()
        ann,counts,dets=run_inference(bgr,model,conf,iou,seg,maxd,multi_on)
        ms=(time.perf_counter()-t0)*1000
 
    ann_rgb = cv2.cvtColor(ann,cv2.COLOR_BGR2RGB)
    col1,col2=st.columns(2,gap="medium")
    with col1:
        st.markdown('<div class="img-label"><span></span>Original</div>',unsafe_allow_html=True)
        st.image(pil, use_container_width=True)
    with col2:
        st.markdown('<div class="img-label"><span></span>Detected</div>',unsafe_allow_html=True)
        st.image(ann_rgb, use_container_width=True)
 
    render_results(dets,counts,ms)

    # Export downloads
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

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("⬇ Download PNG", png_buf.getvalue(), file_name=f"{stem}_detected.png", mime="image/png", use_container_width=True)
        with d2:
            st.download_button("⬇ Export JSON", json_data, file_name=f"{stem}_detections.json", mime="application/json", use_container_width=True)
        with d3:
            st.download_button("⬇ Export CSV", csv_buf.getvalue(), file_name=f"{stem}_detections.csv", mime="text/csv", use_container_width=True)
 
 
# ══════════════════════════════════════════════════════════════════════════════
# VIDEO TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_video(model, seg, conf, iou, maxd, multi_on):
    up = st.file_uploader(
        "Drop a video here or click to browse  ·  MP4  AVI  MOV",
        type=["mp4","avi","mov"], key="vid_up",
        label_visibility="visible"
    )
    if up is None:
        st.markdown("""
        <div style="text-align:center;padding:3rem 1rem">
          <div style="font-size:2.5rem;margin-bottom:0.8rem">🎬</div>
          <div style="font-size:0.9rem;font-weight:500;color:#475569">Upload a video to begin processing</div>
          <div style="font-size:0.78rem;color:#334155;margin-top:0.3rem">Supports MP4, AVI, MOV</div>
        </div>""", unsafe_allow_html=True)
        return
 
    skip = st.slider("Process every Nth frame", 1, 8, 2, 1,
                     help="1 = checks every single frame (slowest, most accurate). 2–3 = good balance. 4+ = fast scan, may miss brief appearances.")
 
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
 
    stop_btn=st.button("⏹  Stop", key="vstop")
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
                <div style="margin-bottom:0.8rem">
                  <div style="font-size:0.68rem;color:#475569;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px">Scanning progress</div>
                  <div style="background:rgba(99,102,241,0.1);border-radius:4px;height:6px;overflow:hidden">
                    <div style="width:{pct*100:.1f}%;height:100%;background:linear-gradient(90deg,#6366f1,#c084fc);border-radius:4px;transition:width 0.3s"></div>
                  </div>
                  <div style="font-size:0.72rem;color:#6366f1;font-family:monospace;margin-top:3px">{fidx}/{total} frames</div>
                </div>""", unsafe_allow_html=True)
            rows="".join(f'<div class="live-stat-row"><span class="k">{o}</span><span class="v">{c}</span></div>'
                         for o,c in sorted(cumul.items(),key=lambda x:-x[1])[:12])
            stat_slot.markdown(f"""
            <div class="live-stat">
              <div class="live-stat-title">Objects spotted so far</div>
              {rows}
            </div>""", unsafe_allow_html=True)
    finally:
        cap.release()
        if os.path.exists(path):
            os.unlink(path)
    st.success(f"✅  Done — scanned {fidx} frames")
 
 
# ══════════════════════════════════════════════════════════════════════════════
# WEBCAM TAB
# ══════════════════════════════════════════════════════════════════════════════
def tab_webcam(model, seg, conf, iou, maxd, multi_on):
    st.info("📷  Live camera works when running this app on your own computer — not on the web version.")
 
    if "wc" not in st.session_state: st.session_state.wc=False
    c1,c2,_=st.columns([1,1,4])
    with c1:
        if st.button("▶  Start", use_container_width=True, key="wstart"):
            st.session_state.wc=True
    with c2:
        if st.button("⏹  Stop", use_container_width=True, key="wstop"):
            st.session_state.wc=False
    if not st.session_state.wc: return
 
    cap=cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌  Could not open camera — make sure it is connected and not being used by another app")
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
                            cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,200,255),2,cv2.LINE_AA)
            fslot.image(cv2.cvtColor(ann,cv2.COLOR_BGR2RGB),use_container_width=True)
            rows="".join(f'<div class="live-stat-row"><span class="k">{o}</span><span class="v">{c}</span></div>'
                         for o,c in sorted(cnts.items(),key=lambda x:-x[1]))
            sslot.markdown(f'<div class="live-stat"><div class="live-stat-title">Live counts</div>{rows}</div>',
                           unsafe_allow_html=True)
    finally:
        cap.release(); sslot.empty()
 
 
# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    seg,conf,iou,maxd,active_file,multi_on=render_sidebar()
 
    # Hero
    st.markdown("""
    <div class="hero">
      <div class="hero-badge">Live · Production Ready</div>
      <h1>VisionAI · Object Detection & Segmentation</h1>
      <p>Upload a photo, video, or use your camera — the AI finds and labels every object it recognises</p>
      <div class="hero-chips">
        <span class="chip">Sees nearby &amp; distant objects</span>
        <span class="chip">Auto-brightens dark images</span>
        <span class="chip">No duplicate labels</span>
        <span class="chip">80 object types</span>
        <span class="chip">Colour outlines per object</span>
      </div>
    </div>""", unsafe_allow_html=True)
 
    model=load_model(active_file)
 
    t_img,t_vid,t_cam=st.tabs(["📸  Image","🎬  Video","📷  Webcam"])
    with t_img: tab_image(model,seg,conf,iou,maxd,multi_on)
    with t_vid: tab_video(model,seg,conf,iou,maxd,multi_on)
    with t_cam: tab_webcam(model,seg,conf,iou,maxd,multi_on)
 
if __name__=="__main__":
    main()
 
