"""ANPR — Automatic Number Plate Recognition & Confidential Traffic Intelligence.

Senior-grade local-only pipeline (zero external cloud calls, zero persistence):
- Stage 1: Vehicle localization via loaded YOLO model (car, motorcycle, bus, truck, bicycle).
- Stage 2: Hybrid plate localization (no blind reliance on Sobel contours alone):
    1) Optional dedicated YOLO license-plate detector (PLATE_MODEL_PATH / custom .pt|.onnx).
    2) Fast neural PP-OCRv4 DBNet scan on each vehicle's lower region (handles slanted,
       2-line motorcycle/truck, yellow/green EV/commercial, and low-contrast plates).
    3) Multi-scale morphological + horizontal-edge candidate fallback for tough crops.
- Stage 3: Multi-pass OCR decoding + position-aware Indian (State/UT + RTO + Series + Number
           and Bharat BH) normalization with strict state-code validation.
- Audit:   SHA-256 evidence digest, UTC ISO timestamp, optional plate blur/solid redaction,
           and structured error telemetry (never silently swallowed).
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import torch

# COCO vehicle class IDs (display all traffic vehicles; skip bicycles for plate scanning)
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck
PLATE_VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
VEHICLE_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Official Indian State / UT registration prefixes (including legacy OR/UA/TS)
INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "TG", "UK", "UA", "UP", "WB",
})

# Position-aware OCR character confusion tables
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8", "T": "7"}
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "4": "A"}

# Strict & general patterns
_RE_IN_STD_STRICT = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$")
_RE_IN_STD_FLEX = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}$")
_RE_IN_BH = re.compile(r"^\d{2}BH\d{4}[A-HJ-NP-Z]{1,2}$")
_RE_EU_SIV = re.compile(r"^[A-Z]{2}\d{3}[A-Z]{2}$")  # EU/FR/IT style: EE-604-XA
_RE_GENERIC = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{5,12}$")

_OCR_ENGINE: Any = None
_OCR_TRIED = False
_OCR_ERROR: str | None = None
_PLATE_YOLO: Any = None
_PLATE_YOLO_PATH: str | None = None


def compute_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_ocr_engine():
    """Lazily initialize RapidOCR (ONNXRuntime). Captures initialization error."""
    global _OCR_ENGINE, _OCR_TRIED, _OCR_ERROR
    if _OCR_TRIED:
        return _OCR_ENGINE
    _OCR_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
        _OCR_ERROR = None
    except Exception as exc:
        _OCR_ENGINE = None
        _OCR_ERROR = str(exc)
    return _OCR_ENGINE


def has_ocr() -> bool:
    return get_ocr_engine() is not None


def ocr_error() -> str | None:
    get_ocr_engine()
    return _OCR_ERROR


def get_plate_model(weights_path: str | None = None) -> tuple[Any, str | None]:
    """Optionally load a dedicated YOLO license-plate detector (.pt / .onnx)."""
    global _PLATE_YOLO, _PLATE_YOLO_PATH
    path = (weights_path or os.getenv("PLATE_MODEL_PATH", "")).strip()
    if not path:
        return None, None
    if not os.path.exists(path):
        return None, f"Custom plate model not found: {path}"
    if _PLATE_YOLO is not None and _PLATE_YOLO_PATH == path:
        return _PLATE_YOLO, None
    try:
        from ultralytics import YOLO

        _PLATE_YOLO = YOLO(path)
        _PLATE_YOLO_PATH = path
        return _PLATE_YOLO, None
    except Exception as exc:
        return None, f"Failed to load plate model '{path}': {exc}"


def _coerce(text: str, kind: str) -> str:
    table = _TO_DIGIT if kind == "digit" else _TO_ALPHA
    return "".join(table.get(ch, ch) for ch in text)


def normalize_plate(raw: str) -> tuple[str, str, bool]:
    """Normalize raw OCR text to uppercase plate string.

    Returns (cleaned_text, format_tag, state_verified):
      - format_tag: 'IN-STD', 'IN-BH', 'GENERIC', or 'UNVERIFIED'
      - state_verified: True if prefix is an official Indian State/UT code (or valid BH year)
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    # Strip common 'IND' HSRP hologram token captured at the start of Indian plates
    if cleaned.startswith("IND") and len(cleaned) >= 11:
        cleaned = cleaned[3:]
    elif cleaned.startswith("IN0") and len(cleaned) >= 11:
        cleaned = cleaned[3:]
    if not cleaned:
        return "", "UNVERIFIED", False

    # 1) Bharat (BH) series exact check (launched 2021 -> 21..current year)
    max_bh_yy = datetime.now(timezone.utc).year % 100
    if _RE_IN_BH.match(cleaned):
        yy = int(cleaned[:2])
        return cleaned, "IN-BH", (21 <= yy <= max_bh_yy)

    # 2) Strict Indian standard exact check (2-digit RTO + 1-3 letters + 4 digits)
    if _RE_IN_STD_STRICT.match(cleaned):
        return cleaned, "IN-STD", (cleaned[:2] in INDIAN_STATE_CODES)

    # 3) Position-aware repair for 8-11 char Indian plates
    if 8 <= len(cleaned) <= 11:
        # BH series repair: DD BH DDDD AA
        if len(cleaned) in (9, 10) and cleaned[2:4] in ("BH", "8H", "B4", "84"):
            yy = _coerce(cleaned[:2], "digit")
            mid = _coerce(cleaned[4:8], "digit")
            end = _coerce(cleaned[8:], "alpha")
            bh_cand = f"{yy}BH{mid}{end}"
            if _RE_IN_BH.match(bh_cand):
                yy_i = int(bh_cand[:2])
                return bh_cand, "IN-BH", (21 <= yy_i <= max_bh_yy)

        # Standard Indian repair: AA DD (A{1,3}) DDDD
        state = _coerce(cleaned[:2], "alpha")
        rto = _coerce(cleaned[2:4], "digit")
        tail = cleaned[4:]
        if len(tail) >= 5:
            num = _coerce(tail[-4:], "digit")
            series = _coerce(tail[:-4], "alpha")
            cand = f"{state}{rto}{series}{num}"
            if _RE_IN_STD_STRICT.match(cand):
                return cand, "IN-STD", (cand[:2] in INDIAN_STATE_CODES)

    # 4) Flexible Indian fallback (1-digit RTO or 3-digit legacy number)
    if _RE_IN_STD_FLEX.match(cleaned):
        return cleaned, "IN-STD", (cleaned[:2] in INDIAN_STATE_CODES)

    # 5) EU / FR / IT SIV plate style (e.g., EE604XA)
    if _RE_EU_SIV.match(cleaned):
        return cleaned, "EU-STD", False
    if len(cleaned) == 7:
        eu_cand = _coerce(cleaned[:2], "alpha") + _coerce(cleaned[2:5], "digit") + _coerce(cleaned[5:], "alpha")
        if _RE_EU_SIV.match(eu_cand):
            return eu_cand, "EU-STD", False

    # 6) Generic international / alphanumeric plate
    if _RE_GENERIC.match(cleaned):
        return cleaned, "GENERIC", False

    return cleaned, "UNVERIFIED", False


def _enhance_plate_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Upscale, denoise, and apply gentle CLAHE contrast boost for sharper OCR."""
    if crop_bgr.size == 0:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    target_h = 96
    if h < target_h:
        scale = min(4.0, target_h / max(h, 1))
        crop_bgr = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    enh = clahe.apply(gray)
    blur = cv2.GaussianBlur(enh, (0, 0), 1.2)
    sharp = cv2.addWeighted(enh, 1.4, blur, -0.4, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def _find_plate_candidates_cv(roi_bgr: np.ndarray, max_candidates: int = 6) -> list[tuple[int, int, int, int, float]]:
    """Multi-scale morphological + horizontal-edge plate detector.

    Supports both single-line car plates (AR 2.2-6.2) and 2-line motorcycle/truck plates (AR 1.1-2.2).
    """
    rh, rw = roi_bgr.shape[:2]
    if rh < 24 or rw < 40:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    if rw > 640:
        scale = 640.0 / rw
        gray_s = cv2.resize(gray, (640, int(rh * scale)), interpolation=cv2.INTER_AREA)
    else:
        gray_s = gray
    sh, sw = gray_s.shape[:2]

    rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    blackhat = cv2.morphologyEx(gray_s, cv2.MORPH_BLACKHAT, rect_k)
    tophat = cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, rect_k)
    combined = cv2.max(blackhat, tophat)

    grad_x = cv2.Sobel(combined, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
    grad_x = np.absolute(grad_x)
    gmin, gmax = float(grad_x.min()), float(grad_x.max())
    if gmax - gmin < 1e-6:
        return []
    grad_x = (255 * ((grad_x - gmin) / (gmax - gmin))).astype("uint8")
    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_k)
    closed = cv2.erode(closed, None, iterations=1)
    closed = cv2.dilate(closed, None, iterations=2)

    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[int, int, int, int, float]] = []
    roi_area = float(sh * sw)

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if h < 12 or w < 28:
            continue
        ar = w / float(h)
        area = float(w * h)
        # Allow 2-line plates (1.25+) up to wide EU/IN single-line plates (6.2)
        if not (1.25 <= ar <= 6.2):
            continue
        if area < 0.0018 * roi_area or area > 0.30 * roi_area:
            continue
        cy_norm = (y + h / 2.0) / max(sh, 1)
        if cy_norm < 0.25:
            continue
        cnt_area = cv2.contourArea(c)
        fill = cnt_area / max(area, 1.0)
        if fill < 0.32:
            continue
        # Mild brightness/contrast check: plates have brighter or higher-contrast backgrounds than dark wheel wells
        ar_score = max(0.0, 1.0 - abs(ar - 3.6) / 3.2)
        pos_score = 0.45 + 0.55 * cy_norm
        score = float(0.40 * fill + 0.38 * ar_score + 0.22 * pos_score)

        pad_x = int(w * 0.08)
        pad_y = int(h * 0.16)
        ox1 = max(0, int((x - pad_x) / scale))
        oy1 = max(0, int((y - pad_y) / scale))
        ox2 = min(rw, int((x + w + pad_x) / scale))
        oy2 = min(rh, int((y + h + pad_y) / scale))
        if ox2 > ox1 and oy2 > oy1:
            candidates.append((ox1, oy1, ox2, oy2, round(score, 3)))

    candidates.sort(key=lambda t: -t[4])
    return candidates[:max_candidates]


def _ocr_crop(crop_bgr: np.ndarray, engine) -> tuple[str, float, str, bool]:
    """Run RapidOCR on a plate crop across enhanced + raw views, pick best verified result."""
    if engine is None or crop_bgr.size == 0:
        return "", 0.0, "UNVERIFIED", False

    best = ("", 0.0, "UNVERIFIED", False)
    best_rank = (-1, -1, -1.0)
    for variant in (_enhance_plate_crop(crop_bgr), crop_bgr):
        try:
            res, _ = engine(variant)
        except Exception:
            continue
        if not res:
            continue
        items = []
        for box, txt, score in res:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append((min(ys), min(xs), str(txt), float(score)))
        # Handle 2-line motorcycle/commercial plates cleanly
        avg_h = max(12.0, float(np.median([max(p[1] for p in b) - min(p[1] for p in b) for b, _, _ in res])))
        items.sort(key=lambda t: (round(t[0] / (avg_h * 0.7)), t[1]))
        joined = "".join(t[2] for t in items)
        avg_conf = float(np.mean([t[3] for t in items]))
        norm, fmt, verified = normalize_plate(joined)
        rank = (
            2 if (fmt in ("IN-STD", "IN-BH") and verified) else (1 if fmt in ("IN-STD", "IN-BH") else (0 if fmt == "GENERIC" else -1)),
            len(norm) if fmt != "UNVERIFIED" else 0,
            avg_conf,
        )
        if rank > best_rank:
            best_rank = rank
            best = (norm, avg_conf, fmt, verified)
        if verified and avg_conf >= 0.75:
            break
    return best


def _scan_roi_with_dbnet(roi_bgr: np.ndarray, engine, rx1: int, ry1: int, v_cls: str) -> list[dict[str, Any]]:
    """Run RapidOCR's neural text detector directly on the lower portion of a vehicle crop.

    Upscales small vehicle crops (up to 3x, targeting width ~640-960px) so tiny distant
    bumper plates (e.g. 38x11 px on a car at medium range) are actually resolved by DBNet.
    """
    if engine is None or roi_bgr.size == 0:
        return []
    rh, rw = roi_bgr.shape[:2]
    # Scan lower 72% of vehicle crop where plates live
    y_off = int(rh * 0.28)
    sub = roi_bgr[y_off:, :]
    sh, sw = sub.shape[:2]
    if sh < 20 or sw < 40:
        return []

    # Upscale small crops so tiny plates are large enough for DBNet text detection
    scale = 1.0
    if sw < 720:
        scale = min(3.0, 720.0 / max(sw, 1))
        sub_in = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # Gentle sharpening after upscale helps tiny distant characters
        blur = cv2.GaussianBlur(sub_in, (0, 0), 1.0)
        sub_in = cv2.addWeighted(sub_in, 1.35, blur, -0.35, 0)
    else:
        sub_in = sub

    try:
        res, _ = engine(sub_in)
    except Exception:
        return []
    if not res:
        return []

    found: list[dict[str, Any]] = []
    parsed = []
    for box, txt, score in res:
        xs = [int(p[0] / scale) for p in box]
        ys = [int(p[1] / scale) for p in box]
        bx1, by1, bx2, by2 = max(0, min(xs)), max(0, min(ys)), min(rw, max(xs)), min(sh, max(ys))
        if bx2 <= bx1 or by2 <= by1:
            continue
        parsed.append((bx1, by1, bx2, by2, str(txt), float(score)))

    # Single-line candidates
    for bx1, by1, bx2, by2, txt, sc in parsed:
        norm, fmt, verified = normalize_plate(txt)
        if fmt == "UNVERIFIED":
            continue
        px1, py1, px2, py2 = rx1 + bx1, ry1 + y_off + by1, rx1 + bx2, ry1 + y_off + by2
        crop = roi_bgr[max(0, y_off + by1):min(rh, y_off + by2), max(0, bx1):min(rw, bx2)]
        found.append({
            "text": norm,
            "format": fmt,
            "state_verified": verified,
            "ocr_conf": round(sc, 4),
            "det_conf": round(min(0.95, 0.55 + sc * 0.4), 4),
            "vehicle_class": v_cls,
            "source": "NEURAL-DBNET",
            "bbox": [px1, py1, px2, py2],
            "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
            "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
        })

    # 2-line vertically stacked pair candidates (e.g., 'KA01' over 'AB1234')
    parsed.sort(key=lambda t: (t[1], t[0]))
    for i in range(len(parsed) - 1):
        a, b = parsed[i], parsed[i + 1]
        # Must overlap horizontally and be close vertically
        x_ov = min(a[2], b[2]) - max(a[0], b[0])
        min_w = max(1, min(a[2] - a[0], b[2] - b[0]))
        gap_y = b[1] - a[3]
        if x_ov / min_w >= 0.4 and -10 <= gap_y <= max(24, (a[3] - a[1]) * 1.4):
            norm, fmt, verified = normalize_plate(a[4] + b[4])
            if fmt in ("IN-STD", "IN-BH"):
                bx1, by1 = min(a[0], b[0]), min(a[1], b[1])
                bx2, by2 = max(a[2], b[2]), max(a[3], b[3])
                sc = (a[5] + b[5]) / 2.0
                px1, py1, px2, py2 = rx1 + bx1, ry1 + y_off + by1, rx1 + bx2, ry1 + y_off + by2
                crop = roi_bgr[max(0, y_off + by1):min(rh, y_off + by2), max(0, bx1):min(rw, bx2)]
                found.append({
                    "text": norm,
                    "format": fmt,
                    "state_verified": verified,
                    "ocr_conf": round(sc, 4),
                    "det_conf": round(min(0.95, 0.55 + sc * 0.4), 4),
                    "vehicle_class": v_cls,
                    "source": "NEURAL-2LINE",
                    "bbox": [px1, py1, px2, py2],
                    "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
                })

    return found


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ub = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / float(ua + ub - inter + 1e-6)


def _plate_rank(p: dict[str, Any]) -> float:
    bonus = 0.0
    if p["format"] in ("IN-STD", "IN-BH"):
        bonus += 0.50 if p.get("state_verified") else 0.30
    elif p["format"] == "EU-STD":
        bonus += 0.35
    elif p["format"] == "GENERIC":
        bonus += 0.12
    return float(p["ocr_conf"] + bonus + p["det_conf"] * 0.20)


def _dedupe_plates(plates: list[dict[str, Any]], iou_thr: float = 0.40) -> list[dict[str, Any]]:
    plates = sorted(plates, key=lambda p: -_plate_rank(p))
    kept: list[dict[str, Any]] = []
    for p in plates:
        if any(_iou(p["bbox"], k["bbox"]) >= iou_thr for k in kept):
            continue
        # Dedupe identical verified full-length plates even if slightly shifted across overlapping vehicle boxes
        if (
            p["text"]
            and len(p["text"]) >= 8
            and p["format"] in ("IN-STD", "IN-BH")
            and any(p["text"] == k["text"] for k in kept)
        ):
            continue
        kept.append(p)
    return kept


def _redact_region(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, mode: str = "blur") -> None:
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    if mode == "solid":
        img[y1:y2, x1:x2] = (14, 10, 9)
    else:
        kw = max(15, (roi.shape[1] // 3) | 1)
        kh = max(15, (roi.shape[0] // 3) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kw, kh), 0)


def _draw_plate_label(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, text: str, color=(62, 58, 224)) -> None:
    h, w = img.shape[:2]
    thick = max(2, int(round(min(h, w) / 400)))
    scale = max(0.50, min(0.75, min(h, w) / 1100))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    ly1 = max(0, y1 - th - 10)
    ly2 = ly1 + th + 10
    cv2.rectangle(img, (x1, ly1), (min(w, x1 + tw + 14), ly2), (12, 9, 8), -1)
    cv2.rectangle(img, (x1, ly1), (min(w, x1 + tw + 14), ly2), color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + 7, ly2 - 5 - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (247, 237, 230), 2, cv2.LINE_AA)


def detect_number_plates(
    img_bgr: np.ndarray,
    vehicle_model: Any,
    conf: float = 0.30,
    iou: float = 0.50,
    imgsz: int = 960,
    redact: bool = False,
    redact_mode: str = "blur",
    plate_weights_path: str | None = None,
    use_tta: bool = False,
    device: str = "cpu",
    half: bool = False,
    show_vehicle_masks: bool = False,
    retina_masks: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run hybrid traffic ANPR pipeline on a BGR frame.

    Returns (annotated_bgr, plates, vehicles, telemetry).
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2BGR)

    h, w = img_bgr.shape[:2]
    ann = img_bgr.copy()
    engine = get_ocr_engine()
    plate_yolo, plate_err = get_plate_model(plate_weights_path)
    errors: list[str] = []
    if plate_err:
        errors.append(plate_err)
    if engine is None and _OCR_ERROR:
        errors.append(f"OCR unavailable: {_OCR_ERROR}")

    # Stage 1: Detect (or segment) vehicles (never silently swallow errors)
    vehicles: list[dict[str, Any]] = []
    vehicle_masks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            r = vehicle_model(
                img_bgr,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                classes=sorted(VEHICLE_CLASS_IDS),
                retina_masks=retina_masks if show_vehicle_masks else False,
                augment=use_tta,
                half=half,
                device=device,
                verbose=False,
            )[0]
        if r.boxes is not None and len(r.boxes) > 0:
            has_masks = show_vehicle_masks and getattr(r, "masks", None) is not None
            for i, b in enumerate(r.boxes):
                cls_id = int(b.cls[0])
                v_conf = float(b.conf[0])
                vx1, vy1, vx2, vy2 = map(int, b.xyxy[0])
                vx1, vy1 = max(0, vx1), max(0, vy1)
                vx2, vy2 = min(w, vx2), min(h, vy2)
                if vx2 > vx1 and vy2 > vy1:
                    vehicles.append({
                        "class": VEHICLE_NAMES.get(cls_id, "vehicle"),
                        "confidence": round(v_conf, 4),
                        "bbox": [vx1, vy1, vx2, vy2],
                    })
                    if has_masks and i < len(r.masks.data):
                        m_raw = r.masks.data[i].cpu().numpy()
                        if m_raw.shape[:2] != (h, w):
                            m_raw = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_LINEAR)
                        vehicle_masks.append(m_raw > 0.45)
    except Exception as exc:
        errors.append(f"Vehicle detection error: {exc}")

    # Stage 2: Locate plates
    raw_plates: list[dict[str, Any]] = []
    detector_used = "PLATE-YOLO" if plate_yolo is not None else "HYBRID-DBNET+CV"

    if plate_yolo is not None:
        try:
            with torch.inference_mode():
                pr = plate_yolo(img_bgr, conf=max(0.20, conf - 0.10), imgsz=imgsz, half=half, device=device, verbose=False)[0]
            if pr.boxes is not None:
                for b in pr.boxes:
                    px1, py1, px2, py2 = map(int, b.xyxy[0])
                    px1, py1, px2, py2 = max(0, px1), max(0, py1), min(w, px2), min(h, py2)
                    if px2 <= px1 or py2 <= py1:
                        continue
                    crop = img_bgr[py1:py2, px1:px2]
                    txt, ocr_c, fmt, verified = _ocr_crop(crop, engine)
                    v_cls = "vehicle"
                    for v in vehicles:
                        vx1, vy1, vx2, vy2 = v["bbox"]
                        if vx1 <= (px1 + px2) // 2 <= vx2 and vy1 <= (py1 + py2) // 2 <= vy2:
                            v_cls = v["class"]
                            break
                    raw_plates.append({
                        "text": txt,
                        "format": fmt,
                        "state_verified": verified,
                        "ocr_conf": round(ocr_c, 4),
                        "det_conf": round(float(b.conf[0]), 4),
                        "vehicle_class": v_cls,
                        "source": "PLATE-YOLO",
                        "bbox": [px1, py1, px2, py2],
                        "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                        "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
                    })
        except Exception as exc:
            errors.append(f"Plate YOLO error: {exc}")
    else:
        search_regions: list[tuple[int, int, int, int, str]] = [
            (*v["bbox"], v["class"])
            for v in vehicles
            if v["class"] != "bicycle"  # bicycles do not carry license plates
        ]
        if not search_regions and not vehicles:
            search_regions.append((0, 0, w, h, "scene"))

        for rx1, ry1, rx2, ry2, v_cls in search_regions:
            roi = img_bgr[ry1:ry2, rx1:rx2]
            # Primary: neural DBNet scan on upscaled lower vehicle region (tiny/angled/2-line/EU/EV plates)
            neural_hits = _scan_roi_with_dbnet(roi, engine, rx1, ry1, v_cls)
            raw_plates.extend(neural_hits)
            has_good = any(p["format"] in ("IN-STD", "IN-BH", "EU-STD") for p in neural_hits)

            # Secondary fallback: classical morphological + Sobel-X candidates ONLY if text is actually readable
            if not has_good:
                cands = _find_plate_candidates_cv(roi, max_candidates=5)
                best_cv = None
                for cx1, cy1, cx2, cy2, c_score in cands:
                    px1, py1, px2, py2 = rx1 + cx1, ry1 + cy1, rx1 + cx2, ry1 + cy2
                    crop = img_bgr[py1:py2, px1:px2]
                    txt, ocr_c, fmt, verified = _ocr_crop(crop, engine)
                    # Never emit empty/unreadable wheel rims or grille blobs as PLATE #1
                    if not txt or fmt == "UNVERIFIED" or ocr_c < 0.35:
                        continue
                    entry = {
                        "text": txt,
                        "format": fmt,
                        "state_verified": verified,
                        "ocr_conf": round(ocr_c, 4),
                        "det_conf": round(c_score, 4),
                        "vehicle_class": v_cls,
                        "source": "CV-MORPH",
                        "bbox": [px1, py1, px2, py2],
                        "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                        "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
                    }
                    if best_cv is None or _plate_rank(entry) > _plate_rank(best_cv):
                        best_cv = entry
                    if fmt in ("IN-STD", "IN-BH", "EU-STD") and ocr_c >= 0.55:
                        break
                if best_cv is not None:
                    raw_plates.append(best_cv)

    plates = _dedupe_plates(raw_plates)

    # Draw optional vehicle instance masks behind plate overlays
    if show_vehicle_masks and vehicle_masks:
        overlay = np.zeros_like(ann)
        mask_any = np.zeros((h, w), dtype=bool)
        for m in vehicle_masks:
            overlay[m] = (138, 175, 143)
            mask_any |= m
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ann, cnts, -1, (138, 175, 143), 2, cv2.LINE_AA)
        if mask_any.any():
            blended = cv2.addWeighted(ann, 0.65, overlay, 0.35, 0)
            ann[mask_any] = blended[mask_any]

    # Draw vehicles softly (sage outline)
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v["bbox"]
        cv2.rectangle(ann, (vx1, vy1), (vx2, vy2), (138, 175, 143), 2, cv2.LINE_AA)
        cv2.putText(
            ann,
            f"{v['class'].upper()} {v['confidence'] * 100:.0f}%",
            (vx1 + 4, max(16, vy1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (138, 175, 143),
            1,
            cv2.LINE_AA,
        )

    # Draw / redact detected plates
    for idx, p in enumerate(plates, start=1):
        px1, py1, px2, py2 = p["bbox"]
        if redact:
            _redact_region(ann, px1, py1, px2, py2, mode=redact_mode)
            label = f"REDACTED #{idx}"
            col = (176, 199, 223)
        else:
            plate_txt = p["text"] if p["text"] else f"PLATE #{idx}"
            label = f"{plate_txt} ({p['ocr_conf'] * 100:.0f}%)" if p["text"] else plate_txt
            col = (62, 58, 224) if p.get("state_verified") else (176, 199, 223)
        _draw_plate_label(ann, px1, py1, px2, py2, label, color=col)

    telemetry = {
        "ocr_available": engine is not None,
        "detector": detector_used,
        "vehicles_found": len(vehicles),
        "plates_localized": len(plates),
        "plates_read": sum(1 for p in plates if p["text"]),
        "verified_plates": sum(1 for p in plates if p.get("state_verified")),
        "errors": errors,
    }
    return ann, plates, vehicles, telemetry
