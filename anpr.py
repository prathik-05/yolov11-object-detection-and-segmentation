"""ANPR — Automatic Number Plate Recognition & Confidential Traffic Intelligence.

Designed for fully local, zero-cloud-retention inference on CPU/GPU containers:
- Stage 1: Vehicle localization via loaded YOLO model (car, motorcycle, bus, truck, bicycle).
- Stage 2: Plate localization via optional dedicated YOLO plate weights (PLATE_MODEL_PATH)
           OR multi-scale morphological + gradient plate candidate detector.
- Stage 3: Fast on-device OCR via RapidOCR (ONNXRuntime) with position-aware plate
           normalization (Indian standard, BH series, and generic alphanumeric formats).
- Audit:   SHA-256 evidence digest + UTC ISO timestamp + optional plate redaction/blur.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

# COCO vehicle class IDs
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck
VEHICLE_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Position-aware OCR character correction maps
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}

# Indian standard: AA00AA0000 or AA00A0000 (1-2 letters after RTO code)
_RE_IN_STD = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}$")
# Indian Bharat (BH) series: 22BH1234AA
_RE_IN_BH = re.compile(r"^\d{2}BH\d{4}[A-HJ-NP-Z]{1,2}$")
# Generic alphanumeric plate (5-12 chars with at least 1 letter and 1 digit)
_RE_GENERIC = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{5,12}$")

_OCR_ENGINE: Any = None
_OCR_TRIED = False
_PLATE_YOLO: Any = None
_PLATE_YOLO_PATH: str | None = None


def compute_sha256(raw_bytes: bytes) -> str:
    """Return hex SHA-256 digest of uploaded evidence bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_ocr_engine():
    """Lazily initialize RapidOCR (ONNXRuntime). Returns None if unavailable."""
    global _OCR_ENGINE, _OCR_TRIED
    if _OCR_TRIED:
        return _OCR_ENGINE
    _OCR_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    except Exception:
        _OCR_ENGINE = None
    return _OCR_ENGINE


def has_ocr() -> bool:
    return get_ocr_engine() is not None


def get_plate_model(weights_path: str | None = None):
    """Optionally load a dedicated YOLO license-plate detector (.pt / .onnx)."""
    global _PLATE_YOLO, _PLATE_YOLO_PATH
    path = (weights_path or os.getenv("PLATE_MODEL_PATH", "")).strip()
    if not path or not os.path.exists(path):
        return None
    if _PLATE_YOLO is not None and _PLATE_YOLO_PATH == path:
        return _PLATE_YOLO
    try:
        from ultralytics import YOLO

        _PLATE_YOLO = YOLO(path)
        _PLATE_YOLO_PATH = path
        return _PLATE_YOLO
    except Exception:
        return None


def _coerce_segment(text: str, kind: str) -> str:
    table = _TO_DIGIT if kind == "digit" else _TO_ALPHA
    return "".join(table.get(ch, ch) for ch in text)


def normalize_plate(raw: str) -> tuple[str, str]:
    """Normalize raw OCR text to uppercase plate string and classify its format.

    Returns (cleaned_text, format_tag) where format_tag is one of:
    'IN-STD', 'IN-BH', 'GENERIC', or 'UNVERIFIED'.
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    # Strip common 'IND' hologram prefix captured on HSRP plates
    if cleaned.startswith("IND") and len(cleaned) >= 11:
        cleaned = cleaned[3:]
    if not cleaned:
        return "", "UNVERIFIED"

    # Direct match (prefer 2-digit RTO code before 1-digit fallback)
    if _RE_IN_BH.match(cleaned):
        return cleaned, "IN-BH"
    if re.match(r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$", cleaned):
        return cleaned, "IN-STD"

    # Position-aware repair for 9-11 char Indian plates: AA DD (A{1,3}) DDDD
    if 8 <= len(cleaned) <= 11:
        # BH series repair: DD BH DDDD AA
        if len(cleaned) in (9, 10) and cleaned[2:4] in ("BH", "8H", "B4"):
            yy = _coerce_segment(cleaned[:2], "digit")
            mid = _coerce_segment(cleaned[4:8], "digit")
            end = _coerce_segment(cleaned[8:], "alpha")
            bh_cand = f"{yy}BH{mid}{end}"
            if _RE_IN_BH.match(bh_cand):
                return bh_cand, "IN-BH"
        state = _coerce_segment(cleaned[:2], "alpha")
        rto = _coerce_segment(cleaned[2:4], "digit")
        tail = cleaned[4:]
        if len(tail) >= 5:
            num = _coerce_segment(tail[-4:], "digit")
            series = _coerce_segment(tail[:-4], "alpha")
            candidate = f"{state}{rto}{series}{num}"
            if _RE_IN_STD.match(candidate):
                return candidate, "IN-STD"

    if _RE_IN_STD.match(cleaned):
        return cleaned, "IN-STD"

    if _RE_GENERIC.match(cleaned):
        return cleaned, "GENERIC"
    return cleaned, "UNVERIFIED"


def _enhance_plate_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Upscale, denoise, and apply CLAHE contrast boost for sharper OCR."""
    if crop_bgr.size == 0:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    target_h = 96
    if h < target_h:
        scale = target_h / max(h, 1)
        crop_bgr = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # Mild unsharp mask
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
    sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def _find_plate_candidates_cv(roi_bgr: np.ndarray, max_candidates: int = 5) -> list[tuple[int, int, int, int, float]]:
    """Multi-scale morphological + horizontal-edge plate candidate detector.

    Returns list of (x1, y1, x2, y2, score) relative to roi_bgr.
    """
    rh, rw = roi_bgr.shape[:2]
    if rh < 24 or rw < 48:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    # Resize for consistent morphology kernel sizing on high-res crops
    scale = 1.0
    if rw > 640:
        scale = 640.0 / rw
        gray_s = cv2.resize(gray, (640, int(rh * scale)), interpolation=cv2.INTER_AREA)
    else:
        gray_s = gray
    sh, sw = gray_s.shape[:2]

    # Emphasize dark characters on bright plate background
    rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    blackhat = cv2.morphologyEx(gray_s, cv2.MORPH_BLACKHAT, rect_k)

    # Also capture bright characters on dark/yellow plates via top-hat
    tophat = cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, rect_k)
    combined = cv2.max(blackhat, tophat)

    # Horizontal gradient highlights vertical character strokes
    grad_x = cv2.Sobel(combined, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
    grad_x = np.absolute(grad_x)
    gmin, gmax = float(grad_x.min()), float(grad_x.max())
    if gmax - gmin < 1e-6:
        return []
    grad_x = (255 * ((grad_x - gmin) / (gmax - gmin))).astype("uint8")

    grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
    _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_k)
    closed = cv2.erode(closed, None, iterations=1)
    closed = cv2.dilate(closed, None, iterations=2)

    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[int, int, int, int, float]] = []
    roi_area = float(sh * sw)

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if h < 12 or w < 36:
            continue
        ar = w / float(h)
        area = float(w * h)
        if not (1.6 <= ar <= 6.2):
            continue
        if area < 0.002 * roi_area or area > 0.35 * roi_area:
            continue
        # License plates usually sit in the lower 80% of a vehicle crop
        cy_norm = (y + h / 2.0) / max(sh, 1)
        if cy_norm < 0.22:
            continue
        cnt_area = cv2.contourArea(c)
        fill = cnt_area / max(area, 1.0)
        if fill < 0.32:
            continue
        # Favor classic plate aspect ratios (~3.2 - 4.8) and lower-center position
        ar_score = max(0.0, 1.0 - abs(ar - 3.6) / 3.2)
        pos_score = 0.5 + 0.5 * cy_norm
        score = float(0.45 * fill + 0.35 * ar_score + 0.20 * pos_score)

        # Pad slightly for clean OCR margins
        pad_x = int(w * 0.06)
        pad_y = int(h * 0.14)
        ox1 = max(0, int((x - pad_x) / scale))
        oy1 = max(0, int((y - pad_y) / scale))
        ox2 = min(rw, int((x + w + pad_x) / scale))
        oy2 = min(rh, int((y + h + pad_y) / scale))
        if ox2 > ox1 and oy2 > oy1:
            candidates.append((ox1, oy1, ox2, oy2, round(score, 3)))

    candidates.sort(key=lambda t: -t[4])
    return candidates[:max_candidates]


def _ocr_crop(crop_bgr: np.ndarray, engine) -> tuple[str, float, str]:
    """Run RapidOCR on a plate crop. Returns (normalized_text, conf, format_tag)."""
    if engine is None or crop_bgr.size == 0:
        return "", 0.0, "UNVERIFIED"
    enh = _enhance_plate_crop(crop_bgr)
    res, _ = engine(enh)
    if not res:
        # Retry on raw crop if enhanced yields nothing
        res, _ = engine(crop_bgr)
    if not res:
        return "", 0.0, "UNVERIFIED"
    # Sort left-to-right, top-to-bottom (handles 2-line motorcycle/truck plates)
    items = []
    for box, txt, score in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((min(ys), min(xs), str(txt), float(score)))
    items.sort(key=lambda t: (round(t[0] / 28.0), t[1]))
    joined = "".join(t[2] for t in items)
    avg_conf = float(np.mean([t[3] for t in items]))
    norm, fmt = normalize_plate(joined)
    return norm, avg_conf, fmt


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    ub = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / float(ua + ub - inter + 1e-6)


def _dedupe_plates(plates: list[dict[str, Any]], iou_thr: float = 0.45) -> list[dict[str, Any]]:
    plates = sorted(plates, key=lambda p: -(p["ocr_conf"] + (0.35 if p["format"] in ("IN-STD", "IN-BH") else 0.0) + p["det_conf"] * 0.25))
    kept: list[dict[str, Any]] = []
    for p in plates:
        if any(_iou(p["bbox"], k["bbox"]) >= iou_thr for k in kept):
            continue
        if p["text"] and any(p["text"] == k["text"] for k in kept):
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
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run full traffic ANPR pipeline on a BGR frame.

    Returns (annotated_bgr, plates, vehicles, telemetry).
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2BGR)

    h, w = img_bgr.shape[:2]
    ann = img_bgr.copy()
    engine = get_ocr_engine()
    plate_yolo = get_plate_model(plate_weights_path)

    # Stage 1: Detect vehicles
    vehicles: list[dict[str, Any]] = []
    try:
        r = vehicle_model(
            img_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            classes=sorted(VEHICLE_CLASS_IDS),
            augment=use_tta,
            verbose=False,
        )[0]
        if r.boxes is not None and len(r.boxes) > 0:
            for b in r.boxes:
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
    except Exception:
        pass

    # Stage 2: Locate plates (dedicated YOLO plate model OR CV multi-scale detector)
    raw_plates: list[dict[str, Any]] = []
    detector_used = "PLATE-YOLO" if plate_yolo is not None else "CV-HYBRID"

    if plate_yolo is not None:
        pr = plate_yolo(img_bgr, conf=max(0.20, conf - 0.10), imgsz=imgsz, verbose=False)[0]
        if pr.boxes is not None:
            for b in pr.boxes:
                px1, py1, px2, py2 = map(int, b.xyxy[0])
                px1, py1, px2, py2 = max(0, px1), max(0, py1), min(w, px2), min(h, py2)
                if px2 <= px1 or py2 <= py1:
                    continue
                crop = img_bgr[py1:py2, px1:px2]
                txt, ocr_c, fmt = _ocr_crop(crop, engine)
                # Match parent vehicle
                v_cls = "vehicle"
                for v in vehicles:
                    vx1, vy1, vx2, vy2 = v["bbox"]
                    if vx1 <= (px1 + px2) // 2 <= vx2 and vy1 <= (py1 + py2) // 2 <= vy2:
                        v_cls = v["class"]
                        break
                raw_plates.append({
                    "text": txt,
                    "format": fmt,
                    "ocr_conf": round(ocr_c, 4),
                    "det_conf": round(float(b.conf[0]), 4),
                    "vehicle_class": v_cls,
                    "bbox": [px1, py1, px2, py2],
                    "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
                })
    else:
        search_regions: list[tuple[int, int, int, int, str]] = [
            (*v["bbox"], v["class"]) for v in vehicles
        ]
        # Always include full-frame fallback if no vehicles found (close-up plate photos)
        if not search_regions:
            search_regions.append((0, 0, w, h, "scene"))

        for rx1, ry1, rx2, ry2, v_cls in search_regions:
            roi = img_bgr[ry1:ry2, rx1:rx2]
            cands = _find_plate_candidates_cv(roi, max_candidates=4)
            best_for_vehicle = None
            for cx1, cy1, cx2, cy2, c_score in cands:
                px1, py1, px2, py2 = rx1 + cx1, ry1 + cy1, rx1 + cx2, ry1 + cy2
                crop = img_bgr[py1:py2, px1:px2]
                txt, ocr_c, fmt = _ocr_crop(crop, engine)
                entry = {
                    "text": txt,
                    "format": fmt,
                    "ocr_conf": round(ocr_c, 4),
                    "det_conf": round(c_score, 4),
                    "vehicle_class": v_cls,
                    "bbox": [px1, py1, px2, py2],
                    "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    "enh_rgb": cv2.cvtColor(_enhance_plate_crop(crop), cv2.COLOR_BGR2RGB),
                }
                if fmt in ("IN-STD", "IN-BH") and ocr_c >= 0.45:
                    best_for_vehicle = entry
                    break
                if best_for_vehicle is None or (
                    (1 if fmt != "UNVERIFIED" else 0, ocr_c)
                    > (1 if best_for_vehicle["format"] != "UNVERIFIED" else 0, best_for_vehicle["ocr_conf"])
                ):
                    best_for_vehicle = entry
            if best_for_vehicle is not None:
                raw_plates.append(best_for_vehicle)

    plates = _dedupe_plates(raw_plates)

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
            col = (62, 58, 224) if p["format"] in ("IN-STD", "IN-BH") else (176, 199, 223)
        _draw_plate_label(ann, px1, py1, px2, py2, label, color=col)

    telemetry = {
        "ocr_available": engine is not None,
        "detector": detector_used,
        "vehicles_found": len(vehicles),
        "plates_localized": len(plates),
        "plates_read": sum(1 for p in plates if p["text"]),
        "verified_plates": sum(1 for p in plates if p["format"] in ("IN-STD", "IN-BH")),
    }
    return ann, plates, vehicles, telemetry
