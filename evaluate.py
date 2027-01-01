"""Evaluate YOLO26 / YOLOv11 / RF-DETR-Seg on an unseen test set & tune per-class thresholds.

Usage:
  python evaluate.py --model yolo26m-seg.pt --images test/images --labels test/labels
  python evaluate.py --model yolo26m-seg.pt --images test/images --labels test/labels \
      --target-precision 0.95 --target-recall 0.90 --out thresholds.json

Negative images (scenes with none of your target objects) are supported: use an empty .txt label file.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def _iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (ua + ub - inter + 1e-9)


def _load_yolo_labels(label_path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    """Load YOLO box or polygon segmentation labels as (cls_id, [x1,y1,x2,y2])."""
    if not label_path.exists():
        return []
    items = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        vals = [float(x) for x in parts[1:]]
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        else:
            xs = [vals[i] * w for i in range(0, len(vals) - 1, 2)]
            ys = [vals[i] * h for i in range(1, len(vals), 2)]
            box = [min(xs), min(ys), max(xs), max(ys)]
        items.append((cls_id, box))
    return items


def _compute_ap(preds_sorted, num_gt: int, iou_thr: float = 0.50) -> float:
    """All-point interpolated Average Precision (AP@iou_thr)."""
    if num_gt == 0:
        return 1.0 if not preds_sorted else 0.0
    if not preds_sorted:
        return 0.0
    tp = np.zeros(len(preds_sorted), dtype=float)
    fp = np.zeros(len(preds_sorted), dtype=float)
    matched = set()
    for i, (img_id, _score, box, gt_boxes) in enumerate(preds_sorted):
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_boxes):
            if (img_id, j) in matched:
                continue
            v = _iou_xyxy(box, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thr and best_j >= 0:
            matched.add((img_id, best_j))
            tp[i] = 1.0
        else:
            fp[i] = 1.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(num_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _best_threshold_from_pr(preds, num_gt, iou_thr=0.5, min_precision=0.0):
    """Sweep confidence thresholds on PR curve; pick highest-F1 (or highest-recall >= min_precision)."""
    if num_gt == 0:
        return 0.65, 1.0 if not preds else 0.0, 1.0, 0.0
    if not preds:
        return 0.35, 0.0, 0.0, 0.0

    best = (0.35, 0.0, 0.0, 0.0)
    best_score = -1.0
    for thr in np.linspace(0.10, 0.95, 35):
        tp = fp = 0
        matched = set()
        for img_id, score, box, gt_boxes in preds:
            if score < thr:
                continue
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gt_boxes):
                if (img_id, j) in matched:
                    continue
                v = _iou_xyxy(box, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thr and best_j >= 0:
                matched.add((img_id, best_j))
                tp += 1
            else:
                fp += 1
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / num_gt
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if min_precision > 0 and prec >= min_precision:
            metric = rec + 0.01 * f1
        elif min_precision == 0:
            metric = f1
        else:
            continue
        if metric > best_score:
            best_score = metric
            best = (float(round(thr, 2)), float(prec), float(rec), float(f1))
    return best


def main():
    ap = argparse.ArgumentParser(description="Evaluate detector/segmenter and tune per-class thresholds.")
    ap.add_argument("--model", default="yolo26m-seg.pt", help="YOLO weights path or rfdetr-seg-m / rfdetr-seg-l")
    ap.add_argument("--images", required=True, help="Held-out test images directory")
    ap.add_argument("--labels", required=True, help="YOLO format labels directory (empty .txt for negative images)")
    ap.add_argument("--iou", type=float, default=0.50, help="IoU match threshold")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--out", default="thresholds.json", help="Output JSON of optimal per-class thresholds")
    args = ap.parse_args()

    img_dir, lbl_dir = Path(args.images), Path(args.labels)
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not img_paths:
        raise SystemExit(f"No images found in {img_dir}")

    if args.model == "rfdetr-seg-m":
        from rfdetr import RFDETRSegMedium
        model = RFDETRSegMedium()
        is_rf = True
        names = {}
    elif args.model == "rfdetr-seg-l":
        from rfdetr import RFDETRSegLarge
        model = RFDETRSegLarge()
        is_rf = True
        names = {}
    else:
        from ultralytics import YOLO
        model = YOLO(args.model)
        is_rf = False
        names = dict(model.names)

    gt_counts = defaultdict(int)
    per_cls_preds = defaultdict(list)

    for p in img_paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            gt = _load_yolo_labels(lbl_dir / f"{p.stem}.txt", w, h)
            gt_by_cls = defaultdict(list)
            for c, b in gt:
                gt_by_cls[c].append(b)
                gt_counts[c] += 1

            if is_rf:
                sv_det = model.predict(im, threshold=0.10)
                preds = [
                    (int(sv_det.class_id[i]), float(sv_det.confidence[i]), list(map(float, sv_det.xyxy[i])))
                    for i in range(len(sv_det.xyxy))
                ]
            else:
                r = model(str(p), conf=0.10, iou=0.50, imgsz=args.imgsz, verbose=False)[0]
                preds = []
                if r.boxes is not None:
                    for b in r.boxes:
                        preds.append((int(b.cls[0]), float(b.conf[0]), list(map(float, b.xyxy[0]))))

        for c, sc, bx in preds:
            per_cls_preds[c].append((p.name, sc, bx, gt_by_cls.get(c, [])))

    all_classes = sorted(set(gt_counts) | set(per_cls_preds))
    thresholds = {}
    precs, recs, aps = [], [], []
    print(f"\nEvaluation: {args.model} on {len(img_paths)} images @ IoU {args.iou:.2f} (imgsz={args.imgsz})")
    print(f"{'CLASS':<20} {'GT':>5} {'THR':>6} {'AP@50':>7} {'PREC':>7} {'REC':>7} {'F1':>7}")
    print("-" * 66)
    for c in all_classes:
        name = names.get(c, str(c))
        preds_sorted = sorted(per_cls_preds[c], key=lambda x: -x[1])
        ap50 = _compute_ap(preds_sorted, gt_counts[c], iou_thr=args.iou)
        thr, prec, rec, f1 = _best_threshold_from_pr(preds_sorted, gt_counts[c], iou_thr=args.iou)
        thresholds[name.lower()] = thr
        if gt_counts[c] > 0:
            precs.append(prec)
            recs.append(rec)
            aps.append(ap50)
        print(f"{name:<20} {gt_counts[c]:>5} {thr:>6.2f} {ap50*100:>6.1f}% {prec*100:>6.1f}% {rec*100:>6.1f}% {f1*100:>6.1f}%")

    mp = float(np.mean(precs)) if precs else 0.0
    mr = float(np.mean(recs)) if recs else 0.0
    map50 = float(np.mean(aps)) if aps else 0.0
    print("-" * 66)
    print(f"MACRO AVG            mAP@50={map50*100:.1f}%  P={mp*100:.1f}%  R={mr*100:.1f}%")
    ok = mp >= args.target_precision and mr >= args.target_recall
    print(f"TARGET (P>={args.target_precision*100:.0f}%, R>={args.target_recall*100:.0f}%): {'PASS' if ok else 'NOT MET'}")

    Path(args.out).write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print(f"Saved per-class thresholds -> {args.out}")


if __name__ == "__main__":
    main()
