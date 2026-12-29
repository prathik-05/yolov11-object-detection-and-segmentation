---
title: VisionAI YOLOv11
emoji: 🎯
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
---

# 🎯 YOLOv11 Real-Time Object Detection & Segmentation

> **Production-grade** AI vision platform built with YOLOv11, OpenCV, and Streamlit.  
> Supports images, videos, and live webcam streams with segmentation masks, confidence tuning, and a polished analytics dashboard.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔍 Detection | YOLOv11-L on all 80 COCO classes, accurate bounding boxes |
| 🧩 Segmentation | Per-instance polygon masks with alpha blending |
| 📸 Image Upload | JPG, PNG, JPEG, WEBP — side-by-side comparison view |
| 🎬 Video Upload | MP4, AVI, MOV — frame-skip control for speed vs accuracy |
| 📷 Webcam | Real-time inference with FPS overlay (local only) |
| ⚙️ Tunable | Confidence, IoU (NMS), and max-detections sliders |
| 📊 Analytics | Per-detection confidence bars, class pills, inference timing |
| 🚀 Production | Cached models, logging, error guards, clean channel handling |

---

## 🧰 Tech Stack

- **Python 3.10+**
- **YOLOv11** (Ultralytics ≥ 8.3)
- **OpenCV** (headless)
- **Streamlit ≥ 1.35**
- **PyTorch ≥ 2.2**
- **Pillow**, **NumPy**

---

## 📁 Project Structure

```
yolov11-object-detection/
├── app-inference.py       ← Main Streamlit app
├── requirements.txt
├── README.md
├── .gitignore
├── yolo11-models/
│   ├── yolo11l.pt         ← Detection model (download separately)
│   └── yolo11l-seg.pt     ← Segmentation model (download separately)
├── input_samples/         ← Test images / videos
└── outputs/               ← Saved results (optional)
```

---

## ⚡ Quick Start

### 1 — Clone

```bash
git clone https://github.com/prathik-05/yolov11-object-detection-and-segmentation.git
cd yolov11-object-detection-and-segmentation
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** install the CUDA-enabled torch first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 3 — Download YOLOv11 models

Place model files inside `yolo11-models/`:

```
yolo11-models/
├── yolo11l.pt
└── yolo11l-seg.pt
```

Download from the [Ultralytics releases](https://github.com/ultralytics/assets/releases) page  
or let Ultralytics auto-download on first run.

### 4 — Run

```bash
streamlit run app-inference.py
```

Open `http://localhost:8501` in your browser.

---

## ⚙️ Configuration (Sidebar)

| Setting | Default | Notes |
|---|---|---|
| Segmentation | Off | Enables mask overlay; uses seg model |
| Confidence Threshold | 0.45 | Raise to reduce false positives |
| IoU (NMS) Threshold | 0.45 | Lower to suppress overlapping boxes |
| Max Detections | 100 | Cap per-frame detections |

---

## 🌐 Deployment

### Streamlit Community Cloud

1. Push this repo to GitHub (public or private)  
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**  
3. Set the main file to `app-inference.py`  
4. Add `yolo11l.pt` and `yolo11l-seg.pt` to your repo *(or use Git LFS for large files)*

> **Note:** Webcam tab is not available on Streamlit Cloud (no camera access).  
> Image and video detection work fully in the cloud.

### Docker (optional)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app-inference.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

---

## 🔮 Roadmap

- [ ] Object tracking (ByteTrack / BotSort)
- [ ] FPS optimisation with frame batching
- [ ] Export detection reports (CSV / JSON)
- [ ] Multi-camera support
- [ ] Advanced analytics dashboard

---

## 👤 Author

**Prathik Salla**  
- GitHub: [@prathik-06](https://github.com/prathik-06)  
- LinkedIn: [linkedin.com/in/prathik-s07](https://www.linkedin.com/in/prathik-s07/)

---

## 📄 License

This project is open-source and intended for educational, research, and learning purposes.  
See [LICENSE](LICENSE) for details.
