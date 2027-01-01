# Helmet, Number Plate & Triple-Riding Detection (From Scratch)

A modular, full-stack Python project for multi-class motorcycle safety enforcement — **without YOLO, Ultralytics, EasyOCR, Tesseract, or any pretrained backbones/external detectors**.

## What's Included

- **PyTorch (`detector_model.py`)**: From-scratch `CustomGridDetector` (`320×320` RGB → 5 `Conv + BatchNorm + SiLU + MaxPool` stages → `10×10` grid predicting `[obj, tx, ty, w, h]` + 5 class logits: `motorcycle`, `person`, `helmet`, `no_helmet`, `number_plate`).
- **PyTorch (`cnn_model.py`)**: Parameterized `CustomHelmetCNN` reused for optional secondary helmet verification (`best_helmet_cnn.pth`) and 1-channel, 36-class plate character OCR (`best_char_cnn.pth`).
- **Pure NumPy (`gwo.py`)**: `GreyWolfOptimizer` (GWO) used both for helmet CNN tuning (`train_helmet_gwo.py`) and optional detector loss/LR/dropout tuning (`train_detector.py --tune-gwo`).
- **OpenCV (`plate_pipeline.py`)**: Bilateral filter, Canny edges, morphological closing, aspect-ratio plate localization (`1.2–5.5`), and adaptive-threshold row-wise `32×32` character segmentation.
- **Detection & Violation Pipeline (`detection_pipeline.py`)**: Grid decoding, per-class `torchvision.ops.nms(iou_threshold=0.45)`, color-coded bounding boxes for all 5 classes, expanded upward motorcycle association region, **No Helmet** + **Triple Riding (`>2 riders`)** violation checks, plate OCR association, and Indian license plate regex post-processing (`^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$`, fixing `0↔O`, `1↔I`, `8↔B`, `5↔S`, etc.).
- **SQLite Violation Log (`violation_log.py`)**: Persists every detected violation linked to its registration number (`violations.db`) with CSV export.
- **Flask + Dark-Mode UI (`app.py`, `templates/index.html`, `static/`)**: Upload images/videos, inspect color-coded boxes, per-motorcycle violation cards, full plate table, violation log with CSV export, and the GWO convergence curve.

## Project Structure

```text
helmet_plate_detection/
├── requirements.txt
├── gwo.py                  # Pure NumPy Grey Wolf Optimizer
├── cnn_model.py            # Parameterized CustomHelmetCNN + checkpoint helpers
├── detector_model.py       # From-scratch 5-stage CustomGridDetector (320x320 -> 10x10)
├── plate_pipeline.py       # OpenCV plate ROI finder & character segmenter
├── detection_pipeline.py   # Grid decode, per-class NMS, association, regex OCR, drawing
├── violation_log.py        # SQLite violation logger + CSV export
├── train_detector.py       # Multi-part loss trainer (YOLO/COCO, CUDA AMP, --tune-gwo)
├── train_helmet_gwo.py     # Optional secondary helmet CNN trainer with GWO
├── train_char_cnn.py       # 1-channel, 36-class character CNN trainer
├── inference.py            # Single-image / MOG2 video CLI
├── app.py                  # Flask API & dashboard backend
├── templates/index.html
├── static/{style.css,app.js,sample_rider.jpg}
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Training `best_detector.pth` on Kaggle GPU (T4)

1. Create a Kaggle notebook with **Accelerator → GPU T4 x2** (or T4).
2. Upload the project files (`gwo.py`, `cnn_model.py`, `detector_model.py`, `train_detector.py`) or clone your GitHub repo inside Kaggle:
   ```bash
   !git clone https://github.com/priyanshu645/helmet-plate-detection.git
   %cd helmet-plate-detection
   ```
3. Attach a multi-class helmet/motorcycle/plate dataset in **either**:
   - **YOLO `.txt` format** (`images/train` + `labels/train`, `train/images` + `train/labels`, or flat `images/` + `labels/`, with optional `data.yaml`)
   - **COCO JSON format** (`train/_annotations.coco.json` + `valid/_annotations.coco.json`, or a single JSON file — split automatically if needed)
   Class aliases like `motorbike`, `bike`, `rider`, `with_helmet`, `without_helmet`, `license_plate` are automatically mapped to:
   `["motorcycle", "person", "helmet", "no_helmet", "number_plate"]`.
4. Run training (`argparse.parse_known_args()` is used so Kaggle/Jupyter flags never error):
   ```bash
   # Fast baseline training (CUDA AMP enabled automatically on T4)
   !python train_detector.py \
       --data-dir /kaggle/input/<your-dataset-folder> \
       --epochs 50 \
       --batch-size 32 \
       --output best_detector.pth

   # Optional: tune [log10_lr, lambda_box, lambda_noobj, dropout] with GWO first
   !python train_detector.py \
       --data-dir /kaggle/input/<your-dataset-folder> \
       --tune-gwo \
       --wolves 5 --iterations 4 --search-epochs 3 \
       --epochs 50 --batch-size 32 \
       --output best_detector.pth
   ```
5. Download `best_detector.pth` (and optionally `static/gwo_convergence.png` + `static/gwo_results.json`) from Kaggle's `/kaggle/working/` output and place them in your local `helmet_plate_detection/` folder.

## Training Character OCR & Optional Helmet Verifier

```bash
# 1-channel, 36-class OCR model -> best_char_cnn.pth
python train_char_cnn.py

# Optional secondary head verifier -> best_helmet_cnn.pth
python train_helmet_gwo.py
```

## Running the Web Dashboard

```bash
python app.py
```

Open `http://127.0.0.1:5000`. Key endpoints:

- `GET /` — Dark-mode dashboard
- `GET /api/status` — Device, loaded models, violation log count, and GWO plot metadata
- `POST /api/reload-models` — Reload `.pth` checkpoints without restarting
- `POST /predict` — Upload image/video for multi-class detection, association, OCR, and logging
- `GET /api/violations` — Recent SQLite violation log records
- `GET /api/violations/export` — Download `violations_log.csv`
- `POST /api/violations/clear` — Clear stored violations
