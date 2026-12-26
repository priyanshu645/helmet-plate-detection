# Helmet & Number Plate Detection (From Scratch)

A modular, full-stack Python project for detecting motorcycle helmet compliance and reading Indian license plates **without YOLO, Ultralytics, EasyOCR, Tesseract, or any pre-trained object detectors / OCR libraries**.

## Tech Stack

- **PyTorch**: Parameterized `CustomHelmetCNN` reused for both helmet classification (3-channel, 2 classes) and character recognition (1-channel, 36 classes).
- **Pure NumPy**: `GreyWolfOptimizer` (GWO) tracking alpha, beta, and delta wolves with linear decay of `a` from `2` to `0`.
- **OpenCV**: Bilateral filtering, Canny edges, morphological closing, aspect-ratio plate localization (1.2–5.5 for single-line and two-line Indian rear plates), adaptive-threshold character segmentation, and MOG2 background subtraction for video.
- **Flask**: REST upload endpoint (`/predict`) and status API (`/api/status`).
- **HTML / CSS / JS**: Responsive dark-mode dashboard with drag-and-drop uploads, side-by-side comparison, result cards, and GWO convergence visualization.

## Project Structure

```text
helmet_plate_detection/
├── requirements.txt
├── gwo.py                  # Pure NumPy Grey Wolf Optimizer
├── cnn_model.py            # Parameterized CustomHelmetCNN + checkpoint helpers
├── plate_pipeline.py       # OpenCV plate ROI finder & character segmenter
├── train_helmet_gwo.py     # GWO hyperparameter search + 15-epoch helmet CNN training
├── train_char_cnn.py       # 1-channel, 36-class character CNN training
├── inference.py            # Reusable detector class + CLI (--image / --video)
├── app.py                  # Flask backend API & web server
├── templates/
│   └── index.html          # Dark-mode dashboard
├── static/
│   ├── style.css
│   └── app.js
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> CUDA is auto-detected everywhere via `cnn_model.get_device()`, falling back cleanly to CPU when no GPU is present.

## Expected Dataset Layout

Place your training datasets under `data/`:

```text
data/
├── helmet/
│   ├── helmet/         # Rider images wearing a helmet
│   └── no_helmet/      # Rider images without a helmet
└── chars/
    ├── 0/
    ├── 1/
    ├── ...
    ├── 9/
    ├── A/
    ├── ...
    └── Z/
```

## Training the Models

### 1. Helmet Classifier with Grey Wolf Optimization

Runs 5 wolves for 4 iterations (3 fast epochs per wolf) over `[log10_lr, c1, c2, dropout]` using validation loss as fitness, saves the convergence curve to `static/gwo_convergence.png`, then trains the winning architecture for 15 epochs and saves `best_helmet_cnn.pth`.

```bash
python train_helmet_gwo.py
```

Optional CLI overrides:

```bash
python train_helmet_gwo.py --wolves 5 --iterations 4 --search-epochs 3 --final-epochs 15 --img-size 96
```

### 2. Plate Character OCR CNN

Trains the 1-channel, 36-class `CustomHelmetCNN` on `data/chars/` and saves `best_char_cnn.pth`.

```bash
python train_char_cnn.py
```

Optional CLI overrides:

```bash
python train_char_cnn.py --epochs 20 --batch-size 64 --lr 0.001
```

## CLI Inference

```bash
# Single image
python inference.py --image path/to/rider.jpg

# Traffic video (uses MOG2 background subtraction; top 30% head ROI, bottom 30% plate ROI)
python inference.py --video path/to/traffic.mp4
```

Annotated outputs are saved to `outputs/`.

## Running the Web Dashboard

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser. If `best_helmet_cnn.pth` or `best_char_cnn.pth` have not been trained yet, the UI displays a clear banner and still previews OpenCV number plate localization without crashing.

### API Endpoints

- `GET /` — Dark-mode dashboard
- `GET /api/status` — Device, model readiness, and GWO plot metadata
- `POST /api/reload-models` — Reload `.pth` checkpoints without restarting the server
- `POST /predict` — Multipart form upload (`file`) returning JSON predictions and annotated media URLs
