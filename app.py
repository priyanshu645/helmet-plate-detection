"""Flask backend API and dashboard server for Helmet & Number Plate Detection.

Serves the dark-mode HTML/CSS/JS frontend and provides `/predict` for image
and video uploads using custom PyTorch CNNs + OpenCV (no YOLO / external OCR).
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from inference import HelmetPlateDetector

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
GWO_PLOT_PATH = STATIC_DIR / "gwo_convergence.png"
GWO_META_PATH = STATIC_DIR / "gwo_results.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_EXTS = IMAGE_EXTS | VIDEO_EXTS

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB limit

detector = HelmetPlateDetector(
    helmet_model_path=BASE_DIR / "best_helmet_cnn.pth",
    char_model_path=BASE_DIR / "best_char_cnn.pth",
)


def _load_gwo_metadata() -> Optional[Dict[str, Any]]:
    if not GWO_META_PATH.is_file():
        return None
    try:
        return json.loads(GWO_META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _build_status_payload() -> Dict[str, Any]:
    status = detector.status
    status["gwo_plot_available"] = GWO_PLOT_PATH.is_file()
    status["gwo_plot_url"] = (
        url_for("static", filename="gwo_convergence.png") if GWO_PLOT_PATH.is_file() else None
    )
    status["gwo_results"] = _load_gwo_metadata()
    return status


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"ok": False, "error": "Uploaded file exceeds the 100 MB limit."}), 413


@app.route("/")
def index():
    return render_template("index.html", status=_build_status_payload())


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({"ok": True, **_build_status_payload()})


@app.route("/api/reload-models", methods=["POST"])
def api_reload_models():
    detector.reload_models()
    return jsonify({"ok": True, "message": "Model status refreshed.", **_build_status_payload()})


@app.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/samples/<path:filename>")
def serve_sample(filename: str):
    return send_from_directory(BASE_DIR / "samples", filename)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file field found in upload request."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"ok": False, "error": "Please select an image or video file to upload."}), 400

    safe_name = secure_filename(uploaded.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTS))
        return (
            jsonify({
                "ok": False,
                "error": f"Unsupported file format '{ext or 'unknown'}'. Allowed: {allowed_str}",
            }),
            400,
        )

    job_id = uuid.uuid4().hex[:12]
    input_filename = f"{job_id}_{safe_name}"
    input_path = UPLOAD_DIR / input_filename
    uploaded.save(input_path)

    # Check if new weights were trained since startup
    if not detector.status["models_ready"]:
        detector.reload_models()

    try:
        if ext in IMAGE_EXTS:
            out_filename = f"{job_id}_annotated.jpg"
            out_path = OUTPUT_DIR / out_filename
            result = detector.predict_image(input_path, output_path=out_path)
            result["original_url"] = url_for("serve_upload", filename=input_filename)
            result["annotated_url"] = url_for("serve_output", filename=out_filename)
            result["preview_image_url"] = result["annotated_url"]
        else:
            out_filename = f"{job_id}_annotated.mp4"
            out_path = OUTPUT_DIR / out_filename
            result = detector.predict_video(input_path, output_path=out_path)
            result["original_url"] = url_for("serve_upload", filename=input_filename)
            result["annotated_url"] = url_for("serve_output", filename=out_filename)
            preview_path = result.get("preview_image_path")
            if preview_path and Path(preview_path).is_file():
                result["preview_image_url"] = url_for(
                    "serve_output", filename=Path(preview_path).name
                )
            else:
                result["preview_image_url"] = None

        if not result["models_ready"]:
            missing = []
            if not result["helmet_model_loaded"]:
                missing.append("best_helmet_cnn.pth")
            if not result["char_model_loaded"]:
                missing.append("best_char_cnn.pth")
            result["message"] = (
                f"Model weights not found ({', '.join(missing)}). "
                "OpenCV plate localization ran as a preview; train the CNNs using "
                "`train_helmet_gwo.py` and `train_char_cnn.py` to enable full classification and OCR."
            )
        elif result["helmet_status"] == "helmet":
            result["message"] = "Rider is wearing a helmet. Plate OCR skipped."
        elif result["helmet_status"] == "no_helmet" and result.get("plate_text"):
            result["message"] = (
                f"Helmet violation detected. Recognized plate: {result['plate_text']}."
            )
        elif result["helmet_status"] == "no_helmet":
            result["message"] = (
                "Helmet violation detected, but a readable plate string could not be extracted."
            )
        else:
            result["message"] = "Analysis complete."

        result["ok"] = True
        result["filename"] = uploaded.filename
        result["gwo_plot_available"] = GWO_PLOT_PATH.is_file()
        return jsonify(result)

    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Inference failed: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"[INFO] Starting Helmet & Plate Detection dashboard on http://127.0.0.1:{port}")
    print(f"[INFO] Device: {detector.device} | Status: {detector.status}")
    app.run(host="0.0.0.0", port=port, debug=debug)
