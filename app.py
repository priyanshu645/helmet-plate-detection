"""Flask backend API and dashboard for Multi-Class Helmet, Plate & Triple-Riding Detection.

Uses:
  - `detection_pipeline.MultiClassViolationPipeline` (CustomGridDetector + NMS + OCR + association)
  - `violation_log.ViolationLogDB` (SQLite persistence + CSV export)
  - Optional `best_helmet_cnn.pth` secondary head verification
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from detection_pipeline import DETECTOR_CLASSES, MultiClassViolationPipeline
from violation_log import ViolationLogDB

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

pipeline = MultiClassViolationPipeline(
    detector_model_path=BASE_DIR / "best_detector.pth",
    helmet_model_path=BASE_DIR / "best_helmet_cnn.pth",
    char_model_path=BASE_DIR / "best_char_cnn.pth",
)
violation_db = ViolationLogDB(BASE_DIR / "violations.db")


def _load_gwo_metadata() -> Optional[Dict[str, Any]]:
    if not GWO_META_PATH.is_file():
        return None
    try:
        return json.loads(GWO_META_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _build_status_payload() -> Dict[str, Any]:
    status = pipeline.status
    status["gwo_plot_available"] = GWO_PLOT_PATH.is_file()
    status["gwo_plot_url"] = (
        url_for("static", filename="gwo_convergence.png") if GWO_PLOT_PATH.is_file() else None
    )
    status["gwo_results"] = _load_gwo_metadata()
    status["violation_count"] = violation_db.count()
    return status


def _analyze_video(
    video_path: Path,
    output_path: Path,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    max_frames: int = 300,
    frame_stride: int = 3,
) -> Dict[str, Any]:
    """Run multi-class detection & violation tracking across a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not initialize VideoWriter for {output_path}")

    frames_processed = 0
    best_frame = None
    best_summary: Optional[Dict[str, Any]] = None
    best_score = -1.0
    last_annotated = None

    try:
        while frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames_processed += 1

            if (frames_processed - 1) % max(1, frame_stride) == 0 or last_annotated is None:
                annotated, summary = pipeline.analyze_frame(
                    frame, conf_threshold=conf_threshold, iou_threshold=iou_threshold
                )
                last_annotated = annotated
                rank = (
                    summary["total_violations"] * 10.0
                    + summary["total_motorcycles"] * 2.0
                    + summary["total_plates"] * 1.5
                    + summary["plate_confidence"]
                )
                if best_summary is None or rank > best_score:
                    best_score = rank
                    best_summary = summary
                    best_frame = annotated.copy()

            writer.write(last_annotated)
    finally:
        cap.release()
        writer.release()

    preview_path = output_path.with_suffix(".preview.jpg")
    if best_frame is not None:
        cv2.imwrite(str(preview_path), best_frame)

    if best_summary is None:
        best_summary = {
            "device": str(pipeline.device),
            "detector_model_loaded": pipeline.detector_model is not None,
            "helmet_model_loaded": pipeline.helmet_model is not None,
            "char_model_loaded": pipeline.char_model is not None,
            "models_ready": pipeline.status["models_ready"],
            "used_opencv_fallback": pipeline.detector_model is None,
            "detections": [],
            "class_counts": {name: 0 for name in DETECTOR_CLASSES},
            "motorcycles": [],
            "number_plates": [],
            "total_motorcycles": 0,
            "total_plates": 0,
            "total_violations": 0,
            "has_triple_riding": False,
            "has_no_helmet": False,
            "helmet_status": "unknown",
            "helmet_confidence": 0.0,
            "plate_detected": False,
            "plate_text": "",
            "plate_confidence": 0.0,
            "num_chars_segmented": 0,
            "warnings": ["No frames could be decoded from the uploaded video."],
        }

    best_summary["media_type"] = "video"
    best_summary["frames_processed"] = frames_processed
    best_summary["output_path"] = str(output_path)
    best_summary["preview_image_path"] = str(preview_path) if best_frame is not None else None
    return best_summary


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"ok": False, "error": "Uploaded file exceeds the 100 MB limit."}), 413


@app.route("/")
def index():
    return render_template(
        "index.html",
        status=_build_status_payload(),
        recent_violations=violation_db.get_recent(limit=50),
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({"ok": True, **_build_status_payload()})


@app.route("/api/reload-models", methods=["POST"])
def api_reload_models():
    pipeline.reload_models()
    return jsonify({"ok": True, "message": "Model status refreshed.", **_build_status_payload()})


@app.route("/api/violations", methods=["GET"])
def api_violations():
    limit = min(500, max(1, int(request.args.get("limit", 100))))
    rows = violation_db.get_recent(limit=limit)
    return jsonify({"ok": True, "total": violation_db.count(), "violations": rows})


@app.route("/api/violations/export", methods=["GET"])
def api_violations_export():
    csv_data = violation_db.export_csv()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=violations_log.csv"},
    )


@app.route("/api/violations/clear", methods=["POST"])
def api_violations_clear():
    violation_db.clear()
    return jsonify({"ok": True, "total": 0, "message": "Violation log cleared."})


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

    conf_threshold = 0.35
    try:
        raw_conf = request.form.get("conf_threshold")
        if raw_conf is not None:
            conf_threshold = max(0.05, min(0.95, float(raw_conf)))
    except ValueError:
        conf_threshold = 0.35

    job_id = uuid.uuid4().hex[:12]
    input_filename = f"{job_id}_{safe_name}"
    input_path = UPLOAD_DIR / input_filename
    uploaded.save(input_path)

    # Reload automatically if weights were added since startup
    if not pipeline.status["models_ready"]:
        pipeline.reload_models()

    try:
        if ext in IMAGE_EXTS:
            out_filename = f"{job_id}_annotated.jpg"
            out_path = OUTPUT_DIR / out_filename
            result = pipeline.analyze_image(
                input_path,
                output_path=out_path,
                conf_threshold=conf_threshold,
            )
            result["original_url"] = url_for("serve_upload", filename=input_filename)
            result["annotated_url"] = url_for("serve_output", filename=out_filename)
            result["preview_image_url"] = result["annotated_url"]
        else:
            out_filename = f"{job_id}_annotated.mp4"
            out_path = OUTPUT_DIR / out_filename
            result = _analyze_video(
                input_path,
                output_path=out_path,
                conf_threshold=conf_threshold,
            )
            result["original_url"] = url_for("serve_upload", filename=input_filename)
            result["annotated_url"] = url_for("serve_output", filename=out_filename)
            preview_path = result.get("preview_image_path")
            if preview_path and Path(preview_path).is_file():
                result["preview_image_url"] = url_for(
                    "serve_output", filename=Path(preview_path).name
                )
            else:
                result["preview_image_url"] = None

        # Persist any detected per-motorcycle violations into SQLite log
        logged_count = violation_db.log_entries(
            result.get("motorcycles", []),
            source_file=uploaded.filename,
            media_type=result["media_type"],
        )
        result["logged_violations"] = logged_count
        result["violation_count"] = violation_db.count()
        result["recent_violations"] = violation_db.get_recent(limit=50)

        if not result["detector_model_loaded"]:
            result["message"] = (
                "CustomGridDetector weights not found (best_detector.pth). "
                "OpenCV plate localization ran as a preview; train `train_detector.py` "
                "(locally or on Kaggle T4 GPU) to enable multi-class helmet, rider, motorcycle, "
                "and triple-riding detection."
            )
        elif not result["char_model_loaded"]:
            result["message"] = (
                f"Detected {result['total_motorcycles']} motorcycle(s) and "
                f"{result['total_plates']} plate(s). Train `best_char_cnn.pth` with "
                "`train_char_cnn.py` to decode plate numbers."
            )
        elif result["total_violations"] > 0:
            result["message"] = (
                f"Flagged {result['total_violations']} violation(s) across "
                f"{result['total_motorcycles']} motorcycle(s) and logged {logged_count} record(s)."
            )
        else:
            result["message"] = (
                f"Analyzed {result['total_motorcycles']} motorcycle(s) and "
                f"{result['total_plates']} plate(s). No violations detected."
            )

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
    print(f"[INFO] Starting upgraded Helmet & Plate Detection dashboard on http://127.0.0.1:{port}")
    print(f"[INFO] Device: {pipeline.device} | Status: {pipeline.status}")
    app.run(host="0.0.0.0", port=port, debug=debug)
