"""Reusable inference module and CLI for Helmet & Number Plate Detection.

Supports both image and video inputs using custom PyTorch CNNs and OpenCV
localization/segmentation — zero YOLO, zero external OCR libraries.

CLI usage:
    python inference.py --image path/to/rider.jpg
    python inference.py --video path/to/traffic.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cnn_model import CHAR_CLASSES, HELMET_CLASSES, CustomHelmetCNN, get_device, load_checkpoint
from plate_pipeline import find_plate_roi, segment_characters_with_boxes

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_HELMET_MODEL = BASE_DIR / "best_helmet_cnn.pth"
DEFAULT_CHAR_MODEL = BASE_DIR / "best_char_cnn.pth"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"


class HelmetPlateDetector:
    """End-to-end helmet violation and number plate recognition pipeline."""

    def __init__(
        self,
        helmet_model_path: str | Path = DEFAULT_HELMET_MODEL,
        char_model_path: str | Path = DEFAULT_CHAR_MODEL,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else get_device()
        self.helmet_model_path = Path(helmet_model_path)
        self.char_model_path = Path(char_model_path)

        self.helmet_model: Optional[CustomHelmetCNN] = None
        self.helmet_classes: List[str] = list(HELMET_CLASSES)
        self.helmet_img_size: int = 96

        self.char_model: Optional[CustomHelmetCNN] = None
        self.char_classes: List[str] = list(CHAR_CLASSES)
        self.char_img_size: int = 32

        self.load_errors: Dict[str, str] = {}
        self.reload_models()

    def reload_models(self) -> None:
        """Load or reload trained model weights, recording clear errors if missing."""
        self.load_errors.clear()

        if self.helmet_model_path.is_file():
            try:
                model, meta = load_checkpoint(self.helmet_model_path, device=self.device)
                self.helmet_model = model
                self.helmet_classes = list(meta.get("classes", HELMET_CLASSES))
                self.helmet_img_size = int(meta.get("img_size", 96))
            except Exception as exc:
                self.helmet_model = None
                self.load_errors["helmet"] = f"Failed to load helmet model: {exc}"
        else:
            self.helmet_model = None
            self.load_errors["helmet"] = (
                f"Helmet model weights not found ({self.helmet_model_path.name}). "
                "Run `python train_helmet_gwo.py` after adding data/helmet/."
            )

        if self.char_model_path.is_file():
            try:
                model, meta = load_checkpoint(self.char_model_path, device=self.device)
                self.char_model = model
                self.char_classes = list(meta.get("classes", CHAR_CLASSES))
                self.char_img_size = int(meta.get("img_size", 32))
            except Exception as exc:
                self.char_model = None
                self.load_errors["char"] = f"Failed to load character model: {exc}"
        else:
            self.char_model = None
            self.load_errors["char"] = (
                f"Character OCR model weights not found ({self.char_model_path.name}). "
                "Run `python train_char_cnn.py` after adding data/chars/."
            )

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "helmet_model_loaded": self.helmet_model is not None,
            "char_model_loaded": self.char_model is not None,
            "models_ready": self.helmet_model is not None and self.char_model is not None,
            "errors": dict(self.load_errors),
        }

    def _preprocess_helmet(self, bgr_roi: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.helmet_img_size, self.helmet_img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        return ((tensor - mean) / std).unsqueeze(0).to(self.device)

    def _preprocess_chars(self, chars: List[np.ndarray]) -> torch.Tensor:
        batch: List[np.ndarray] = []
        for ch in chars:
            if ch.shape[:2] != (self.char_img_size, self.char_img_size):
                ch = cv2.resize(ch, (self.char_img_size, self.char_img_size), interpolation=cv2.INTER_AREA)
            arr = (ch.astype(np.float32) / 255.0 - 0.5) / 0.5
            batch.append(arr[np.newaxis, :, :])
        stacked = np.stack(batch, axis=0)
        return torch.from_numpy(stacked).to(self.device)

    def classify_helmet(self, bgr_roi: np.ndarray) -> Tuple[str, float]:
        """Classify a BGR rider/head ROI as `helmet` or `no_helmet`."""
        if self.helmet_model is None:
            raise RuntimeError(self.load_errors.get("helmet", "Helmet model not loaded."))
        if bgr_roi is None or bgr_roi.size == 0:
            raise ValueError("Empty ROI passed to classify_helmet.")

        inp = self._preprocess_helmet(bgr_roi)
        with torch.no_grad():
            logits = self.helmet_model(inp)
            probs = F.softmax(logits, dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
        label = self.helmet_classes[int(idx.item())]
        return label, float(conf.item())

    def read_plate_chars(self, chars: List[np.ndarray]) -> Tuple[str, float, List[float]]:
        """Run character CNN on a list of sorted 32x32 grayscale character crops."""
        if not chars:
            return "", 0.0, []
        if self.char_model is None:
            raise RuntimeError(self.load_errors.get("char", "Character model not loaded."))

        batch = self._preprocess_chars(chars)
        with torch.no_grad():
            logits = self.char_model(batch)
            probs = F.softmax(logits, dim=1)
            confs, idxs = torch.max(probs, dim=1)

        text_chars = [self.char_classes[int(i)] for i in idxs.cpu().tolist()]
        conf_list = [float(c) for c in confs.cpu().tolist()]
        avg_conf = float(np.mean(conf_list)) if conf_list else 0.0
        return "".join(text_chars), avg_conf, conf_list

    def _draw_label(
        self,
        image: np.ndarray,
        text: str,
        org: Tuple[int, int],
        bg_color: Tuple[int, int, int],
        text_color: Tuple[int, int, int] = (255, 255, 255),
        font_scale: float = 0.65,
        thickness: int = 2,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = org
        x = max(4, min(x, max(4, image.shape[1] - tw - 16)))
        y = max(th + 10, min(y, image.shape[0] - 8))
        cv2.rectangle(image, (x - 4, y - th - 8), (x + tw + 8, y + baseline + 4), bg_color, -1)
        cv2.putText(image, text, (x + 2, y - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)

    def predict_image(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run helmet classification and (on no_helmet) plate detection + OCR on an image."""
        src = Path(image_path)
        frame = cv2.imread(str(src))
        if frame is None:
            raise ValueError(f"Could not read image file: {src}")

        annotated = frame.copy()
        h, w = frame.shape[:2]

        result: Dict[str, Any] = {
            "media_type": "image",
            "device": str(self.device),
            "models_ready": self.helmet_model is not None and self.char_model is not None,
            "helmet_model_loaded": self.helmet_model is not None,
            "char_model_loaded": self.char_model is not None,
            "helmet_status": "unknown",
            "helmet_confidence": 0.0,
            "plate_detected": False,
            "plate_bbox": None,
            "plate_text": "",
            "plate_confidence": 0.0,
            "num_chars_segmented": 0,
            "warnings": [],
            "output_path": None,
        }

        if self.helmet_model is None:
            # Still run OpenCV plate localization so the user gets useful visual feedback
            plate_bgr, bbox = find_plate_roi(frame)
            if plate_bgr is not None and bbox is not None:
                px, py, pw, ph = bbox
                chars, _ = segment_characters_with_boxes(plate_bgr)
                result["plate_detected"] = True
                result["plate_bbox"] = [int(px), int(py), int(pw), int(ph)]
                result["num_chars_segmented"] = len(chars)
                cv2.rectangle(annotated, (px, py), (px + pw, py + ph), (56, 189, 248), 2)
                self._draw_label(
                    annotated,
                    f"Plate ROI ({len(chars)} chars)",
                    (px, py - 8),
                    (20, 83, 120),
                )
            self._draw_label(
                annotated,
                "MODEL NOT TRAINED (best_helmet_cnn.pth missing)",
                (14, 34),
                (180, 110, 20),
                font_scale=0.6,
            )
            result["warnings"].append(self.load_errors["helmet"])
            if self.char_model is None:
                result["warnings"].append(self.load_errors["char"])
        else:
            label, conf = self.classify_helmet(frame)
            result["helmet_status"] = label
            result["helmet_confidence"] = round(conf, 4)

            is_violation = label.lower() == "no_helmet"
            status_color = (60, 76, 231) if is_violation else (94, 197, 34)
            display_label = "NO HELMET" if is_violation else "HELMET"
            cv2.rectangle(annotated, (4, 4), (w - 4, h - 4), status_color, 4)
            self._draw_label(
                annotated,
                f"{display_label} ({conf * 100:.1f}%)",
                (16, 38),
                status_color,
                font_scale=0.72,
            )

            if is_violation:
                plate_bgr, bbox = find_plate_roi(frame)
                if plate_bgr is not None and bbox is not None:
                    px, py, pw, ph = bbox
                    result["plate_detected"] = True
                    result["plate_bbox"] = [int(px), int(py), int(pw), int(ph)]
                    chars, char_boxes = segment_characters_with_boxes(plate_bgr)
                    result["num_chars_segmented"] = len(chars)

                    cv2.rectangle(annotated, (px, py), (px + pw, py + ph), (56, 189, 248), 3)
                    for cx, cy, cw, ch in char_boxes:
                        cv2.rectangle(
                            annotated,
                            (px + cx, py + cy),
                            (px + cx + cw, py + cy + ch),
                            (180, 235, 90),
                            1,
                        )

                    if self.char_model is None:
                        result["warnings"].append(self.load_errors["char"])
                        self._draw_label(
                            annotated,
                            f"PLATE FOUND ({len(chars)} chars - OCR model missing)",
                            (px, max(54, py - 8)),
                            (180, 110, 20),
                            font_scale=0.55,
                        )
                    elif chars:
                        plate_text, plate_conf, _ = self.read_plate_chars(chars)
                        result["plate_text"] = plate_text
                        result["plate_confidence"] = round(plate_conf, 4)
                        self._draw_label(
                            annotated,
                            f"PLATE: {plate_text} ({plate_conf * 100:.1f}%)",
                            (px, max(54, py - 8)),
                            (18, 120, 175),
                            font_scale=0.62,
                        )
                    else:
                        result["warnings"].append("Plate region localized, but no characters could be segmented.")
                        self._draw_label(
                            annotated,
                            "PLATE FOUND (no chars segmented)",
                            (px, max(54, py - 8)),
                            (120, 95, 20),
                            font_scale=0.55,
                        )
                else:
                    result["warnings"].append("No license plate region matched Indian plate aspect ratios (1.2-5.5).")

        if output_path is None:
            DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_file = DEFAULT_OUTPUT_DIR / f"annotated_{src.stem}.jpg"
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out_file), annotated)
        result["output_path"] = str(out_file)
        return result

    def predict_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        max_frames: int = 450,
    ) -> Dict[str, Any]:
        """Process video using MOG2 background subtraction to isolate moving bikes.

        For each detected moving motorcycle contour:
          - Top 30% ROI is passed to the helmet classifier.
          - Bottom 30% ROI is scanned for a number plate if classified `no_helmet`.
        """
        src = Path(video_path)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {src}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_area = float(max(width * height, 1))

        if output_path is None:
            DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_file = DEFAULT_OUTPUT_DIR / f"annotated_{src.stem}.mp4"
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not initialize VideoWriter for {out_file}")

        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 15))

        warnings: List[str] = []
        if self.helmet_model is None:
            warnings.append(self.load_errors["helmet"])
        if self.char_model is None:
            warnings.append(self.load_errors["char"])

        frames_processed = 0
        moving_detections = 0
        helmet_count = 0
        no_helmet_count = 0
        best_helmet_conf = 0.0
        best_plate_text = ""
        best_plate_conf = 0.0
        best_status = "unknown"
        best_frame: Optional[np.ndarray] = None
        best_frame_score = -1.0

        try:
            while frames_processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                frames_processed += 1
                annotated = frame.copy()

                fg_mask = bg_subtractor.apply(frame)
                # Drop shadows (MOG2 marks shadows as 127)
                _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)

                contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                frame_score = 0.0

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < max(2500.0, frame_area * 0.012):
                        continue

                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    if bw < 50 or bh < 70:
                        continue

                    moving_detections += 1
                    top_end = by + max(1, int(bh * 0.30))
                    bot_start = by + int(bh * 0.70)

                    head_roi = frame[by:top_end, bx : bx + bw]
                    plate_zone = frame[bot_start : by + bh, bx : bx + bw]

                    if self.helmet_model is None:
                        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (235, 165, 50), 2)
                        cv2.rectangle(annotated, (bx, by), (bx + bw, top_end), (90, 200, 255), 1)
                        cv2.rectangle(annotated, (bx, bot_start), (bx + bw, by + bh), (56, 189, 248), 1)
                        self._draw_label(annotated, "MOVING BIKE (model missing)", (bx, by - 6), (170, 100, 20), font_scale=0.5)
                        frame_score = max(frame_score, 0.2)
                        continue

                    label, conf = self.classify_helmet(head_roi)
                    is_violation = label.lower() == "no_helmet"

                    if is_violation:
                        no_helmet_count += 1
                        box_color = (60, 76, 231)
                        tag = f"NO HELMET ({conf * 100:.0f}%)"
                        if conf > best_helmet_conf or best_status != "no_helmet":
                            best_status = "no_helmet"
                            best_helmet_conf = max(best_helmet_conf, conf)
                        frame_score = max(frame_score, 1.0 + conf)
                    else:
                        helmet_count += 1
                        box_color = (94, 197, 34)
                        tag = f"HELMET ({conf * 100:.0f}%)"
                        if best_status == "unknown" or (best_status == "helmet" and conf > best_helmet_conf):
                            best_status = "helmet"
                            best_helmet_conf = max(best_helmet_conf, conf)
                        frame_score = max(frame_score, 0.5 + conf * 0.4)

                    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), box_color, 2)
                    cv2.rectangle(annotated, (bx, by), (bx + bw, top_end), box_color, 1)
                    self._draw_label(annotated, tag, (bx, by - 6), box_color, font_scale=0.55)

                    if is_violation and plate_zone.size > 0:
                        plate_bgr, pb = find_plate_roi(plate_zone)
                        if plate_bgr is not None and pb is not None:
                            px, py, pw, ph = pb
                            gx, gy = bx + px, bot_start + py
                            cv2.rectangle(annotated, (gx, gy), (gx + pw, gy + ph), (56, 189, 248), 2)
                            if self.char_model is not None:
                                chars, _ = segment_characters_with_boxes(plate_bgr)
                                if chars:
                                    text, pconf, _ = self.read_plate_chars(chars)
                                    self._draw_label(
                                        annotated,
                                        f"{text} ({pconf * 100:.0f}%)",
                                        (gx, gy - 6),
                                        (18, 120, 175),
                                        font_scale=0.52,
                                    )
                                    if pconf > best_plate_conf and text:
                                        best_plate_conf = pconf
                                        best_plate_text = text
                                        frame_score = max(frame_score, 2.0 + pconf)

                if best_frame is None or frame_score > best_frame_score:
                    best_frame = annotated.copy()
                    best_frame_score = frame_score

                writer.write(annotated)
        finally:
            cap.release()
            writer.release()

        preview_path = out_file.with_suffix(".preview.jpg")
        if best_frame is not None:
            cv2.imwrite(str(preview_path), best_frame)

        return {
            "media_type": "video",
            "device": str(self.device),
            "models_ready": self.helmet_model is not None and self.char_model is not None,
            "helmet_model_loaded": self.helmet_model is not None,
            "char_model_loaded": self.char_model is not None,
            "helmet_status": best_status,
            "helmet_confidence": round(best_helmet_conf, 4),
            "plate_detected": bool(best_plate_text),
            "plate_text": best_plate_text,
            "plate_confidence": round(best_plate_conf, 4),
            "frames_processed": frames_processed,
            "moving_detections": moving_detections,
            "helmet_count": helmet_count,
            "no_helmet_count": no_helmet_count,
            "warnings": warnings,
            "output_path": str(out_file),
            "preview_image_path": str(preview_path) if best_frame is not None else None,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Helmet & Number Plate Detection on an image or video."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="Path to input image.")
    group.add_argument("--video", type=Path, help="Path to input video.")
    parser.add_argument("--output", type=Path, default=None, help="Optional annotated output file path.")
    parser.add_argument("--helmet-model", type=Path, default=DEFAULT_HELMET_MODEL)
    parser.add_argument("--char-model", type=Path, default=DEFAULT_CHAR_MODEL)
    parser.add_argument("--max-frames", type=int, default=450)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = HelmetPlateDetector(
        helmet_model_path=args.helmet_model,
        char_model_path=args.char_model,
    )
    print(f"[INFO] Device: {detector.device}")

    try:
        if args.image is not None:
            result = detector.predict_image(args.image, output_path=args.output)
        else:
            result = detector.predict_video(args.video, output_path=args.output, max_frames=args.max_frames)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print("[RESULT]")
    for key, value in result.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
