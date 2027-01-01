"""Multi-class detection decoding, NMS, triple-riding analysis, and plate OCR.

Reuses the existing from-scratch components:
  - `detector_model.CustomGridDetector` (`best_detector.pth`)
  - `plate_pipeline.segment_characters_with_boxes`
  - `cnn_model.CustomHelmetCNN` (`best_char_cnn.pth` and optional `best_helmet_cnn.pth`)

No YOLO, Ultralytics, EasyOCR, Tesseract, or pretrained backbones are used.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms

from cnn_model import CHAR_CLASSES, HELMET_CLASSES, CustomHelmetCNN, get_device, load_checkpoint
from detector_model import (
    DEFAULT_GRID_SIZE,
    DEFAULT_INPUT_SIZE,
    DETECTOR_CLASSES,
    CustomGridDetector,
    load_detector_checkpoint,
)
from plate_pipeline import find_plate_roi, segment_characters_with_boxes

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DETECTOR_MODEL = BASE_DIR / "best_detector.pth"
DEFAULT_HELMET_MODEL = BASE_DIR / "best_helmet_cnn.pth"
DEFAULT_CHAR_MODEL = BASE_DIR / "best_char_cnn.pth"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

# Color-coded BGR palette for OpenCV drawing (high contrast on road imagery)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "motorcycle": (36, 191, 251),    # Amber (#fbbf24)
    "person": (248, 189, 56),        # Sky Blue (#38bdf8)
    "helmet": (94, 197, 34),         # Emerald Green (#22c55e)
    "no_helmet": (68, 68, 239),      # Coral Red (#ef4444)
    "number_plate": (212, 182, 6),   # Cyan (#06b6d4)
}

INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$")

DIGIT_TO_LETTER: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

LETTER_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}


def _force_letter(ch: str) -> str:
    return ch if ch.isalpha() else DIGIT_TO_LETTER.get(ch, ch)


def _force_digit(ch: str) -> str:
    return ch if ch.isdigit() else LETTER_TO_DIGIT.get(ch, ch)


def normalize_indian_plate(raw_text: str) -> Tuple[str, bool]:
    """Post-process raw OCR text using Indian registration plate regex rules.

    Standard format: ``^[A-Z]{2}\\d{1,2}[A-Z]{1,3}\\d{4}$``
    Fixes common character confusions positionally (0<->O, 1<->I, 8<->B, 5<->S,
    6<->G, 2<->Z) based on whether a position expects a letter or a digit.

    Returns:
        ``(normalized_plate_string, is_valid_indian_format)``
    """
    cleaned = re.sub(r"[^A-Z0-9]", "", str(raw_text or "").upper())
    if not cleaned:
        return "", False

    # Fast-path only the standard 2-digit RTO + 1-2 letter series format so ambiguous
    # OCR errors like "MH1ZAB1234" or "DL0IAB4567" still get evaluated as "MH12AB1234"/"DL01AB4567".
    if re.match(r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$", cleaned):
        return cleaned, True

    # Try fixing positional slots for standard lengths:
    # state (2L) + district (1 or 2D) + series (1..3L) + number (4D)
    n = len(cleaned)
    candidates: List[Tuple[int, str]] = []
    for rto_len in (2, 1):
        for series_len in (2, 1, 3):
            expected_len = 2 + rto_len + series_len + 4
            if n != expected_len:
                continue
            chars = list(cleaned)
            fixed: List[str] = []
            swaps = 0
            for idx, ch in enumerate(chars):
                if idx < 2 or (2 + rto_len <= idx < 2 + rto_len + series_len):
                    new_ch = _force_letter(ch)
                else:
                    new_ch = _force_digit(ch)
                if new_ch != ch:
                    swaps += 1
                fixed.append(new_ch)
            cand = "".join(fixed)
            if INDIAN_PLATE_REGEX.match(cand):
                # Prefer standard Indian format: 2-digit RTO code + 1-2 letter series
                format_penalty = 0 if (rto_len == 2 and series_len in (1, 2)) else 1
                candidates.append((format_penalty, swaps, cand))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2], True

    # If length has leading/trailing noise (e.g., stray border char or "IND"), test substrings
    if n > 10:
        for start in range(0, min(4, n - 8)):
            for end in range(n, max(start + 8, n - 3), -1):
                sub = cleaned[start:end]
                if 8 <= len(sub) <= 11:
                    sub_fixed, sub_valid = normalize_indian_plate(sub)
                    if sub_valid:
                        return sub_fixed, True

    return cleaned, False


def decode_grid_predictions(
    preds: torch.Tensor,
    orig_width: int,
    orig_height: int,
    classes: Sequence[str] = DETECTOR_CLASSES,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> List[Dict[str, Any]]:
    """Decode (B, 5+C, S, S) grid predictions into per-class NMS-filtered boxes.

    Returns:
        List of dicts: ``{"class_id", "class_name", "score", "bbox": [x1, y1, x2, y2]}``.
    """
    if preds.ndim == 4:
        pred = preds[0]
    elif preds.ndim == 3:
        pred = preds
    else:
        raise ValueError(f"Expected 3D or 4D detector output, got shape {tuple(preds.shape)}")

    # (S, S, 5 + C)
    grid = pred.permute(1, 2, 0).detach().cpu()
    grid_h, grid_w, channels = grid.shape
    num_classes = len(classes)
    if channels < 5 + num_classes:
        raise ValueError(
            f"Detector output has {channels} channels, expected at least {5 + num_classes}."
        )

    obj_probs = torch.sigmoid(grid[..., 0])
    box_raw = torch.sigmoid(grid[..., 1:5])
    cls_probs = F.softmax(grid[..., 5 : 5 + num_classes], dim=-1)

    best_cls_probs, best_cls_ids = torch.max(cls_probs, dim=-1)
    scores_map = obj_probs * best_cls_probs

    keep_mask = scores_map >= float(conf_threshold)
    if not keep_mask.any():
        return []

    gy_idx, gx_idx = torch.nonzero(keep_mask, as_tuple=True)
    tx = box_raw[gy_idx, gx_idx, 0]
    ty = box_raw[gy_idx, gx_idx, 1]
    bw = box_raw[gy_idx, gx_idx, 2]
    bh = box_raw[gy_idx, gx_idx, 3]

    cx = (gx_idx.float() + tx) / float(grid_w)
    cy = (gy_idx.float() + ty) / float(grid_h)

    x1 = torch.clamp((cx - bw * 0.5) * float(orig_width), 0.0, float(orig_width))
    y1 = torch.clamp((cy - bh * 0.5) * float(orig_height), 0.0, float(orig_height))
    x2 = torch.clamp((cx + bw * 0.5) * float(orig_width), 0.0, float(orig_width))
    y2 = torch.clamp((cy + bh * 0.5) * float(orig_height), 0.0, float(orig_height))

    boxes_all = torch.stack([x1, y1, x2, y2], dim=-1)
    scores_all = scores_map[gy_idx, gx_idx]
    cls_all = best_cls_ids[gy_idx, gx_idx]

    # Filter degenerate zero-area boxes
    valid_area = (boxes_all[:, 2] - boxes_all[:, 0] >= 2.0) & (boxes_all[:, 3] - boxes_all[:, 1] >= 2.0)
    boxes_all = boxes_all[valid_area]
    scores_all = scores_all[valid_area]
    cls_all = cls_all[valid_area]

    if boxes_all.numel() == 0:
        return []

    detections: List[Dict[str, Any]] = []
    # Apply torchvision.ops.nms per class
    for cls_id in range(num_classes):
        mask = cls_all == cls_id
        if not mask.any():
            continue
        cls_boxes = boxes_all[mask]
        cls_scores = scores_all[mask]
        kept_idx = nms(cls_boxes, cls_scores, iou_threshold=float(iou_threshold))

        for k in kept_idx.tolist():
            bx1, by1, bx2, by2 = cls_boxes[k].tolist()
            detections.append({
                "class_id": int(cls_id),
                "class_name": str(classes[cls_id]),
                "score": round(float(cls_scores[k].item()), 4),
                "bbox": [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))],
            })

    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


def _box_center(bbox: Sequence[int]) -> Tuple[float, float]:
    return (bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5


def _overlap_ratio_in_region(inner: Sequence[int], region: Sequence[float]) -> float:
    """Fraction of ``inner`` box area that lies inside ``region``."""
    ix1 = max(float(inner[0]), float(region[0]))
    iy1 = max(float(inner[1]), float(region[1]))
    ix2 = min(float(inner[2]), float(region[2]))
    iy2 = min(float(inner[3]), float(region[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    inner_area = max(1.0, float((inner[2] - inner[0]) * (inner[3] - inner[1])))
    return inter / inner_area


def expand_motorcycle_region(
    moto_bbox: Sequence[int],
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Create expanded motorcycle association box extending upward over riders."""
    x1, y1, x2, y2 = [float(v) for v in moto_bbox]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return (
        max(0.0, x1 - 0.18 * w),
        max(0.0, y1 - 1.15 * h),
        min(float(img_width), x2 + 0.18 * w),
        min(float(img_height), y2 + 0.12 * h),
    )


def _match_object_to_motorcycle(
    obj_bbox: Sequence[int],
    expanded_regions: Sequence[Tuple[float, float, float, float]],
    moto_bboxes: Sequence[Sequence[int]],
    overlap_threshold: float = 0.40,
) -> Optional[int]:
    """Return index of the best-matching motorcycle for an object, or None."""
    if not expanded_regions:
        return None
    ocx, ocy = _box_center(obj_bbox)
    best_idx: Optional[int] = None
    best_cost = float("inf")

    for idx, (region, mb) in enumerate(zip(expanded_regions, moto_bboxes)):
        inside_center = region[0] <= ocx <= region[2] and region[1] <= ocy <= region[3]
        overlap = _overlap_ratio_in_region(obj_bbox, region)
        if not inside_center and overlap < overlap_threshold:
            continue
        mcx, mcy = _box_center(mb)
        dist = abs(ocx - mcx) + 0.35 * abs(ocy - mcy)
        # Prefer boxes whose center is truly inside the expanded region
        cost = dist - (50.0 if inside_center else 0.0) - overlap * 40.0
        if cost < best_cost:
            best_cost = cost
            best_idx = idx
    return best_idx


def associate_and_check_violations(
    frame: np.ndarray,
    detections: Sequence[Dict[str, Any]],
    plate_ocr_fn: Optional[Callable[[np.ndarray], Tuple[str, float, int]]] = None,
    helmet_verify_fn: Optional[Callable[[np.ndarray], Tuple[str, float]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Associate riders, helmets, and plates to motorcycles and flag violations.

    Violations checked per motorcycle:
      - **No Helmet**: any assigned `no_helmet` box (optionally confirmed by
        `best_helmet_cnn.pth` when available).
      - **Triple Riding**: assigned rider count > 2, using
        ``max(person_count, helmet_count + no_helmet_count)`` to avoid
        double-counting persons and head detections together.

    Returns:
        ``(motorcycles, all_plates)`` structured lists.
    """
    h, w = frame.shape[:2]

    motorcycles_raw = [d for d in detections if d["class_name"] == "motorcycle"]
    persons_raw = [d for d in detections if d["class_name"] == "person"]
    helmets_raw = [d for d in detections if d["class_name"] == "helmet"]
    no_helmets_raw = [d for d in detections if d["class_name"] == "no_helmet"]
    plates_raw = [d for d in detections if d["class_name"] == "number_plate"]

    # Sort motorcycles left-to-right for stable Motorcycle #1, #2, ... numbering
    motorcycles_raw.sort(key=lambda d: d["bbox"][0])

    moto_bboxes = [m["bbox"] for m in motorcycles_raw]
    expanded_regions = [expand_motorcycle_region(mb, w, h) for mb in moto_bboxes]

    assigned: List[Dict[str, List[Dict[str, Any]]]] = [
        {"person": [], "helmet": [], "no_helmet": [], "number_plate": []}
        for _ in motorcycles_raw
    ]

    for cls_key, items in (
        ("person", persons_raw),
        ("helmet", helmets_raw),
        ("no_helmet", no_helmets_raw),
        ("number_plate", plates_raw),
    ):
        for item in items:
            m_idx = _match_object_to_motorcycle(item["bbox"], expanded_regions, moto_bboxes)
            if m_idx is not None:
                assigned[m_idx][cls_key].append(item)

    # Run OCR on every detected plate so both motorcycle cards and the plate list are complete
    plate_records_by_key: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    all_plates: List[Dict[str, Any]] = []

    for p_idx, plate_det in enumerate(plates_raw, start=1):
        px1, py1, px2, py2 = plate_det["bbox"]
        px1 = max(0, min(w - 1, px1))
        py1 = max(0, min(h - 1, py1))
        px2 = max(px1 + 1, min(w, px2))
        py2 = max(py1 + 1, min(h, py2))
        crop = frame[py1:py2, px1:px2]

        raw_text, ocr_conf, num_chars = "", 0.0, 0
        if plate_ocr_fn is not None and crop.size > 0:
            raw_text, ocr_conf, num_chars = plate_ocr_fn(crop)
        else:
            chars, _ = segment_characters_with_boxes(crop)
            num_chars = len(chars)

        norm_text, is_valid = normalize_indian_plate(raw_text)
        m_idx = _match_object_to_motorcycle(plate_det["bbox"], expanded_regions, moto_bboxes)

        rec = {
            "plate_id": p_idx,
            "motorcycle_id": (m_idx + 1) if m_idx is not None else None,
            "bbox": [px1, py1, px2, py2],
            "det_confidence": float(plate_det["score"]),
            "plate_raw": raw_text,
            "plate_number": norm_text,
            "plate_valid": bool(is_valid),
            "plate_confidence": round(float(ocr_conf), 4),
            "num_chars_segmented": int(num_chars),
        }
        plate_records_by_key[tuple(plate_det["bbox"])] = rec
        all_plates.append(rec)

    motorcycles_out: List[Dict[str, Any]] = []
    for i, moto in enumerate(motorcycles_raw):
        bucket = assigned[i]
        person_count = len(bucket["person"])
        helmet_count = len(bucket["helmet"])
        no_helmet_count = len(bucket["no_helmet"])

        # Optional secondary verification of no_helmet / helmet head crops with best_helmet_cnn.pth
        cnn_verified_no_helmet = False
        if helmet_verify_fn is not None:
            for head_det in bucket["no_helmet"]:
                hx1, hy1, hx2, hy2 = head_det["bbox"]
                head_crop = frame[max(0, hy1) : min(h, hy2), max(0, hx1) : min(w, hx2)]
                if head_crop.size > 0:
                    pred_lbl, pred_conf = helmet_verify_fn(head_crop)
                    if pred_lbl.lower() == "no_helmet" and pred_conf >= 0.45:
                        cnn_verified_no_helmet = True
                        head_det["cnn_verified"] = True
                        head_det["cnn_label"] = pred_lbl
                        head_det["cnn_confidence"] = round(pred_conf, 4)

        head_count = helmet_count + no_helmet_count
        # Avoid double-counting person boxes + head boxes on the same riders
        rider_count = max(person_count, head_count)

        violations: List[str] = []
        if no_helmet_count > 0 or cnn_verified_no_helmet:
            violations.append("No Helmet")
        if rider_count > 2:
            violations.append("Triple Riding")

        # Select best-scoring plate assigned to this motorcycle
        assigned_plates = [
            plate_records_by_key[tuple(p["bbox"])]
            for p in bucket["number_plate"]
            if tuple(p["bbox"]) in plate_records_by_key
        ]
        assigned_plates.sort(
            key=lambda p: (
                1 if p["plate_valid"] else 0,
                p["plate_confidence"],
                p["det_confidence"],
            ),
            reverse=True,
        )
        best_plate = assigned_plates[0] if assigned_plates else None

        motorcycles_out.append({
            "motorcycle_id": i + 1,
            "bbox": moto["bbox"],
            "expanded_region": [int(round(v)) for v in expanded_regions[i]],
            "confidence": round(float(moto["score"]), 4),
            "rider_count": int(rider_count),
            "person_count": int(person_count),
            "helmet_count": int(helmet_count),
            "no_helmet_count": int(no_helmet_count),
            "plate_number": best_plate["plate_number"] if best_plate else "",
            "plate_raw": best_plate["plate_raw"] if best_plate else "",
            "plate_valid": bool(best_plate["plate_valid"]) if best_plate else False,
            "plate_bbox": best_plate["bbox"] if best_plate else None,
            "plate_confidence": float(best_plate["plate_confidence"]) if best_plate else 0.0,
            "num_chars_segmented": int(best_plate["num_chars_segmented"]) if best_plate else 0,
            "violations": violations,
            "violation_summary": ", ".join(violations) if violations else "Compliant",
            "has_violation": bool(violations),
        })

    return motorcycles_out, all_plates


def _draw_tag(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.50,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    ih, iw = image.shape[:2]
    tx = max(2, min(x, max(2, iw - tw - 10)))
    ty = max(th + 8, min(y, ih - baseline - 4))
    cv2.rectangle(image, (tx - 3, ty - th - 6), (tx + tw + 5, ty + baseline + 2), bg_color, -1)
    cv2.putText(image, text, (tx + 1, ty - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_detections(
    frame: np.ndarray,
    detections: Sequence[Dict[str, Any]],
    motorcycles: Sequence[Dict[str, Any]],
    plates: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Draw color-coded bounding boxes and labels for all 5 classes + violation tags."""
    canvas = frame.copy()

    # Map plate bboxes to decoded plate strings for clean on-box labeling
    plate_label_map: Dict[Tuple[int, int, int, int], str] = {}
    for p in plates:
        key = tuple(p["bbox"])
        if p.get("plate_number"):
            plate_label_map[key] = p["plate_number"]

    # Draw outer/larger classes first so helmet/plate labels sit crisply on top
    draw_order = {"motorcycle": 0, "person": 1, "number_plate": 2, "helmet": 3, "no_helmet": 4}
    ordered = sorted(detections, key=lambda d: draw_order.get(d["class_name"], 1))

    for det in ordered:
        cls_name = det["class_name"]
        x1, y1, x2, y2 = det["bbox"]
        color = CLASS_COLORS_BGR.get(cls_name, (200, 200, 200))
        thick = 3 if cls_name in ("motorcycle", "no_helmet", "number_plate") else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick)

        if cls_name == "number_plate" and tuple(det["bbox"]) in plate_label_map:
            label = f"{plate_label_map[tuple(det['bbox'])]} ({det['score'] * 100:.0f}%)"
        else:
            label = f"{cls_name} {det['score'] * 100:.0f}%"

        text_color = (15, 23, 42) if cls_name in ("motorcycle", "person", "number_plate") else (255, 255, 255)
        _draw_tag(canvas, label, x1, y1 - 4, color, text_color=text_color, font_scale=0.48, thickness=1)

    # Overlay compact per-motorcycle violation badges below each motorcycle bbox
    for moto in motorcycles:
        mx1, _, _, my2 = moto["bbox"]
        riders_txt = f"{moto['rider_count']} rider{'s' if moto['rider_count'] != 1 else ''}"
        if moto["has_violation"]:
            badge = f"M{moto['motorcycle_id']} | {riders_txt} | {' + '.join(moto['violations']).upper()}"
            bg = (68, 68, 239)
        else:
            badge = f"M{moto['motorcycle_id']} | {riders_txt} | OK"
            bg = (40, 140, 55)
        _draw_tag(canvas, badge, mx1, my2 + 20, bg, text_color=(255, 255, 255), font_scale=0.50, thickness=1)

    return canvas


class MultiClassViolationPipeline:
    """Orchestrates CustomGridDetector + OpenCV plate OCR + Helmet CNN verifier."""

    def __init__(
        self,
        detector_model_path: str | Path = DEFAULT_DETECTOR_MODEL,
        helmet_model_path: str | Path = DEFAULT_HELMET_MODEL,
        char_model_path: str | Path = DEFAULT_CHAR_MODEL,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device if device is not None else get_device()
        self.detector_model_path = Path(detector_model_path)
        self.helmet_model_path = Path(helmet_model_path)
        self.char_model_path = Path(char_model_path)

        self.detector_model: Optional[CustomGridDetector] = None
        self.detector_classes: List[str] = list(DETECTOR_CLASSES)
        self.detector_input_size: int = DEFAULT_INPUT_SIZE
        self.detector_grid_size: int = DEFAULT_GRID_SIZE

        self.helmet_model: Optional[CustomHelmetCNN] = None
        self.helmet_classes: List[str] = list(HELMET_CLASSES)
        self.helmet_img_size: int = 96

        self.char_model: Optional[CustomHelmetCNN] = None
        self.char_classes: List[str] = list(CHAR_CLASSES)
        self.char_img_size: int = 32

        self.load_errors: Dict[str, str] = {}
        self.reload_models()

    def reload_models(self) -> None:
        self.load_errors.clear()

        if self.detector_model_path.is_file():
            try:
                model, meta = load_detector_checkpoint(self.detector_model_path, device=self.device)
                self.detector_model = model
                self.detector_classes = list(meta.get("classes", DETECTOR_CLASSES))
                self.detector_input_size = int(meta.get("input_size", DEFAULT_INPUT_SIZE))
                self.detector_grid_size = int(meta.get("grid_size", DEFAULT_GRID_SIZE))
            except Exception as exc:
                self.detector_model = None
                self.load_errors["detector"] = f"Failed to load detector model: {exc}"
        else:
            self.detector_model = None
            self.load_errors["detector"] = (
                f"Detector weights not found ({self.detector_model_path.name}). "
                "Train on Kaggle or locally using `python train_detector.py`."
            )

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
                f"Optional helmet verifier not found ({self.helmet_model_path.name})."
            )

        if self.char_model_path.is_file():
            try:
                model, meta = load_checkpoint(self.char_model_path, device=self.device)
                self.char_model = model
                self.char_classes = list(meta.get("classes", CHAR_CLASSES))
                self.char_img_size = int(meta.get("img_size", 32))
            except Exception as exc:
                self.char_model = None
                self.load_errors["char"] = f"Failed to load character OCR model: {exc}"
        else:
            self.char_model = None
            self.load_errors["char"] = (
                f"Character OCR weights not found ({self.char_model_path.name}). "
                "Train using `python train_char_cnn.py`."
            )

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "detector_model_loaded": self.detector_model is not None,
            "helmet_model_loaded": self.helmet_model is not None,
            "char_model_loaded": self.char_model is not None,
            "models_ready": self.detector_model is not None and self.char_model is not None,
            "errors": dict(self.load_errors),
        }

    def _run_detector(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> List[Dict[str, Any]]:
        if self.detector_model is None:
            return []
        orig_h, orig_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.detector_input_size, self.detector_input_size),
            interpolation=cv2.INTER_AREA,
        )
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)
        with torch.no_grad():
            preds = self.detector_model(tensor)
        return decode_grid_predictions(
            preds,
            orig_width=orig_w,
            orig_height=orig_h,
            classes=self.detector_classes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

    def _verify_helmet_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if self.helmet_model is None or crop_bgr.size == 0:
            return "unknown", 0.0
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.helmet_img_size, self.helmet_img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        inp = ((tensor - mean) / std).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.helmet_model(inp), dim=1)[0]
            conf, idx = torch.max(probs, dim=0)
        return self.helmet_classes[int(idx.item())], float(conf.item())

    def _ocr_plate_crop(self, plate_bgr: np.ndarray) -> Tuple[str, float, int]:
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0, 0
        chars, _ = segment_characters_with_boxes(plate_bgr, char_size=self.char_img_size)
        if not chars or self.char_model is None:
            return "", 0.0, len(chars)
        batch = np.stack(
            [(ch.astype(np.float32) / 255.0 - 0.5) / 0.5 for ch in chars],
            axis=0,
        )[:, np.newaxis, :, :]
        tensor = torch.from_numpy(batch).to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.char_model(tensor), dim=1)
            confs, idxs = torch.max(probs, dim=1)
        text = "".join(self.char_classes[int(i)] for i in idxs.cpu().tolist())
        avg_conf = float(np.mean(confs.cpu().numpy())) if confs.numel() else 0.0
        return text, avg_conf, len(chars)

    def analyze_frame(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run full multi-class detection, NMS, violation association, and plate OCR."""
        detections = self._run_detector(
            frame, conf_threshold=conf_threshold, iou_threshold=iou_threshold
        )

        # Graceful OpenCV fallback when CustomGridDetector weights aren't trained yet
        warnings: List[str] = []
        used_fallback = False
        if self.detector_model is None:
            used_fallback = True
            warnings.append(self.load_errors["detector"])
            plate_bgr, bbox = find_plate_roi(frame)
            if plate_bgr is not None and bbox is not None:
                px, py, pw, ph = bbox
                detections = [{
                    "class_id": DETECTOR_CLASSES.index("number_plate"),
                    "class_name": "number_plate",
                    "score": 1.0,
                    "bbox": [int(px), int(py), int(px + pw), int(py + ph)],
                }]

        if self.char_model is None:
            warnings.append(self.load_errors["char"])

        ocr_fn = self._ocr_plate_crop if self.char_model is not None else None
        helmet_fn = self._verify_helmet_crop if self.helmet_model is not None else None

        motorcycles, plates = associate_and_check_violations(
            frame=frame,
            detections=detections,
            plate_ocr_fn=ocr_fn,
            helmet_verify_fn=helmet_fn,
        )

        annotated = draw_detections(frame, detections, motorcycles, plates)

        if used_fallback:
            _draw_tag(
                annotated,
                "DETECTOR NOT TRAINED (best_detector.pth missing) — OpenCV Plate Preview",
                14,
                32,
                (180, 110, 20),
                text_color=(255, 255, 255),
                font_scale=0.56,
                thickness=2,
            )

        class_counts: Dict[str, int] = {name: 0 for name in DETECTOR_CLASSES}
        for det in detections:
            cname = det["class_name"]
            class_counts[cname] = class_counts.get(cname, 0) + 1

        total_violations = sum(len(m["violations"]) for m in motorcycles)
        any_no_helmet = any("No Helmet" in m["violations"] for m in motorcycles)
        any_triple = any("Triple Riding" in m["violations"] for m in motorcycles)
        primary_plate = next((p for p in plates if p["plate_number"]), plates[0] if plates else None)

        if used_fallback:
            helmet_status = "unknown"
            helmet_conf = 0.0
        elif any_no_helmet:
            helmet_status = "no_helmet"
            nh_scores = [d["score"] for d in detections if d["class_name"] == "no_helmet"]
            helmet_conf = max(nh_scores) if nh_scores else 0.0
        elif class_counts.get("helmet", 0) > 0:
            helmet_status = "helmet"
            h_scores = [d["score"] for d in detections if d["class_name"] == "helmet"]
            helmet_conf = max(h_scores) if h_scores else 0.0
        else:
            helmet_status = "unknown"
            helmet_conf = 0.0

        summary: Dict[str, Any] = {
            "device": str(self.device),
            "detector_model_loaded": self.detector_model is not None,
            "helmet_model_loaded": self.helmet_model is not None,
            "char_model_loaded": self.char_model is not None,
            "models_ready": self.detector_model is not None and self.char_model is not None,
            "used_opencv_fallback": used_fallback,
            "detections": detections,
            "class_counts": class_counts,
            "motorcycles": motorcycles,
            "number_plates": plates,
            "total_motorcycles": len(motorcycles),
            "total_plates": len(plates),
            "total_violations": total_violations,
            "has_triple_riding": any_triple,
            "has_no_helmet": any_no_helmet,
            # Top-level summary fields compatible with existing UI elements
            "helmet_status": helmet_status,
            "helmet_confidence": round(float(helmet_conf), 4),
            "plate_detected": bool(plates),
            "plate_bbox": primary_plate["bbox"] if primary_plate else None,
            "plate_text": primary_plate["plate_number"] if primary_plate else "",
            "plate_confidence": float(primary_plate["plate_confidence"]) if primary_plate else 0.0,
            "num_chars_segmented": int(primary_plate["num_chars_segmented"]) if primary_plate else 0,
            "warnings": warnings,
        }
        return annotated, summary

    def analyze_image(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ) -> Dict[str, Any]:
        """Run end-to-end multi-class analysis on an image file and save output."""
        src = Path(image_path)
        frame = cv2.imread(str(src))
        if frame is None:
            raise ValueError(f"Could not read image file: {src}")

        annotated, result = self.analyze_frame(
            frame, conf_threshold=conf_threshold, iou_threshold=iou_threshold
        )

        if output_path is None:
            DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_file = DEFAULT_OUTPUT_DIR / f"annotated_{src.stem}.jpg"
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out_file), annotated)
        result["media_type"] = "image"
        result["output_path"] = str(out_file)
        return result
