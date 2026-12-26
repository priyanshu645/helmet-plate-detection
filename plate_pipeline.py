"""OpenCV number plate localization and character segmentation pipeline.

Supports Indian single-line plates (aspect ratio ~4.0-5.5) and two-line rear
two-wheeler plates (aspect ratio ~1.2-2.2) without using YOLO or external OCR.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

# Indian number plate aspect ratio bounds (width / height)
PLATE_MIN_ASPECT = 1.2
PLATE_MAX_ASPECT = 5.5


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Convert grayscale or BGRA images to 3-channel BGR."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _is_valid_plate_box(
    x: int,
    y: int,
    w: int,
    h: int,
    work_w: int,
    work_h: int,
    min_aspect: float,
    max_aspect: float,
) -> bool:
    if w < 38 or h < 14:
        return False
    work_area = float(work_w * work_h)
    box_area = float(w * h)
    if box_area < work_area * 0.0012 or box_area > work_area * 0.40:
        return False
    aspect = w / float(h)
    return min_aspect <= aspect <= max_aspect


def _score_plate_candidate(
    gray_roi: np.ndarray,
    edge_roi: np.ndarray,
    extent: float,
    is_quad: bool,
    y: int,
    h: int,
    work_h: int,
    aspect: float,
) -> float:
    box_area = float(max(gray_roi.shape[0] * gray_roi.shape[1], 1))
    edge_density = float(np.count_nonzero(edge_roi)) / box_area
    if edge_density < 0.04:
        return -1.0

    # Contrast and bright-background plate signature (white/yellow Indian plates have high luminance)
    mean_lum = float(np.mean(gray_roi))
    std_lum = float(np.std(gray_roi))
    if std_lum < 22.0:
        return -1.0

    # Ideal aspect ratios: ~1.7-2.2 for two-line rear plates, ~3.8-4.8 for single-line plates
    dist_single = abs(aspect - 4.2)
    dist_double = abs(aspect - 1.95)
    aspect_score = 1.0 / (1.0 + 0.30 * min(dist_single, dist_double))

    # Plates are rarely pinned at the very top edge of a road scene
    cy_norm = (y + h * 0.5) / max(float(work_h), 1.0)
    pos_factor = 0.55 + 0.55 * cy_norm if cy_norm >= 0.15 else 0.35

    # Count distinct high-contrast dark strokes inside (real plates contain ~5-12 char blobs)
    _, otsu = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(otsu, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rh, rw = gray_roi.shape[:2]
    char_like = 0
    for c in cnts:
        _, _, cw, ch = cv2.boundingRect(c)
        if 0.18 * rh <= ch <= 0.65 * rh and 0.03 * rw <= cw <= 0.25 * rw and 0.15 <= (cw / max(ch, 1)) <= 1.2:
            char_like += 1
    char_score = min(char_like, 12) / 10.0

    # Reward crisp 4-sided rectangularity and high bright plate surface ratio
    light_ratio = float(np.mean(gray_roi > 155))
    plate_surface_score = 0.6 * min(light_ratio / 0.55, 1.0) + 0.4 * min(mean_lum / 180.0, 1.0)

    quad_bonus = 0.28 if is_quad else 0.0
    extent_score = min(extent, 1.0)
    contrast_score = min(std_lum / 75.0, 1.2)
    # Penalize chaotic foliage/building textures with excessive edge density
    edge_score = 1.0 - min(abs(edge_density - 0.16) / 0.24, 1.0)

    raw_score = (
        0.26 * extent_score
        + 0.22 * plate_surface_score
        + 0.22 * char_score
        + 0.14 * contrast_score
        + 0.10 * edge_score
        + 0.06 * aspect_score
        + quad_bonus
    )
    return float(raw_score * pos_factor)


def _dedupe_candidates(
    candidates: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]],
    iou_threshold: float = 0.5,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
    """Suppress overlapping duplicate boxes, keeping the highest-scoring crop."""
    ordered = sorted(candidates, key=lambda item: item[2], reverse=True)
    kept: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]] = []

    for cand in ordered:
        _, (x1, y1, w1, h1), _ = cand
        overlap = False
        for _, (x2, y2, w2, h2), _ in kept:
            ix1 = max(x1, x2)
            iy1 = max(y1, y2)
            ix2 = min(x1 + w1, x2 + w2)
            iy2 = min(y1 + h1, y2 + h2)
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            union = w1 * h1 + w2 * h2 - inter
            if union > 0 and (inter / float(union)) >= iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    return kept


def find_plate_candidates(
    frame: np.ndarray,
    min_aspect: float = PLATE_MIN_ASPECT,
    max_aspect: float = PLATE_MAX_ASPECT,
    max_candidates: int = 5,
) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
    """Locate and rank plausible license plate ROIs in a BGR frame.

    Steps:
        1. Bilateral filter to suppress noise while keeping character edges sharp.
        2. Canny edge detection.
        3. Horizontal morphological closing to fuse character strokes into blobs.
        4. Combine closed-blob contours with direct rectangular Canny contours,
           filtered by Indian plate aspect ratio (1.2 to 5.5) and scored by
           rectangularity, contrast, luminance, and internal character strokes.

    Returns:
        Sorted list of ``(plate_bgr, (x, y, w, h), score)`` tuples in original
        frame coordinates.
    """
    if frame is None or frame.size == 0:
        return []

    bgr = _ensure_bgr(frame)
    orig_h, orig_w = bgr.shape[:2]

    # Preserve crisp plate border lines up to 1280px before scaling down
    target_max_dim = 1280
    scale = 1.0
    if max(orig_h, orig_w) > target_max_dim:
        scale = target_max_dim / float(max(orig_h, orig_w))
        work = cv2.resize(bgr, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        work = bgr

    work_h, work_w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)
    edges = cv2.Canny(filtered, threshold1=30, threshold2=200)

    # Pass A: Horizontal morphological closing bridges gaps between adjacent characters
    kw = max(13, min(31, int(work_w * 0.03) | 1))
    kh = max(3, min(9, int(work_h * 0.008) | 1))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, horiz_kernel, iterations=2)

    # Light vertical closing joins two-line rear plate character rows
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(3, kh)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, vert_kernel, iterations=1)

    closed_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Pass B: Direct Canny contours with RETR_LIST catch crisp framed plates nested inside bike silhouettes
    direct_contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]] = []
    inv_scale = 1.0 / scale

    def _add_contour(cnt: np.ndarray, is_direct: bool) -> None:
        area = cv2.contourArea(cnt)
        if area < 400:
            return
        x, y, w, h = cv2.boundingRect(cnt)
        if not _is_valid_plate_box(x, y, w, h, work_w, work_h, min_aspect, max_aspect):
            return
        extent = area / max(float(w * h), 1.0)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        is_quad = len(approx) == 4 and extent >= 0.72

        # Direct Canny pass requires strong rectangularity to ignore irregular noise
        if is_direct and not (is_quad or extent >= 0.78):
            return
        if not is_direct and extent < 0.42:
            return

        gray_roi = gray[y : y + h, x : x + w]
        edge_roi = edges[y : y + h, x : x + w]
        aspect = w / float(h)
        score = _score_plate_candidate(gray_roi, edge_roi, extent, is_quad, y, h, work_h, aspect)
        if score <= 0.0:
            return

        pad_x = max(2, int(w * 0.04))
        pad_y = max(2, int(h * 0.06))
        ox1 = max(0, int((x - pad_x) * inv_scale))
        oy1 = max(0, int((y - pad_y) * inv_scale))
        ox2 = min(orig_w, int((x + w + pad_x) * inv_scale))
        oy2 = min(orig_h, int((y + h + pad_y) * inv_scale))
        ow, oh = ox2 - ox1, oy2 - oy1
        if ow < 20 or oh < 10:
            return
        crop = bgr[oy1:oy2, ox1:ox2].copy()
        candidates.append((crop, (ox1, oy1, ow, oh), score))

    for cnt in closed_contours:
        _add_contour(cnt, is_direct=False)
    for cnt in direct_contours:
        _add_contour(cnt, is_direct=True)

    candidates = _dedupe_candidates(candidates)
    return candidates[:max_candidates]


def find_plate_roi(frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """Return the highest-scoring Indian number plate ROI and its bbox.

    Args:
        frame: Input image/frame in BGR format.

    Returns:
        ``(plate_bgr, (x, y, w, h))`` if a plate candidate is detected,
        otherwise ``(None, None)``.
    """
    candidates = find_plate_candidates(frame, max_candidates=1)
    if not candidates:
        return None, None
    plate_bgr, bbox, _ = candidates[0]
    return plate_bgr, bbox


def _remove_nested_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Filter out bounding boxes wholly contained inside another larger box."""
    kept: List[Tuple[int, int, int, int]] = []
    for i, (x1, y1, w1, h1) in enumerate(boxes):
        is_inside = False
        for j, (x2, y2, w2, h2) in enumerate(boxes):
            if i == j:
                continue
            if x1 >= x2 - 1 and y1 >= y2 - 1 and (x1 + w1) <= (x2 + w2 + 1) and (y1 + h1) <= (y2 + h2 + 1):
                if w2 * h2 > w1 * h1:
                    is_inside = True
                    break
        if not is_inside:
            kept.append((x1, y1, w1, h1))
    return kept


def _sort_boxes_row_wise(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Sort character boxes row-wise (top-to-bottom), then left-to-right."""
    if len(boxes) <= 1:
        return boxes

    heights = [h for (_, _, _, h) in boxes]
    median_h = float(np.median(heights))
    row_threshold = max(8.0, 0.55 * median_h)

    # Sort primarily by vertical center first to cluster rows greedily
    by_center = sorted(boxes, key=lambda b: b[1] + b[3] * 0.5)
    rows: List[List[Tuple[int, int, int, int]]] = []

    for box in by_center:
        cy = box[1] + box[3] * 0.5
        if not rows:
            rows.append([box])
            continue
        row_cy = float(np.mean([b[1] + b[3] * 0.5 for b in rows[-1]]))
        if abs(cy - row_cy) <= row_threshold:
            rows[-1].append(box)
        else:
            rows.append([box])

    # Sort rows top-to-bottom by mean vertical center, and each row left-to-right by x
    rows.sort(key=lambda r: float(np.mean([b[1] + b[3] * 0.5 for b in r])))
    ordered: List[Tuple[int, int, int, int]] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        ordered.extend(row)
    return ordered


def _resize_with_padding(char_binary: np.ndarray, size: int = 32) -> np.ndarray:
    """Pad a binary character crop to a square canvas and resize to size x size."""
    h, w = char_binary.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)

    # Leave a small border so strokes do not touch image edges
    inner = max(8, size - 6)
    scale = min(inner / float(w), inner / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        char_binary,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    canvas = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - new_h) // 2
    x_off = (size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _extract_char_boxes(thresh: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Extract plausible character bounding boxes from a binary plate mask."""
    plate_h, plate_w = thresh.shape[:2]
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Reject border noise touching exact outer edge of the plate image
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if area < 25:
            continue

        height_ratio = h / float(plate_h)
        width_ratio = w / float(plate_w)
        aspect = w / float(max(h, 1))

        # Support both single-line plates (taller chars) and two-line plates (smaller chars)
        if not (0.18 <= height_ratio <= 0.90):
            continue
        if not (0.012 <= width_ratio <= 0.35):
            continue
        if not (0.10 <= aspect <= 1.25):
            continue

        # Exclude thin vertical plate border lines near left/right edge
        if (x <= 1 or x + w >= plate_w - 1) and aspect < 0.2:
            continue

        # Exclude near-solid blobs or almost empty noise
        fill_ratio = float(np.count_nonzero(thresh[y : y + h, x : x + w])) / max(float(w * h), 1.0)
        if not (0.12 <= fill_ratio <= 0.92):
            continue

        boxes.append((x, y, w, h))

    boxes = _remove_nested_boxes(boxes)

    # Consistency filter when enough candidates are found (prune stray specks)
    if len(boxes) >= 4:
        med_h = float(np.median([b[3] for b in boxes]))
        boxes = [b for b in boxes if 0.50 * med_h <= b[3] <= 1.65 * med_h]

    return _sort_boxes_row_wise(boxes)


def segment_characters_with_boxes(
    plate_bgr: np.ndarray,
    char_size: int = 32,
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """Segment plate characters into sorted 32x32 grayscale images and bboxes.

    Tries standard dark-text-on-light-background polarity first (`THRESH_BINARY_INV`)
    and falls back to inverted polarity if more plausible characters are detected
    (e.g., light text on dark/green commercial plates).
    """
    if plate_bgr is None or plate_bgr.size == 0:
        return [], []

    bgr = _ensure_bgr(plate_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Upscale small crops so adaptive thresholding separates thin strokes cleanly
    target_h = 120
    scale = 1.0
    if gray.shape[0] < target_h:
        scale = target_h / float(max(gray.shape[0], 1))
        new_w = max(32, int(round(gray.shape[1] * scale)))
        gray = cv2.resize(gray, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block_size = max(11, (min(gray.shape[:2]) // 6) | 1)

    thresh_dark_text = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 10
    )
    thresh_light_text = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -10
    )

    # Light open removes 1-pixel speckles without breaking thin strokes
    small_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh_dark_text = cv2.morphologyEx(thresh_dark_text, cv2.MORPH_OPEN, small_kernel)
    thresh_light_text = cv2.morphologyEx(thresh_light_text, cv2.MORPH_OPEN, small_kernel)

    boxes_dark = _extract_char_boxes(thresh_dark_text)
    boxes_light = _extract_char_boxes(thresh_light_text)

    if len(boxes_light) > len(boxes_dark):
        chosen_thresh, chosen_boxes = thresh_light_text, boxes_light
    else:
        chosen_thresh, chosen_boxes = thresh_dark_text, boxes_dark

    chars: List[np.ndarray] = []
    orig_boxes: List[Tuple[int, int, int, int]] = []
    inv_scale = 1.0 / scale

    for x, y, w, h in chosen_boxes:
        crop = chosen_thresh[y : y + h, x : x + w]
        chars.append(_resize_with_padding(crop, size=char_size))
        orig_boxes.append((
            int(round(x * inv_scale)),
            int(round(y * inv_scale)),
            max(1, int(round(w * inv_scale))),
            max(1, int(round(h * inv_scale))),
        ))

    return chars, orig_boxes


def segment_characters(plate_bgr: np.ndarray, char_size: int = 32) -> List[np.ndarray]:
    """Segment characters from a plate BGR crop into sorted 32x32 grayscale masks.

    Args:
        plate_bgr: Cropped license plate image in BGR format.
        char_size: Output square dimension for each character crop (default: 32).

    Returns:
        List of ``char_size x char_size`` uint8 grayscale character images ordered
        row-wise (top-to-bottom) then left-to-right.
    """
    chars, _ = segment_characters_with_boxes(plate_bgr, char_size=char_size)
    return chars
