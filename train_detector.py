"""Kaggle-ready training script for CustomGridDetector with optional GWO tuning.

Supports two annotation formats (auto-detected):
  1. YOLO `.txt` labels (supports `images/train`+`labels/train`,
     `train/images`+`train/labels`, or flat `images/`+`labels/`).
  2. COCO `_annotations.coco.json` (supports `train/`+`valid/` subfolders or a
     single JSON file with automatic train/val split).

Features:
  - Custom multi-part grid loss:
      * Objectness: BCEWithLogitsLoss (empty cells down-weighted by `lambda_noobj`)
      * Box coords: SmoothL1Loss on sigmoid(tx, ty, w, h) where obj == 1
      * Classification: CrossEntropyLoss where obj == 1
  - Optional `--tune-gwo` flag integrating `gwo.GreyWolfOptimizer` to optimize
    `[log10_lr, lambda_box, lambda_noobj, dropout]`, plotting convergence to
    `static/gwo_convergence.png` and saving `static/gwo_results.json`.
  - Auto-detects CUDA (with AMP mixed precision on GPU, e.g., Kaggle T4).
  - Uses `argparse.parse_known_args()` so it runs cleanly in Kaggle notebooks.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from cnn_model import get_device
from detector_model import (
    DEFAULT_GRID_SIZE,
    DEFAULT_INPUT_SIZE,
    DETECTOR_CLASSES,
    CustomGridDetector,
    save_detector_checkpoint,
)
from gwo import GreyWolfOptimizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "detector"
DEFAULT_OUTPUT_PATH = BASE_DIR / "best_detector.pth"
DEFAULT_PLOT_PATH = BASE_DIR / "static" / "gwo_convergence.png"
DEFAULT_META_PATH = BASE_DIR / "static" / "gwo_results.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Canonical class alias mapping for Roboflow / public helmet & plate datasets
CLASS_ALIASES: Dict[str, int] = {
    "motorcycle": 0,
    "motorbike": 0,
    "bike": 0,
    "two_wheeler": 0,
    "twowheeler": 0,
    "scooter": 0,
    "moped": 0,
    "person": 1,
    "rider": 1,
    "human": 1,
    "driver": 1,
    "pillion": 1,
    "helmet": 2,
    "with_helmet": 2,
    "withhelmet": 2,
    "helmet_on": 2,
    "wear_helmet": 2,
    "no_helmet": 3,
    "without_helmet": 3,
    "withouthelmet": 3,
    "nohelmet": 3,
    "non_helmet": 3,
    "head": 3,
    "number_plate": 4,
    "license_plate": 4,
    "licence_plate": 4,
    "plate": 4,
    "numberplate": 4,
    "licenseplate": 4,
    "num_plate": 4,
    "reg_plate": 4,
}

# Collision priority when two object centers land inside the same 10x10 grid cell
# Prefer smaller, critical safety/ID targets over large motorcycle boxes
CELL_PRIORITY: Dict[int, int] = {
    0: 1,  # motorcycle
    1: 2,  # person
    2: 3,  # helmet
    3: 4,  # no_helmet
    4: 5,  # number_plate
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_name(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def map_class_name(name: str) -> Optional[int]:
    """Map an external dataset class label to canonical DETECTOR_CLASSES index."""
    norm = _normalize_name(name)
    if norm in CLASS_ALIASES:
        return CLASS_ALIASES[norm]
    if norm in DETECTOR_CLASSES:
        return DETECTOR_CLASSES.index(norm)
    # Fuzzy substring fallbacks ordered from most specific to least specific
    if any(k in norm for k in ("without_helmet", "no_helmet", "non_helmet", "nohelmet")):
        return 3
    if "helmet" in norm:
        return 2
    if "plate" in norm:
        return 4
    if any(k in norm for k in ("motor", "bike", "scooter", "moped")):
        return 0
    if any(k in norm for k in ("person", "rider", "human")):
        return 1
    return None


def _parse_yaml_class_names(yaml_path: Path) -> Optional[List[str]]:
    """Lightweight parser for `names:` in YOLO `data.yaml` (no PyYAML required)."""
    if not yaml_path.is_file():
        return None
    text = yaml_path.read_text(encoding="utf-8", errors="ignore")
    # Try PyYAML first if available
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if isinstance(data, dict) and "names" in data:
            names = data["names"]
            if isinstance(names, list):
                return [str(n) for n in names]
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
    except Exception:
        pass

    # Fallback regex parser for inline list: names: ['helmet', 'no_helmet', ...]
    inline = re.search(r"^\s*names\s*:\s*\[([^\]]+)\]", text, flags=re.MULTILINE)
    if inline:
        items = [part.strip().strip("'\"") for part in inline.group(1).split(",") if part.strip()]
        return items if items else None

    # Fallback block list:
    # names:
    #   - helmet
    #   - no_helmet
    block_match = re.search(r"^\s*names\s*:\s*\n((?:\s*(?:-|\d+:).+\n?)+)", text, flags=re.MULTILINE)
    if block_match:
        items = []
        for line in block_match.group(1).splitlines():
            m = re.match(r"\s*(?:-|\d+:)\s*['\"]?([^'\"\n]+?)['\"]?\s*$", line)
            if m:
                items.append(m.group(1).strip())
        return items if items else None

    return None


def _build_id_map(raw_names: Optional[List[str]]) -> Optional[Dict[int, int]]:
    """Build {source_class_id: canonical_class_id} mapping."""
    if not raw_names:
        return None
    mapping: Dict[int, int] = {}
    for idx, raw_name in enumerate(raw_names):
        mapped = map_class_name(raw_name)
        if mapped is not None:
            mapping[idx] = mapped
    return mapping if mapping else None


def _collect_yolo_pairs(
    images_dir: Path,
    labels_dir: Path,
    id_map: Optional[Dict[int, int]],
) -> List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]:
    """Read (image_path, boxes) pairs from a YOLO images/ + labels/ directory pair."""
    samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []
    if not images_dir.is_dir():
        return samples

    for img_path in sorted(images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = img_path.relative_to(images_dir)
        lbl_path = (labels_dir / rel).with_suffix(".txt")
        boxes: List[Tuple[int, float, float, float, float]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    raw_cls = int(float(parts[0]))
                    cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                except ValueError:
                    continue
                if id_map is not None:
                    cls_id = id_map.get(raw_cls)
                    if cls_id is None:
                        continue
                else:
                    if not (0 <= raw_cls < len(DETECTOR_CLASSES)):
                        continue
                    cls_id = raw_cls
                if w <= 0.0 or h <= 0.0:
                    continue
                cx = float(np.clip(cx, 0.0, 1.0))
                cy = float(np.clip(cy, 0.0, 1.0))
                w = float(np.clip(w, 1e-4, 1.0))
                h = float(np.clip(h, 1e-4, 1.0))
                boxes.append((cls_id, cx, cy, w, h))
        samples.append((img_path, boxes))
    return samples


def _collect_coco_pairs(
    json_path: Path,
    images_dir: Optional[Path] = None,
) -> List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]:
    """Read (image_path, normalized_boxes) pairs from a COCO annotations JSON file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    base_dir = images_dir if images_dir is not None else json_path.parent

    cat_map: Dict[int, int] = {}
    for cat in data.get("categories", []):
        mapped = map_class_name(str(cat.get("name", "")))
        if mapped is not None:
            cat_map[int(cat["id"])] = mapped

    img_lookup: Dict[int, Tuple[Path, float, float]] = {}
    for img in data.get("images", []):
        file_name = str(img.get("file_name", ""))
        candidate = base_dir / file_name
        if not candidate.is_file():
            candidate = json_path.parent / file_name
        if not candidate.is_file():
            continue
        w = float(img.get("width", 0))
        h = float(img.get("height", 0))
        if w <= 0 or h <= 0:
            im = cv2.imread(str(candidate))
            if im is None:
                continue
            h, w = float(im.shape[0]), float(im.shape[1])
        img_lookup[int(img["id"])] = (candidate, w, h)

    boxes_by_img: Dict[int, List[Tuple[int, float, float, float, float]]] = {
        img_id: [] for img_id in img_lookup
    }
    for ann in data.get("annotations", []):
        img_id = int(ann.get("image_id", -1))
        if img_id not in img_lookup:
            continue
        cat_id = int(ann.get("category_id", -1))
        cls_id = cat_map.get(cat_id)
        if cls_id is None:
            continue
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        x, y, bw, bh = [float(v) for v in bbox]
        if bw <= 0 or bh <= 0:
            continue
        _, iw, ih = img_lookup[img_id]
        cx = float(np.clip((x + bw * 0.5) / iw, 0.0, 1.0))
        cy = float(np.clip((y + bh * 0.5) / ih, 0.0, 1.0))
        wn = float(np.clip(bw / iw, 1e-4, 1.0))
        hn = float(np.clip(bh / ih, 1e-4, 1.0))
        boxes_by_img[img_id].append((cls_id, cx, cy, wn, hn))

    return [(path, boxes_by_img[img_id]) for img_id, (path, _, _) in sorted(img_lookup.items())]


def load_dataset_splits(
    data_dir: Path,
    dataset_format: str = "auto",
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
           List[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
           str]:
    """Load train and validation sample lists from YOLO or COCO dataset layout."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Detector dataset directory not found: {data_dir}\n"
            "Provide either:\n"
            "  - YOLO format: data/detector/images/{train,val} + labels/{train,val}\n"
            "                 or Roboflow layout: data/detector/train/{images,labels} + valid/{images,labels}\n"
            "  - COCO format: data/detector/train/_annotations.coco.json + valid/_annotations.coco.json\n"
            "                 or a single _annotations.coco.json file."
        )

    fmt = dataset_format.lower()
    coco_files = sorted(data_dir.rglob("_annotations.coco.json"))
    if fmt == "auto":
        fmt = "coco" if coco_files else "yolo"

    train_samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []
    val_samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []

    if fmt == "coco":
        if not coco_files:
            coco_files = sorted(data_dir.rglob("*.json"))
        if not coco_files:
            raise FileNotFoundError(f"No COCO annotation JSON files found under {data_dir}")

        for jf in coco_files:
            parent_name = jf.parent.name.lower()
            pairs = _collect_coco_pairs(jf)
            if parent_name in ("val", "valid", "validation"):
                val_samples.extend(pairs)
            elif parent_name == "train":
                train_samples.extend(pairs)
            else:
                train_samples.extend(pairs)
    else:
        raw_names = _parse_yaml_class_names(data_dir / "data.yaml")
        id_map = _build_id_map(raw_names)

        # Layout A: data/train/images + data/train/labels (Roboflow)
        if (data_dir / "train" / "images").is_dir():
            train_samples = _collect_yolo_pairs(
                data_dir / "train" / "images", data_dir / "train" / "labels", id_map
            )
            for val_name in ("valid", "val", "validation"):
                if (data_dir / val_name / "images").is_dir():
                    val_samples = _collect_yolo_pairs(
                        data_dir / val_name / "images", data_dir / val_name / "labels", id_map
                    )
                    break
        # Layout B: data/images/train + data/labels/train (Ultralytics-style directory tree)
        elif (data_dir / "images" / "train").is_dir():
            train_samples = _collect_yolo_pairs(
                data_dir / "images" / "train", data_dir / "labels" / "train", id_map
            )
            for val_name in ("val", "valid", "validation"):
                if (data_dir / "images" / val_name).is_dir():
                    val_samples = _collect_yolo_pairs(
                        data_dir / "images" / val_name, data_dir / "labels" / val_name, id_map
                    )
                    break
        # Layout C: flat data/images + data/labels
        elif (data_dir / "images").is_dir() and (data_dir / "labels").is_dir():
            train_samples = _collect_yolo_pairs(data_dir / "images", data_dir / "labels", id_map)
        else:
            # Layout D: images & .txt labels directly inside data_dir
            train_samples = _collect_yolo_pairs(data_dir, data_dir, id_map)

    if not train_samples:
        raise FileNotFoundError(
            f"No training images found in {data_dir} (detected format: {fmt})."
        )

    # Automatic deterministic train/val split when no explicit val folder exists
    if not val_samples:
        if len(train_samples) < 2:
            val_samples = list(train_samples)
        else:
            rng = np.random.default_rng(seed)
            indices = np.arange(len(train_samples))
            rng.shuffle(indices)
            n_val = max(1, int(round(len(indices) * val_split)))
            if len(indices) - n_val < 1:
                n_val = len(indices) - 1
            val_idx = set(indices[:n_val].tolist())
            val_samples = [s for i, s in enumerate(train_samples) if i in val_idx]
            train_samples = [s for i, s in enumerate(train_samples) if i not in val_idx]

    return train_samples, val_samples, fmt


def encode_targets_grid(
    boxes: Sequence[Tuple[int, float, float, float, float]],
    grid_size: int = DEFAULT_GRID_SIZE,
) -> np.ndarray:
    """Encode normalized (cls, cx, cy, w, h) boxes into a (S, S, 6) target tensor.

    Channels: [obj, tx, ty, w, h, class_id]
    """
    target = np.zeros((grid_size, grid_size, 6), dtype=np.float32)
    priorities = np.zeros((grid_size, grid_size), dtype=np.int32)

    for cls_id, cx, cy, w, h in boxes:
        gx = min(grid_size - 1, max(0, int(cx * grid_size)))
        gy = min(grid_size - 1, max(0, int(cy * grid_size)))
        prio = CELL_PRIORITY.get(int(cls_id), 1)

        if target[gy, gx, 0] > 0.5 and prio < priorities[gy, gx]:
            continue

        tx = float(np.clip(cx * grid_size - gx, 0.0, 1.0))
        ty = float(np.clip(cy * grid_size - gy, 0.0, 1.0))
        target[gy, gx, 0] = 1.0
        target[gy, gx, 1] = tx
        target[gy, gx, 2] = ty
        target[gy, gx, 3] = float(np.clip(w, 1e-4, 1.0))
        target[gy, gx, 4] = float(np.clip(h, 1e-4, 1.0))
        target[gy, gx, 5] = float(cls_id)
        priorities[gy, gx] = prio

    return target


class GridDetectionDataset(Dataset):
    """PyTorch Dataset yielding (3x320x320 tensor, 10x10x6 grid target)."""

    def __init__(
        self,
        samples: Sequence[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
        input_size: int = DEFAULT_INPUT_SIZE,
        grid_size: int = DEFAULT_GRID_SIZE,
        augment: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.input_size = int(input_size)
        self.grid_size = int(grid_size)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_sample(
        self,
        rgb: np.ndarray,
        boxes: List[Tuple[int, float, float, float, float]],
    ) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
        out_boxes = list(boxes)

        # Random horizontal flip
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            out_boxes = [(c, 1.0 - cx, cy, w, h) for (c, cx, cy, w, h) in out_boxes]

        # Random brightness & contrast jitter
        if random.random() < 0.7:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-18.0, 18.0)
            rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return rgb, out_boxes

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, boxes = self.samples[idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            rgb = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            boxes = []
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)

        if self.augment:
            rgb, boxes = self._augment_sample(rgb, boxes)

        img_tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        target_np = encode_targets_grid(boxes, grid_size=self.grid_size)
        target_tensor = torch.from_numpy(target_np)
        return img_tensor, target_tensor


class GridDetectionLoss(nn.Module):
    """Multi-part grid detection loss: BCE objectness + SmoothL1 box + CE class."""

    def __init__(
        self,
        lambda_box: float = 5.0,
        lambda_noobj: float = 0.5,
        lambda_cls: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_box = float(lambda_box)
        self.lambda_noobj = float(lambda_noobj)
        self.lambda_cls = float(lambda_cls)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.smooth_l1 = nn.SmoothL1Loss(reduction="sum")
        self.ce = nn.CrossEntropyLoss(reduction="sum")

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss.

        Args:
            preds: Raw detector output of shape ``(B, 5 + C, S, S)``.
            targets: Encoded target grid of shape ``(B, S, S, 6)`` where the
                last dim is ``[obj, tx, ty, w, h, class_id]``.
        """
        # (B, S, S, 5 + C)
        p = preds.permute(0, 2, 3, 1).contiguous()
        batch_size = float(max(p.size(0), 1))

        obj_logits = p[..., 0]
        box_pred = torch.sigmoid(p[..., 1:5])
        cls_logits = p[..., 5:]

        obj_target = targets[..., 0]
        box_target = targets[..., 1:5]
        cls_target = targets[..., 5].long()

        obj_mask = obj_target > 0.5
        noobj_mask = ~obj_mask
        num_pos = float(obj_mask.sum().item())
        pos_denom = max(num_pos, 1.0)

        # 1. Objectness loss (down-weight empty cells with lambda_noobj)
        bce_all = self.bce(obj_logits, obj_target)
        obj_weights = torch.where(obj_mask, torch.ones_like(obj_target), torch.full_like(obj_target, self.lambda_noobj))
        obj_loss = (bce_all * obj_weights).sum() / max(batch_size * 4.0, pos_denom)

        # 2. Bounding box regression loss (only where obj == 1)
        if obj_mask.any():
            box_loss = self.smooth_l1(box_pred[obj_mask], box_target[obj_mask]) / pos_denom
            cls_loss = self.ce(cls_logits[obj_mask], cls_target[obj_mask]) / pos_denom
        else:
            box_loss = preds.sum() * 0.0
            cls_loss = preds.sum() * 0.0

        total_loss = obj_loss + self.lambda_box * box_loss + self.lambda_cls * cls_loss
        components = {
            "total": float(total_loss.detach().item()),
            "obj": float(obj_loss.detach().item()),
            "box": float(box_loss.detach().item()),
            "cls": float(cls_loss.detach().item()),
        }
        return total_loss, components


def evaluate_detector(
    model: CustomGridDetector,
    val_loader: DataLoader,
    criterion: GridDetectionLoss,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    sums = {"total": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
    batches = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            preds = model(images)
            _, parts = criterion(preds, targets)
            for k in sums:
                sums[k] += parts[k]
            batches += 1
    if batches == 0:
        return float("inf"), sums
    avg = {k: v / batches for k, v in sums.items()}
    return avg["total"], avg


def train_detector_epochs(
    model: CustomGridDetector,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float,
    lambda_box: float,
    lambda_noobj: float,
    lambda_cls: float,
    epochs: int,
    device: torch.device,
    use_scheduler: bool = True,
    verbose: bool = True,
) -> Tuple[float, Dict[str, torch.Tensor]]:
    criterion = GridDetectionLoss(
        lambda_box=lambda_box,
        lambda_noobj=lambda_noobj,
        lambda_cls=lambda_cls,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        if use_scheduler
        else None
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_total = 0.0
        tr_obj = 0.0
        tr_box = 0.0
        tr_cls = 0.0
        batches = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    preds = model(images)
                    loss, parts = criterion(preds, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(images)
                loss, parts = criterion(preds, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            tr_total += parts["total"]
            tr_obj += parts["obj"]
            tr_box += parts["box"]
            tr_cls += parts["cls"]
            batches += 1

        if scheduler is not None:
            scheduler.step()

        val_loss, val_parts = evaluate_detector(model, val_loader, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            denom = max(batches, 1)
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train={tr_total/denom:.4f} (obj={tr_obj/denom:.3f}, box={tr_box/denom:.3f}, cls={tr_cls/denom:.3f}) | "
                f"val={val_loss:.4f} (obj={val_parts['obj']:.3f}, box={val_parts['box']:.3f}, cls={val_parts['cls']:.3f})"
            )

    return best_val_loss, best_state


def plot_gwo_convergence(
    history: List[float],
    best_params: Dict[str, float],
    output_path: Path,
) -> None:
    """Save a dark-themed GWO convergence plot compatible with the dashboard UI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iterations = list(range(1, len(history) + 1))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    bg = "#0f141c"
    panel = "#151c27"
    grid_color = "#263142"
    text_color = "#e6edf5"
    muted = "#8b98ad"
    accent = "#38bdf8"

    fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel)

    ax.plot(
        iterations,
        history,
        color=accent,
        linewidth=2.4,
        marker="o",
        markersize=7,
        markerfacecolor="#0f141c",
        markeredgewidth=2.2,
        markeredgecolor=accent,
        label="Best Validation Loss (Alpha Wolf)",
    )
    ax.fill_between(iterations, history, max(history) * 1.05, color=accent, alpha=0.08)

    ax.set_title(
        "Grey Wolf Optimization (GWO) — Detector Tuning Curve",
        color=text_color,
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Iteration", color=muted, fontsize=10, labelpad=8)
    ax.set_ylabel("Best Validation Loss", color=muted, fontsize=10, labelpad=8)
    ax.set_xticks(iterations)
    ax.tick_params(colors=muted, labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.7, color=grid_color, alpha=0.8)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(grid_color)

    subtitle = (
        f"Best: lr={best_params['lr']:.2e} | lambda_box={best_params['lambda_box']:.2f} | "
        f"lambda_noobj={best_params['lambda_noobj']:.2f} | dropout={best_params['dropout']:.2f}"
    )
    fig.text(0.5, 0.015, subtitle, ha="center", color=muted, fontsize=8.6)
    ax.legend(frameon=False, labelcolor=text_color, loc="upper right", fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CustomGridDetector on YOLO or COCO multi-class datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA_DIR],
        help="One or more dataset directories (each with its own data.yaml or COCO JSON).",
    )
    parser.add_argument("--format", choices=["auto", "yolo", "coco"], default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-box", type=float, default=5.0)
    parser.add_argument("--lambda-noobj", type=float, default=0.5)
    parser.add_argument("--lambda-cls", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    # Optional Grey Wolf Optimization tuning
    parser.add_argument("--tune-gwo", action="store_true", help="Run GWO hyperparameter search first.")
    parser.add_argument("--wolves", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--search-epochs", type=int, default=3)

    # parse_known_args keeps Kaggle/Jupyter notebook flags (-f kernel.json) from failing
    args, _unknown = parser.parse_known_args(argv)
    return args


def _count_boxes_by_class(
    samples: Sequence[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
) -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in DETECTOR_CLASSES}
    for _, boxes in samples:
        for cls_id, *_ in boxes:
            if 0 <= cls_id < len(DETECTOR_CLASSES):
                counts[DETECTOR_CLASSES[cls_id]] += 1
    return counts


def _resolve_dataset_root(data_dir: Path) -> Path:
    """Handle Kaggle zip extractions that wrap data.yaml/train inside one extra subfolder."""
    if not data_dir.is_dir():
        return data_dir
    if (
        (data_dir / "data.yaml").is_file()
        or (data_dir / "train").is_dir()
        or (data_dir / "images").is_dir()
        or list(data_dir.glob("*_annotations.coco.json"))
    ):
        return data_dir
    subdirs = [d for d in sorted(data_dir.iterdir()) if d.is_dir()]
    if len(subdirs) == 1:
        sub = subdirs[0]
        if (
            (sub / "data.yaml").is_file()
            or (sub / "train").is_dir()
            or (sub / "images").is_dir()
            or list(sub.rglob("_annotations.coco.json"))
        ):
            return sub
    return data_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    print(f"[INFO] Device: {device}")

    train_samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []
    val_samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []
    formats_seen: List[str] = []

    try:
        for raw_dir in args.data_dir:
            ds_dir = _resolve_dataset_root(raw_dir)
            tr, va, ds_fmt = load_dataset_splits(
                data_dir=ds_dir,
                dataset_format=args.format,
                val_split=args.val_split,
                seed=args.seed,
            )
            train_samples.extend(tr)
            val_samples.extend(va)
            formats_seen.append(ds_fmt.upper())
            ds_counts = _count_boxes_by_class(tr + va)
            print(
                f"[INFO] Dataset '{ds_dir.name}' ({ds_fmt.upper()}) | "
                f"train={len(tr)} | val={len(va)} | boxes={ds_counts}"
            )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    fmt = "+".join(sorted(set(formats_seen)))
    grid_size = max(1, args.input_size // 32)
    total_counts = _count_boxes_by_class(train_samples + val_samples)
    print(
        f"[INFO] Combined ({fmt}) | train={len(train_samples)} | val={len(val_samples)} | "
        f"input={args.input_size}x{args.input_size} | grid={grid_size}x{grid_size} | "
        f"classes={DETECTOR_CLASSES}"
    )
    print(f"[INFO] Combined box counts: {total_counts}")

    train_ds = GridDetectionDataset(train_samples, input_size=args.input_size, grid_size=grid_size, augment=True)
    val_ds = GridDetectionDataset(val_samples, input_size=args.input_size, grid_size=grid_size, augment=False)

    num_workers = args.num_workers if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    best_lr = float(args.lr)
    best_lambda_box = float(args.lambda_box)
    best_lambda_noobj = float(args.lambda_noobj)
    best_dropout = float(args.dropout)
    gwo_meta: Optional[Dict[str, Any]] = None

    if args.tune_gwo:
        print(
            f"[INFO] Running GWO hyperparameter tuning: {args.wolves} wolves, "
            f"{args.iterations} iterations, {args.search_epochs} epochs/wolf"
        )
        # Search vector: [log10_lr, lambda_box, lambda_noobj, dropout]
        bounds = [
            (-4.0, -2.3),
            (2.0, 10.0),
            (0.1, 0.8),
            (0.05, 0.45),
        ]
        eval_idx = {"n": 0}

        def fitness_fn(pos: np.ndarray) -> float:
            eval_idx["n"] += 1
            cand_lr = float(10.0 ** float(pos[0]))
            cand_box = float(pos[1])
            cand_noobj = float(pos[2])
            cand_drop = float(pos[3])
            cand_model = CustomGridDetector(
                num_classes=len(DETECTOR_CLASSES),
                in_channels=3,
                dropout=cand_drop,
                base_channels=args.base_channels,
            ).to(device)
            val_loss, _ = train_detector_epochs(
                model=cand_model,
                train_loader=train_loader,
                val_loader=val_loader,
                lr=cand_lr,
                lambda_box=cand_box,
                lambda_noobj=cand_noobj,
                lambda_cls=args.lambda_cls,
                epochs=args.search_epochs,
                device=device,
                use_scheduler=False,
                verbose=False,
            )
            print(
                f"  [GWO Eval {eval_idx['n']:02d}] lr={cand_lr:.2e} box={cand_box:.2f} "
                f"noobj={cand_noobj:.2f} drop={cand_drop:.2f} -> val_loss={val_loss:.4f}"
            )
            return val_loss

        optimizer = GreyWolfOptimizer(
            objective_func=fitness_fn,
            bounds=bounds,
            num_wolves=args.wolves,
            max_iter=args.iterations,
            seed=args.seed,
            verbose=True,
        )
        best_pos, best_fitness, history = optimizer.optimize()
        best_lr = float(10.0 ** float(best_pos[0]))
        best_lambda_box = float(best_pos[1])
        best_lambda_noobj = float(best_pos[2])
        best_dropout = float(best_pos[3])

        best_params = {
            "lr": best_lr,
            "lambda_box": round(best_lambda_box, 4),
            "lambda_noobj": round(best_lambda_noobj, 4),
            "dropout": round(best_dropout, 4),
        }
        plot_gwo_convergence(history, best_params, args.plot_path)
        print(f"[INFO] Saved GWO convergence plot to {args.plot_path}")

        gwo_meta = {
            "task": "detector",
            "best_hyperparams": best_params,
            "gwo_best_fitness": float(best_fitness),
            "convergence_history": [float(v) for v in history],
            "wolves": int(args.wolves),
            "iterations": int(args.iterations),
            "search_epochs": int(args.search_epochs),
        }
        args.meta_path.parent.mkdir(parents=True, exist_ok=True)
        args.meta_path.write_text(json.dumps(gwo_meta, indent=2), encoding="utf-8")

    print(
        f"[INFO] Training CustomGridDetector for {args.epochs} epochs | "
        f"lr={best_lr:.2e} | lambda_box={best_lambda_box:.2f} | "
        f"lambda_noobj={best_lambda_noobj:.2f} | dropout={best_dropout:.2f}"
    )

    model = CustomGridDetector(
        num_classes=len(DETECTOR_CLASSES),
        in_channels=3,
        dropout=best_dropout,
        base_channels=args.base_channels,
    ).to(device)

    best_val_loss, best_state = train_detector_epochs(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=best_lr,
        lambda_box=best_lambda_box,
        lambda_noobj=best_lambda_noobj,
        lambda_cls=args.lambda_cls,
        epochs=args.epochs,
        device=device,
        use_scheduler=True,
        verbose=True,
    )
    model.load_state_dict(best_state)

    extra: Dict[str, Any] = {
        "val_loss": float(best_val_loss),
        "epochs": int(args.epochs),
        "dataset_format": fmt,
        "hyperparams": {
            "lr": best_lr,
            "lambda_box": best_lambda_box,
            "lambda_noobj": best_lambda_noobj,
            "lambda_cls": float(args.lambda_cls),
            "dropout": best_dropout,
        },
    }
    if gwo_meta is not None:
        extra["gwo"] = gwo_meta

    save_detector_checkpoint(
        model=model,
        path=args.output,
        classes=DETECTOR_CLASSES,
        input_size=args.input_size,
        grid_size=grid_size,
        extra=extra,
    )
    print(f"[INFO] Saved best detector checkpoint to {args.output} (val_loss={best_val_loss:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
