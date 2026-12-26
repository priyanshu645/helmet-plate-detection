"""Train 1-channel, 36-class CustomHelmetCNN for license plate character OCR.

Expected dataset structure:
    data/chars/
        0/
        1/
        ...
        9/
        A/
        B/
        ...
        Z/

Saves the trained weights and class mapping to `best_char_cnn.pth`.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from cnn_model import CHAR_CLASSES, CustomHelmetCNN, get_device, save_checkpoint

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "chars"
DEFAULT_MODEL_PATH = BASE_DIR / "best_char_cnn.pth"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_char_dataset(data_dir: Path) -> List[str]:
    """Validate that `data/chars/` contains character class folders with images."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Character dataset directory not found: {data_dir}\n"
            "Expected layout: data/chars/0/, data/chars/1/, ..., data/chars/9/, "
            "data/chars/A/, ..., data/chars/Z/"
        )

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    found_classes: List[str] = []
    for entry in sorted(data_dir.iterdir()):
        if not entry.is_dir():
            continue
        has_img = any(p.is_file() and p.suffix.lower() in valid_exts for p in entry.rglob("*"))
        if has_img:
            found_classes.append(entry.name)

    if len(found_classes) < 2:
        raise FileNotFoundError(
            f"Character dataset at {data_dir} must contain at least 2 non-empty class folders "
            f"(ideally all 36: 0-9, A-Z). Found: {found_classes}"
        )

    missing = [c for c in CHAR_CLASSES if c not in {f.upper() for f in found_classes}]
    if missing:
        print(
            f"[WARN] Dataset has {len(found_classes)}/{len(CHAR_CLASSES)} character classes. "
            f"Missing: {''.join(missing)}"
        )
    return found_classes


def build_dataloaders(
    data_dir: Path,
    img_size: int = 32,
    batch_size: int = 64,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Create stratified train and validation DataLoaders for 32x32 grayscale chars."""
    validate_char_dataset(data_dir)

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.88, 1.12)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    val_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    base_ds = datasets.ImageFolder(root=str(data_dir))
    rng = np.random.default_rng(seed)

    class_to_indices: Dict[int, List[int]] = {}
    for idx, (_, label) in enumerate(base_ds.samples):
        class_to_indices.setdefault(label, []).append(idx)

    train_indices: List[int] = []
    val_indices: List[int] = []
    for _, indices in sorted(class_to_indices.items()):
        arr = np.array(indices)
        rng.shuffle(arr)
        if len(arr) == 1:
            train_indices.extend(arr.tolist())
            val_indices.extend(arr.tolist())
            continue
        n_val = max(1, int(round(len(arr) * val_split)))
        if len(arr) - n_val < 1:
            n_val = len(arr) - 1
        val_indices.extend(arr[:n_val].tolist())
        train_indices.extend(arr[n_val:].tolist())

    train_ds = Subset(datasets.ImageFolder(root=str(data_dir), transform=train_transform), train_indices)
    val_ds = Subset(datasets.ImageFolder(root=str(data_dir), transform=val_transform), val_indices)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader, [c.upper() for c in base_ds.classes]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 1-channel, 36-class CustomHelmetCNN for license plate characters."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--c1", type=int, default=32)
    parser.add_argument("--c2", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"[INFO] Using device: {device}")

    try:
        train_loader, val_loader, classes = build_dataloaders(
            data_dir=args.data_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(
        f"[INFO] Loaded character dataset from {args.data_dir} | "
        f"num_classes={len(classes)} | train={len(train_loader.dataset)} | val={len(val_loader.dataset)}"
    )

    model = CustomHelmetCNN(
        c1=args.c1,
        c2=args.c2,
        dropout=args.dropout,
        in_channels=1,
        num_classes=len(classes),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss_sum += float(loss.item()) * images.size(0)
            train_correct += int((logits.argmax(dim=1) == labels).sum().item())
            train_total += int(images.size(0))

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss_sum += float(loss.item()) * images.size(0)
                val_correct += int((logits.argmax(dim=1) == labels).sum().item())
                val_total += int(images.size(0))

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

    model.load_state_dict(best_state)
    save_checkpoint(
        model=model,
        path=args.output,
        classes=classes,
        img_size=args.img_size,
        extra={
            "val_loss": float(best_val_loss),
            "val_acc": float(best_val_acc),
            "epochs": int(args.epochs),
        },
    )
    print(
        f"[INFO] Saved best character CNN model to {args.output} "
        f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
