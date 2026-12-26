"""Train CustomHelmetCNN with Grey Wolf Optimization (GWO) hyperparameter search.

Expected dataset structure:
    data/helmet/
        helmet/
            *.jpg / *.png / ...
        no_helmet/
            *.jpg / *.png / ...

Workflow:
    1. Load images via torchvision.datasets.ImageFolder and split train/val.
    2. Run pure NumPy GWO over [log10_lr, c1, c2, dropout] using validation loss
       as fitness (default: 5 wolves, 4 iterations, 3 fast epochs per wolf).
    3. Plot convergence curve to static/gwo_convergence.png (and save metadata).
    4. Train the winning architecture for 15 epochs and save best_helmet_cnn.pth.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from cnn_model import CustomHelmetCNN, get_device, save_checkpoint
from gwo import GreyWolfOptimizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data" / "helmet"
DEFAULT_MODEL_PATH = BASE_DIR / "best_helmet_cnn.pth"
DEFAULT_PLOT_PATH = BASE_DIR / "static" / "gwo_convergence.png"
DEFAULT_META_PATH = BASE_DIR / "static" / "gwo_results.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_dataset_dir(data_dir: Path) -> None:
    """Ensure the expected ImageFolder layout exists and contains images."""
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Helmet dataset directory not found: {data_dir}\n"
            "Expected layout:\n"
            "  data/helmet/\n"
            "    helmet/      (images of riders wearing helmets)\n"
            "    no_helmet/   (images of riders without helmets)"
        )

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    expected_classes = ["helmet", "no_helmet"]
    missing_or_empty: List[str] = []

    for cls_name in expected_classes:
        cls_dir = data_dir / cls_name
        if not cls_dir.is_dir():
            missing_or_empty.append(f"{cls_name}/ (folder missing)")
            continue
        count = sum(1 for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts)
        if count == 0:
            missing_or_empty.append(f"{cls_name}/ (0 images found)")

    if missing_or_empty:
        raise FileNotFoundError(
            f"Helmet dataset at {data_dir} is incomplete: " + ", ".join(missing_or_empty)
        )


def build_dataloaders(
    data_dir: Path,
    img_size: int = 96,
    batch_size: int = 32,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build train and validation DataLoaders with class-stratified splitting."""
    validate_dataset_dir(data_dir)

    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    base_ds = datasets.ImageFolder(root=str(data_dir))
    if len(base_ds) < 4:
        raise ValueError(
            f"Dataset at {data_dir} has only {len(base_ds)} images; at least 4 are required for train/val split."
        )

    # Stratified split per class so both train and val contain both classes
    rng = np.random.default_rng(seed)
    class_to_indices: Dict[int, List[int]] = {}
    for idx, (_, label) in enumerate(base_ds.samples):
        class_to_indices.setdefault(label, []).append(idx)

    train_indices: List[int] = []
    val_indices: List[int] = []
    for label, indices in sorted(class_to_indices.items()):
        arr = np.array(indices)
        rng.shuffle(arr)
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
    return train_loader, val_loader, list(base_ds.classes)


def decode_wolf(position: np.ndarray) -> Dict[str, float | int]:
    """Decode continuous GWO vector [log10_lr, c1, c2, dropout] into CNN hyperparams."""
    log10_lr, raw_c1, raw_c2, dropout = position
    lr = float(10.0 ** float(log10_lr))
    c1 = max(8, int(round(float(raw_c1) / 4.0) * 4))
    c2 = max(16, int(round(float(raw_c2) / 4.0) * 4))
    dropout = float(np.clip(dropout, 0.05, 0.65))
    return {"lr": lr, "log10_lr": float(log10_lr), "c1": c1, "c2": c2, "dropout": round(dropout, 4)}


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Compute average validation loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(images.size(0))

    if total == 0:
        return float("inf"), 0.0
    return total_loss / total, correct / total


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    lr: float,
    epochs: int,
    device: torch.device,
    use_scheduler: bool = False,
    verbose: bool = False,
) -> Tuple[float, float, Dict[str, torch.Tensor]]:
    """Train model and return best validation loss, corresponding accuracy, and state dict."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        if use_scheduler
        else None
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(images.size(0))

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )

    return best_val_loss, best_val_acc, best_state


def plot_convergence(
    history: List[float],
    best_params: Dict[str, float | int],
    output_path: Path,
) -> None:
    """Save a clean dark-themed GWO convergence curve PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iterations = list(range(1, len(history) + 1))

    plt.figure(figsize=(8, 4.5), dpi=140)
    ax = plt.gca()
    fig = plt.gcf()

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
        "Grey Wolf Optimization (GWO) Convergence Curve",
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
        f"Best: lr={best_params['lr']:.2e} | c1={best_params['c1']} | "
        f"c2={best_params['c2']} | dropout={best_params['dropout']:.2f}"
    )
    fig.text(0.5, 0.015, subtitle, ha="center", color=muted, fontsize=8.8)

    ax.legend(frameon=False, labelcolor=text_color, loc="upper right", fontsize=9)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize and train CustomHelmetCNN using Grey Wolf Optimization."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--wolves", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--search-epochs", type=int, default=3)
    parser.add_argument("--final-epochs", type=int, default=15)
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
        f"[INFO] Loaded helmet dataset from {args.data_dir} | classes={classes} | "
        f"train={len(train_loader.dataset)} | val={len(val_loader.dataset)}"
    )

    # Search space: [log10_lr, c1, c2, dropout]
    bounds = [
        (-4.0, -2.0),   # learning rate in [1e-4, 1e-2]
        (16.0, 48.0),   # first conv block channels
        (32.0, 96.0),   # second conv block channels
        (0.10, 0.55),   # dropout rate
    ]

    eval_counter = {"n": 0}

    def fitness_fn(position: np.ndarray) -> float:
        eval_counter["n"] += 1
        params = decode_wolf(position)
        model = CustomHelmetCNN(
            c1=int(params["c1"]),
            c2=int(params["c2"]),
            dropout=float(params["dropout"]),
            in_channels=3,
            num_classes=len(classes),
        ).to(device)

        val_loss, val_acc, _ = train_epochs(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=float(params["lr"]),
            epochs=args.search_epochs,
            device=device,
            use_scheduler=False,
            verbose=False,
        )
        print(
            f"  [Eval {eval_counter['n']:02d}] lr={params['lr']:.2e} c1={params['c1']} "
            f"c2={params['c2']} drop={params['dropout']:.2f} -> val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )
        return val_loss

    print(
        f"[INFO] Starting GWO search: {args.wolves} wolves, {args.iterations} iterations, "
        f"{args.search_epochs} epochs/wolf"
    )
    gwo = GreyWolfOptimizer(
        objective_func=fitness_fn,
        bounds=bounds,
        num_wolves=args.wolves,
        max_iter=args.iterations,
        seed=args.seed,
        verbose=True,
    )
    best_pos, best_fitness, history = gwo.optimize()
    best_params = decode_wolf(best_pos)

    print(
        f"\n[INFO] GWO complete | Best val_loss={best_fitness:.4f} | "
        f"Winning hyperparams: {best_params}"
    )

    plot_convergence(history, best_params, args.plot_path)
    print(f"[INFO] Saved GWO convergence plot to {args.plot_path}")

    print(f"\n[INFO] Training winning CustomHelmetCNN for {args.final_epochs} epochs...")
    final_model = CustomHelmetCNN(
        c1=int(best_params["c1"]),
        c2=int(best_params["c2"]),
        dropout=float(best_params["dropout"]),
        in_channels=3,
        num_classes=len(classes),
    ).to(device)

    best_val_loss, best_val_acc, best_state = train_epochs(
        model=final_model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=float(best_params["lr"]),
        epochs=args.final_epochs,
        device=device,
        use_scheduler=True,
        verbose=True,
    )
    final_model.load_state_dict(best_state)

    save_checkpoint(
        model=final_model,
        path=args.output,
        classes=classes,
        img_size=args.img_size,
        extra={
            "best_hyperparams": best_params,
            "gwo_best_fitness": float(best_fitness),
            "convergence_history": [float(v) for v in history],
            "val_loss": float(best_val_loss),
            "val_acc": float(best_val_acc),
            "epochs": int(args.final_epochs),
        },
    )

    args.meta_path.parent.mkdir(parents=True, exist_ok=True)
    args.meta_path.write_text(
        json.dumps(
            {
                "best_hyperparams": best_params,
                "gwo_best_fitness": float(best_fitness),
                "convergence_history": [float(v) for v in history],
                "final_val_loss": float(best_val_loss),
                "final_val_acc": float(best_val_acc),
                "wolves": int(args.wolves),
                "iterations": int(args.iterations),
                "search_epochs": int(args.search_epochs),
                "final_epochs": int(args.final_epochs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"[INFO] Saved best helmet model to {args.output} "
        f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
