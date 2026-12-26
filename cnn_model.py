"""Parameterized custom CNN architecture reused for helmet and character tasks.

No pre-trained backbones or external detectors are used. The same
`CustomHelmetCNN` class supports:
  - 3-channel RGB helmet classification (2 classes: helmet, no_helmet)
  - 1-channel grayscale plate character recognition (36 classes: 0-9, A-Z)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

HELMET_CLASSES: List[str] = ["helmet", "no_helmet"]
CHAR_CLASSES: List[str] = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def get_device() -> torch.device:
    """Auto-detect CUDA GPU if available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CustomHelmetCNN(nn.Module):
    """Lightweight, configurable convolutional neural network.

    Uses AdaptiveAvgPool2d before the dense classifier so it accepts arbitrary
    input resolutions (e.g., 64x64 / 128x128 for helmets, 32x32 for characters)
    without changing layer dimensions.

    Args:
        c1: Output channels of the first convolutional block.
        c2: Output channels of the second convolutional block. The third block
            scales smoothly to ``c2 * 2`` channels.
        dropout: Dropout probability in ``[0.0, 0.8)`` applied in the classifier.
        in_channels: Number of input channels (3 for RGB, 1 for grayscale).
        num_classes: Number of target output classes.
    """

    def __init__(
        self,
        c1: int = 32,
        c2: int = 64,
        dropout: float = 0.3,
        in_channels: int = 3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        c1 = max(4, int(c1))
        c2 = max(4, int(c2))
        c3 = c2 * 2
        dropout = float(max(0.0, min(0.79, dropout)))
        in_channels = int(in_channels)
        num_classes = int(num_classes)

        self.config: Dict[str, Any] = {
            "c1": c1,
            "c2": c2,
            "dropout": dropout,
            "in_channels": in_channels,
            "num_classes": num_classes,
        }

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c3 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def save_checkpoint(
    model: CustomHelmetCNN,
    path: str | Path,
    classes: Optional[List[str]] = None,
    img_size: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model state dict alongside architecture metadata for safe loading."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": dict(model.config),
    }
    if classes is not None:
        payload["classes"] = list(classes)
    if img_size is not None:
        payload["img_size"] = int(img_size)
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[CustomHelmetCNN, Dict[str, Any]]:
    """Load a CustomHelmetCNN checkpoint onto the target device.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint file is malformed.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {target}")

    if device is None:
        device = get_device()

    try:
        payload = torch.load(target, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(target, map_location=device)

    if not isinstance(payload, dict) or "model_state_dict" not in payload or "config" not in payload:
        raise ValueError(
            f"Invalid checkpoint format in {target}. Expected 'model_state_dict' and 'config'."
        )

    config = payload["config"]
    model = CustomHelmetCNN(
        c1=config["c1"],
        c2=config["c2"],
        dropout=config["dropout"],
        in_channels=config["in_channels"],
        num_classes=config["num_classes"],
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
