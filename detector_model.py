"""Pure PyTorch single-stage multi-class grid object detector built from scratch.

No YOLO, Ultralytics, or pretrained backbones are used. `CustomGridDetector`
processes 320x320 RGB images through 5 Conv+BatchNorm+SiLU+MaxPool blocks
(total stride 32 -> 10x10 spatial grid) and predicts per cell:
    [obj_logit, tx_logit, ty_logit, tw_logit, th_logit, class_logits...]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from cnn_model import get_device

DETECTOR_CLASSES: List[str] = [
    "motorcycle",
    "person",
    "helmet",
    "no_helmet",
    "number_plate",
]

DEFAULT_INPUT_SIZE: int = 320
DEFAULT_GRID_SIZE: int = 10  # 320 / 2^5 = 10


class ConvBNAct(nn.Module):
    """Convolution -> BatchNorm -> SiLU activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomGridDetector(nn.Module):
    """From-scratch 5-stage grid detector outputting (B, 5 + num_classes, 10, 10).

    Args:
        num_classes: Number of object classes (default: 5).
        in_channels: Number of input channels (default: 3 for RGB).
        dropout: Spatial dropout probability applied inside the detection head.
        base_channels: Channel width of the first convolutional block; doubles
            at each stage up to a cap of 512 channels.
    """

    def __init__(
        self,
        num_classes: int = len(DETECTOR_CLASSES),
        in_channels: int = 3,
        dropout: float = 0.2,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        num_classes = int(num_classes)
        in_channels = int(in_channels)
        dropout = float(max(0.0, min(0.7, dropout)))
        base_channels = max(8, int(base_channels))

        c1 = base_channels
        c2 = min(base_channels * 2, 512)
        c3 = min(base_channels * 4, 512)
        c4 = min(base_channels * 8, 512)
        c5 = min(base_channels * 16, 512)

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.dropout = dropout
        self.base_channels = base_channels
        self.out_channels = 5 + num_classes

        self.config: Dict[str, Any] = {
            "num_classes": num_classes,
            "in_channels": in_channels,
            "dropout": dropout,
            "base_channels": base_channels,
        }

        # 5 Conv+BatchNorm+SiLU+MaxPool stages: 320 -> 160 -> 80 -> 40 -> 20 -> 10
        self.backbone = nn.Sequential(
            ConvBNAct(in_channels, c1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNAct(c1, c2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNAct(c2, c3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNAct(c3, c4),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNAct(c4, c5),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Detection head predicting [obj, tx, ty, w, h, class_0..class_{C-1}] per grid cell
        self.head = nn.Sequential(
            ConvBNAct(c5, c5, kernel_size=3, padding=1),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(c5, self.out_channels, kernel_size=1, bias=True),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Initialize objectness bias slightly negative to stabilize early grid training
        final_conv = self.head[-1]
        if isinstance(final_conv, nn.Conv2d) and final_conv.bias is not None:
            with torch.no_grad():
                final_conv.bias[0].fill_(-2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def save_detector_checkpoint(
    model: CustomGridDetector,
    path: str | Path,
    classes: Optional[List[str]] = None,
    input_size: int = DEFAULT_INPUT_SIZE,
    grid_size: int = DEFAULT_GRID_SIZE,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save CustomGridDetector state dict and metadata matching cnn_model.py style."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": dict(model.config),
        "classes": list(classes) if classes is not None else list(DETECTOR_CLASSES),
        "input_size": int(input_size),
        "grid_size": int(grid_size),
    }
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, target)
    return target


def load_detector_checkpoint(
    path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[CustomGridDetector, Dict[str, Any]]:
    """Load a CustomGridDetector checkpoint onto the target device.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint file is malformed.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {target}")

    if device is None:
        device = get_device()

    try:
        payload = torch.load(target, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(target, map_location=device)

    if not isinstance(payload, dict) or "model_state_dict" not in payload or "config" not in payload:
        raise ValueError(
            f"Invalid detector checkpoint format in {target}. Expected 'model_state_dict' and 'config'."
        )

    config = payload["config"]
    model = CustomGridDetector(
        num_classes=config["num_classes"],
        in_channels=config.get("in_channels", 3),
        dropout=config.get("dropout", 0.2),
        base_channels=config.get("base_channels", 32),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
