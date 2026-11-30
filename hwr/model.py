"""Custom CNN for 62-class handwritten character recognition.

Small, fully convolutional feature extractor + one hidden FC layer. No
pretrained weights are used anywhere.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import NUM_CLASSES


class HandwritingCNN(nn.Module):
    """28x28 grayscale input -> 62 logits.

    conv -> ReLU -> conv -> ReLU -> maxpool -> conv -> ReLU -> conv -> ReLU
    -> maxpool -> flatten -> FC -> ReLU -> FC(62)
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.25) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:  # allow a single un-batched image
            x = x.unsqueeze(0)
        if x.shape[-2:] != (28, 28):
            raise ValueError(f"Expected 28x28 input, got {tuple(x.shape[-2:])}")
        return self.classifier(self.features(x))


def build_model(num_classes: int = NUM_CLASSES, dropout: float = 0.25) -> HandwritingCNN:
    return HandwritingCNN(num_classes=num_classes, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
