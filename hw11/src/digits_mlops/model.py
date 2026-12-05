"""Multilayer perceptron for 8x8 digit images."""

import torch
from torch import nn


class DigitCNN(nn.Module):
    """MLP classifier; legacy class name retained for compatibility."""

    def __init__(self, channels: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.features = nn.Sequential(
            nn.Linear(64, channels * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels * 2),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(channels * 2, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 8, 8):
            raise ValueError("expected [batch, 1, 8, 8]")
        return self.classifier(self.features(images.flatten(1)))
