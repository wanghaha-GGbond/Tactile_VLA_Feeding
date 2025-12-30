from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Patchify a 1D sequence with a Conv1d."""

    def __init__(self, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=int(patch_len),
            stride=int(stride),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, T)
        x = self.conv(x)  # (B, D, P)
        x = x.transpose(1, 2)  # (B, P, D)
        return x


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=float(dropout))
        self.pe = nn.Parameter(torch.randn(1, int(max_len), int(d_model)) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        s = x.size(1)
        return self.dropout(x + self.pe[:, :s, :])


class TinyCNN(nn.Module):
    """Fallback visual encoder when torchvision/swin isn't available."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) -> (B, out_dim)
        return self.net(x)
