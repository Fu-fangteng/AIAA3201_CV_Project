from __future__ import annotations

import torch
import torch.nn as nn


class RiskHead(nn.Module):
    def __init__(self, in_channels: int = 15, hidden: int = 32, max_alpha: float = 0.5):
        super().__init__()
        self.max_alpha = max_alpha
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.alpha_head = nn.Sequential(nn.Conv2d(hidden, 1, 3, padding=1), nn.Sigmoid())
        self.p_improve_head = nn.Sequential(nn.Conv2d(hidden, 1, 3, padding=1), nn.Sigmoid())
        self.gain_head = nn.Conv2d(hidden, 1, 3, padding=1)

    def forward(self, x):
        feat = self.trunk(x)
        alpha = self.alpha_head(feat) * self.max_alpha
        p_improve = self.p_improve_head(feat)
        gain = self.gain_head(feat)
        return alpha, p_improve, gain
