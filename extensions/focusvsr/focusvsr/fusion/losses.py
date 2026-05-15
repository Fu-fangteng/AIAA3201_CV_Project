from __future__ import annotations

import torch
import torch.nn.functional as F


def charbonnier(x, y, eps: float = 1e-3):
    return torch.mean(torch.sqrt((x - y) ** 2 + eps ** 2))


def tv_loss(x):
    return torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])) + torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))


def gradient_loss(x, y):
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1] - (y[:, :, :, 1:] - y[:, :, :, :-1])).mean()
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :] - (y[:, :, 1:, :] - y[:, :, :-1, :])).mean()
    return dx + dy
