from __future__ import annotations

import cv2
import numpy as np
import torch

from focusvsr.fusion.laplacian_residual import heuristic_alpha
from focusvsr.utils.color import rgb_to_y


def _norm01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = np.percentile(x, [2, 98])
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def build_risk_features_numpy(base_rgb: np.ndarray, cand_rgb: np.ndarray, max_alpha: float = 0.5) -> np.ndarray:
    if cand_rgb.shape[:2] != base_rgb.shape[:2]:
        cand_rgb = cv2.resize(cand_rgb, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    b = base_rgb.astype(np.float32) / 255.0
    g = cand_rgb.astype(np.float32) / 255.0
    diff = np.abs(g - b)
    by = rgb_to_y(base_rgb, normalize=True)
    gy = rgb_to_y(cand_rgb, normalize=True)
    lap_b = np.abs(cv2.Laplacian(by, cv2.CV_32F, ksize=3))
    lap_g = np.abs(cv2.Laplacian(gy, cv2.CV_32F, ksize=3))
    tex_b = cv2.GaussianBlur(lap_b, (0, 0), 1.0)
    tex_g = cv2.GaussianBlur(lap_g, (0, 0), 1.0)
    alpha_hint = heuristic_alpha(base_rgb, cand_rgb, max_alpha=max_alpha)
    temporal_prior = np.zeros_like(alpha_hint, dtype=np.float32)
    chans = [
        b, g, diff,
        _norm01(lap_b)[..., None],
        _norm01(lap_g)[..., None],
        _norm01(tex_b)[..., None],
        _norm01(tex_g)[..., None],
        (alpha_hint / max(max_alpha, 1e-6))[..., None],
        temporal_prior[..., None],
    ]
    return np.concatenate(chans, axis=2).astype(np.float32)


def to_tensor_chw(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()
