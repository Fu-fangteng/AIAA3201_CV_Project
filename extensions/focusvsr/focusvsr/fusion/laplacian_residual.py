from __future__ import annotations

import cv2
import numpy as np

from focusvsr.utils.color import rgb_to_ycrcb, ycrcb_to_rgb


def _to_float01_ycc(image: np.ndarray) -> np.ndarray:
    return rgb_to_ycrcb(image).astype(np.float32) / 255.0


def gaussian_highpass(channel: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    return channel - cv2.GaussianBlur(channel, (0, 0), sigma)


def heuristic_alpha(base_rgb: np.ndarray, cand_rgb: np.ndarray, max_alpha: float = 0.5, blur_sigma: float = 1.0) -> np.ndarray:
    b = _to_float01_ycc(base_rgb)[:, :, 0]
    g = _to_float01_ycc(cand_rgb)[:, :, 0]
    lb = np.abs(cv2.Laplacian(b, cv2.CV_32F, ksize=3))
    lg = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    disagreement = np.abs(lg - lb)
    texture = np.maximum(lb, lg)
    score = 0.65 * _norm01(disagreement) + 0.35 * _norm01(texture)
    score = _norm01(score)
    if blur_sigma > 0:
        score = cv2.GaussianBlur(score, (0, 0), blur_sigma)
    return np.clip(score * max_alpha, 0.0, max_alpha).astype(np.float32)


def _norm01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = np.percentile(x, [2, 98])
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def laplacian_y_residual_fusion(
    base_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    detail_sigma: float = 1.1,
    tau_y: float = 10.0 / 255.0,
    beta: float = 1.0,
    max_alpha: float = 0.5,
    chroma_weight: float = 0.0,
) -> np.ndarray:
    """Risk-safe Y-channel high-frequency residual fusion.

    B remains the structural anchor. G contributes only clipped high-frequency
    detail by default. Chroma stays from B unless chroma_weight is explicitly set.
    """
    if cand_rgb.shape[:2] != base_rgb.shape[:2]:
        cand_rgb = cv2.resize(cand_rgb, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    b = _to_float01_ycc(base_rgb)
    g = _to_float01_ycc(cand_rgb)
    if alpha is None:
        alpha = heuristic_alpha(base_rgb, cand_rgb, max_alpha=max_alpha)
    alpha = np.clip(alpha.astype(np.float32), 0.0, max_alpha)
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]

    detail_b = gaussian_highpass(b[:, :, 0], detail_sigma)
    detail_g = gaussian_highpass(g[:, :, 0], detail_sigma)
    delta_detail = np.clip(detail_g - detail_b, -tau_y, tau_y)

    out = b.copy()
    out[:, :, 0] = np.clip(b[:, :, 0] + alpha * beta * delta_detail, 0.0, 1.0)
    if chroma_weight > 0:
        chroma_residual = np.clip(g[:, :, 1:] - b[:, :, 1:], -tau_y, tau_y)
        out[:, :, 1:] = np.clip(b[:, :, 1:] + alpha[:, :, None] * chroma_weight * chroma_residual, 0.0, 1.0)
    return ycrcb_to_rgb(out * 255.0)


def residual_heatmap(base_rgb: np.ndarray, fused_rgb: np.ndarray) -> np.ndarray:
    diff = np.mean(np.abs(fused_rgb.astype(np.float32) - base_rgb.astype(np.float32)), axis=2)
    mx = np.percentile(diff, 98) + 1e-6
    heat = cv2.applyColorMap(np.clip(diff / mx * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
