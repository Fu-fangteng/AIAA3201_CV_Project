from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from focusvsr.fusion.laplacian_residual import gaussian_highpass, laplacian_y_residual_fusion
from focusvsr.metrics.image_metrics import compute_image_metric_bundle
from focusvsr.utils.color import rgb_to_y
from focusvsr.utils.image_io import write_rgb


def _patch_weight(size: int) -> np.ndarray:
    w = np.hanning(size)
    if np.allclose(w, 0):
        w = np.ones(size)
    ww = np.outer(w, w).astype(np.float32)
    return np.maximum(ww, 1e-3)


def _iter_patches(h: int, w: int, patch: int):
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            yield y, x, min(y + patch, h), min(x + patch, w)


def oracle_patch_choose(base: np.ndarray, cand: np.ndarray, gt: np.ndarray, patch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    if cand.shape[:2] != base.shape[:2]:
        cand = cv2.resize(cand, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    h, w = base.shape[:2]
    out = np.zeros_like(base, dtype=np.float32)
    weights = np.zeros((h, w, 1), dtype=np.float32)
    choice = np.zeros((h, w), dtype=np.float32)
    yb, yg, yt = rgb_to_y(base, True), rgb_to_y(cand, True), rgb_to_y(gt, True)
    for y0, x0, y1, x1 in _iter_patches(h, w, patch_size):
        err_b = float(np.mean((yb[y0:y1, x0:x1] - yt[y0:y1, x0:x1]) ** 2))
        err_g = float(np.mean((yg[y0:y1, x0:x1] - yt[y0:y1, x0:x1]) ** 2))
        src = cand if err_g < err_b else base
        local_w = cv2.resize(_patch_weight(patch_size), (x1 - x0, y1 - y0))[:, :, None]
        out[y0:y1, x0:x1] += src[y0:y1, x0:x1].astype(np.float32) * local_w
        weights[y0:y1, x0:x1] += local_w
        if err_g < err_b:
            choice[y0:y1, x0:x1] = 1.0
    return np.clip(out / np.maximum(weights, 1e-6), 0, 255).astype(np.uint8), choice


def oracle_detail_alpha(base: np.ndarray, cand: np.ndarray, gt: np.ndarray, patch_size: int = 16, alphas: list[float] | None = None, detail_sigma: float = 1.1) -> tuple[np.ndarray, np.ndarray]:
    if alphas is None:
        alphas = [i / 100.0 for i in range(0, 51, 5)]
    if cand.shape[:2] != base.shape[:2]:
        cand = cv2.resize(cand, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    h, w = base.shape[:2]
    gt_y = rgb_to_y(gt, True)
    pred_bank = []
    for alpha in alphas:
        a = np.full((h, w), alpha, dtype=np.float32)
        pred = laplacian_y_residual_fusion(base, cand, alpha=a, detail_sigma=detail_sigma, max_alpha=0.5)
        pred_bank.append((alpha, pred, rgb_to_y(pred, True)))
    out = np.zeros_like(base, dtype=np.float32)
    weights = np.zeros((h, w, 1), dtype=np.float32)
    alpha_map = np.zeros((h, w), dtype=np.float32)
    for y0, x0, y1, x1 in _iter_patches(h, w, patch_size):
        best_alpha, best_err, best_img = 0.0, float("inf"), base
        for alpha, pred, py in pred_bank:
            err = float(np.mean((py[y0:y1, x0:x1] - gt_y[y0:y1, x0:x1]) ** 2))
            if err < best_err:
                best_alpha, best_err, best_img = alpha, err, pred
        local_w = cv2.resize(_patch_weight(patch_size), (x1 - x0, y1 - y0))[:, :, None]
        out[y0:y1, x0:x1] += best_img[y0:y1, x0:x1].astype(np.float32) * local_w
        weights[y0:y1, x0:x1] += local_w
        alpha_map[y0:y1, x0:x1] = best_alpha
    return np.clip(out / np.maximum(weights, 1e-6), 0, 255).astype(np.uint8), alpha_map


def summarize_oracle(method: str, preds: list[np.ndarray], gts: list[np.ndarray], crop: int = 8) -> dict[str, float | str | int]:
    per = [compute_image_metric_bundle(gt, pred, crop) for gt, pred in zip(gts, preds)]
    row: dict[str, float | str | int] = {"method": method, "clips": len(per)}
    for key in per[0].keys() if per else []:
        vals = [x[key] for x in per]
        row[key] = float(np.mean(vals))
    return row
