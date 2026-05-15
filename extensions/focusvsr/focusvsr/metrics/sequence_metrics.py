from __future__ import annotations

import numpy as np

from focusvsr.metrics.image_metrics import lpips_alex_rgb


def tlpips_alex_rgb(gt_frames: list[np.ndarray], pred_frames: list[np.ndarray]) -> float:
    if len(gt_frames) != len(pred_frames) or len(gt_frames) < 2:
        return float("nan")
    vals = []
    for i in range(1, len(gt_frames)):
        gt_delta = (gt_frames[i].astype(np.float32) - gt_frames[i - 1].astype(np.float32)) / 255.0
        pred_delta = (pred_frames[i].astype(np.float32) - pred_frames[i - 1].astype(np.float32)) / 255.0
        vals.append(lpips_alex_rgb(gt_delta, pred_delta))
    return float(np.mean(vals)) if vals else float("nan")
