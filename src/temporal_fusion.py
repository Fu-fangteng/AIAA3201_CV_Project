import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from interpolation import upscale_bicubic


def temporal_average(lr_frames: list, target_idx: int,
                     window: int = 2, scale: int = 4) -> np.ndarray:
    """
    Weighted average of bicubic-upscaled neighboring LR frames.
    Weights: Gaussian-like [1,2,3,2,1] centered at target_idx.

    Args:
        lr_frames:  list of LR frames (RGB uint8)
        target_idx: index of the center frame to reconstruct
        window:     frames on each side to include (2 → 5-frame window)
        scale:      upscaling factor

    Returns:
        Upscaled frame as uint8 RGB array.
    """
    full_weights = [1, 2, 3, 2, 1]
    start = max(0, target_idx - window)
    end = min(len(lr_frames), target_idx + window + 1)

    accumulated = None
    total_weight = 0.0
    for i in range(start, end):
        w_idx = i - (target_idx - window)
        if w_idx < 0 or w_idx >= len(full_weights):
            continue
        w = full_weights[w_idx]
        upscaled = upscale_bicubic(lr_frames[i], scale).astype(np.float32)
        accumulated = w * upscaled if accumulated is None else accumulated + w * upscaled
        total_weight += w

    return (accumulated / total_weight).astype(np.uint8)


def unsharp_mask(image: np.ndarray, sigma: float = 1.0,
                 strength: float = 1.5) -> np.ndarray:
    """Apply unsharp masking to enhance high-frequency edges."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1 + strength, blurred, -strength, 0)
