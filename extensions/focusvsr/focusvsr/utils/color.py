from __future__ import annotations

import cv2
import numpy as np


def rgb_to_ycrcb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)


def ycrcb_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def rgb_to_y(image: np.ndarray, normalize: bool = False) -> np.ndarray:
    y = rgb_to_ycrcb(image)[:, :, 0].astype(np.float32)
    return y / 255.0 if normalize else y


def crop_border(image: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return image
    if image.shape[0] <= 2 * border or image.shape[1] <= 2 * border:
        raise ValueError(f"Image too small for crop_border={border}: {image.shape}")
    return image[border:-border, border:-border, ...]
