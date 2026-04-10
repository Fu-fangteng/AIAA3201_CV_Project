import cv2
import numpy as np


def upscale_bicubic(lr_frame: np.ndarray, scale: int = 4) -> np.ndarray:
    """Upscale LR frame using bicubic interpolation."""
    h, w = lr_frame.shape[:2]
    return cv2.resize(lr_frame, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)


def upscale_lanczos(lr_frame: np.ndarray, scale: int = 4) -> np.ndarray:
    """Upscale LR frame using Lanczos interpolation."""
    h, w = lr_frame.shape[:2]
    return cv2.resize(lr_frame, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
