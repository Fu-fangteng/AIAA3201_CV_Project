from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from focusvsr.utils.color import crop_border, rgb_to_y

_lpips_model = None
_lpips_device = None


def psnr_y(hr: np.ndarray, pred: np.ndarray, crop: int = 0) -> float:
    hr_y = crop_border(rgb_to_y(hr), crop)
    pred_y = crop_border(rgb_to_y(pred), crop)
    return float(peak_signal_noise_ratio(hr_y, pred_y, data_range=255))


def ssim_y(hr: np.ndarray, pred: np.ndarray, crop: int = 0) -> float:
    hr_y = crop_border(rgb_to_y(hr), crop)
    pred_y = crop_border(rgb_to_y(pred), crop)
    return float(structural_similarity(hr_y, pred_y, data_range=255))


def psnr_rgb(hr: np.ndarray, pred: np.ndarray, crop: int = 0) -> float:
    return float(peak_signal_noise_ratio(crop_border(hr, crop), crop_border(pred, crop), data_range=255))


def ssim_rgb(hr: np.ndarray, pred: np.ndarray, crop: int = 0) -> float:
    hr_c = crop_border(hr, crop)
    pred_c = crop_border(pred, crop)
    try:
        return float(structural_similarity(hr_c, pred_c, data_range=255, channel_axis=-1))
    except TypeError:
        return float(structural_similarity(hr_c, pred_c, data_range=255, multichannel=True))


def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_lpips():
    global _lpips_model, _lpips_device
    if _lpips_model is None:
        import lpips
        _lpips_device = _device()
        _lpips_model = lpips.LPIPS(net="alex").to(_lpips_device)
        _lpips_model.eval()
    return _lpips_model, _lpips_device


def _lpips_tensor(img: np.ndarray, device):
    import torch
    arr = img.astype(np.float32)
    if arr.max() > 1.5 or arr.min() < -1.5:
        arr = arr / 127.5 - 1.0
    arr = np.clip(arr, -1.0, 1.0)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def lpips_alex_rgb(hr: np.ndarray, pred: np.ndarray) -> float:
    import torch
    model, device = _get_lpips()
    with torch.no_grad():
        return float(model(_lpips_tensor(hr, device), _lpips_tensor(pred, device)).item())


def compute_image_metric_bundle(hr: np.ndarray, pred: np.ndarray, crop_border_px: int = 8) -> dict[str, float]:
    return {
        "psnr_y_full": psnr_y(hr, pred, 0),
        "ssim_y_full": ssim_y(hr, pred, 0),
        "psnr_y_crop8": psnr_y(hr, pred, crop_border_px),
        "ssim_y_crop8": ssim_y(hr, pred, crop_border_px),
        "psnr_rgb_full": psnr_rgb(hr, pred, 0),
        "ssim_rgb_full": ssim_rgb(hr, pred, 0),
        "lpips_alex_rgb": lpips_alex_rgb(hr, pred),
    }
