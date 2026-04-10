import numpy as np
import cv2
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# lpips is imported lazily to avoid slow startup when not needed
_lpips_model = None


def _get_lpips(net: str = "alex"):
    global _lpips_model
    if _lpips_model is None:
        import lpips
        _lpips_model = lpips.LPIPS(net=net)
        _lpips_model.eval()
    return _lpips_model


def _to_y(image: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image to Y channel (0-255)."""
    return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2YCrCb)[:, :, 0]


def compute_psnr(hr: np.ndarray, pred: np.ndarray) -> float:
    """PSNR on Y channel (standard for SR evaluation)."""
    hr_y = _to_y(hr)
    pred_y = _to_y(pred)
    return peak_signal_noise_ratio(hr_y, pred_y, data_range=255)


def compute_ssim(hr: np.ndarray, pred: np.ndarray) -> float:
    """SSIM on Y channel."""
    hr_y = _to_y(hr)
    pred_y = _to_y(pred)
    return structural_similarity(hr_y, pred_y, data_range=255)


def compute_lpips(hr: np.ndarray, pred: np.ndarray, net: str = "alex") -> float:
    """
    LPIPS perceptual distance on RGB image.
    Lower is better. Inputs should be uint8 RGB arrays of the same shape.
    """
    model = _get_lpips(net)

    def to_tensor(img):
        # Normalize to [-1, 1], shape (1, 3, H, W)
        t = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)
        return t.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        dist = model(to_tensor(hr), to_tensor(pred))
    return dist.item()
