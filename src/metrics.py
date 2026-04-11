import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# lpips is imported lazily to avoid slow startup when not needed
_lpips_model = None
_fid_model = None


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


def _to_lpips_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert RGB float/uint8 image-like data to LPIPS tensor in [-1, 1]."""
    arr = img.astype(np.float32)
    if arr.max() > 1.5 or arr.min() < -1.5:
        arr = arr / 127.5 - 1.0
    arr = np.clip(arr, -1.0, 1.0)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def compute_tlpips_sequence(hr_frames: list, pred_frames: list,
                            net: str = "alex") -> float:
    """
    Temporal LPIPS over consecutive-frame residuals.

    Lower is better. This compares temporal changes:
      (pred[t] - pred[t-1]) vs (hr[t] - hr[t-1])
    so true motion in the reference sequence is not penalized as flicker.
    """
    if len(hr_frames) != len(pred_frames):
        raise ValueError("hr_frames and pred_frames must have the same length")
    if len(hr_frames) < 2:
        return float("nan")

    model = _get_lpips(net)
    values = []
    with torch.no_grad():
        for i in range(1, len(hr_frames)):
            hr_delta = (
                hr_frames[i].astype(np.float32) -
                hr_frames[i - 1].astype(np.float32)
            ) / 255.0
            pred_delta = (
                pred_frames[i].astype(np.float32) -
                pred_frames[i - 1].astype(np.float32)
            ) / 255.0
            values.append(model(_to_lpips_tensor(hr_delta),
                                _to_lpips_tensor(pred_delta)).item())
    return float(np.mean(values))


def _get_fid_model():
    global _fid_model
    if _fid_model is not None:
        return _fid_model

    from torchvision.models import Inception_V3_Weights, inception_v3

    try:
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, transform_input=False)
    except Exception:
        model = inception_v3(pretrained=True, transform_input=False)
    model.fc = nn.Identity()
    model.eval()
    _fid_model = model
    return _fid_model


def _fid_preprocess(images: list) -> torch.Tensor:
    tensors = []
    for image in images:
        arr = image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        tensors.append(tensor)

    batch = torch.stack(tensors, dim=0)
    batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (batch - mean) / std


def _inception_features(images: list, batch_size: int = 16) -> np.ndarray:
    model = _get_fid_model()
    features = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = _fid_preprocess(images[start:start + batch_size])
            output = model(batch)
            if isinstance(output, tuple):
                output = output[0]
            features.append(output.cpu().numpy())
    return np.concatenate(features, axis=0)


def compute_fid_from_frames(hr_frames: list, pred_frames: list,
                            batch_size: int = 16) -> float:
    """
    Fréchet Inception Distance between two RGB frame collections.

    Lower is better. Requires at least two frames in each collection.
    """
    if len(hr_frames) != len(pred_frames):
        raise ValueError("hr_frames and pred_frames must have the same length")
    if len(hr_frames) < 2:
        return float("nan")

    from scipy import linalg

    hr_features = _inception_features(hr_frames, batch_size=batch_size)
    pred_features = _inception_features(pred_frames, batch_size=batch_size)

    mu_hr = np.mean(hr_features, axis=0)
    mu_pred = np.mean(pred_features, axis=0)
    sigma_hr = np.cov(hr_features, rowvar=False)
    sigma_pred = np.cov(pred_features, rowvar=False)

    diff = mu_hr - mu_pred
    covmean = linalg.sqrtm(sigma_hr.dot(sigma_pred))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma_hr + sigma_pred - 2 * covmean)
    return float(fid)
