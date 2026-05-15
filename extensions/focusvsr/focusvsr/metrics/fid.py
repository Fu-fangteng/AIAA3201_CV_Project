from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_fid_model = None
_fid_device = None


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_model():
    global _fid_model, _fid_device
    if _fid_model is None:
        from torchvision.models import Inception_V3_Weights, inception_v3
        _fid_device = _device()
        try:
            model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
        except Exception:
            model = inception_v3(pretrained=True, transform_input=False)
        model.fc = nn.Identity()
        model.to(_fid_device).eval()
        _fid_model = model
    return _fid_model, _fid_device


def _preprocess(images: list[np.ndarray], device):
    tensors = [torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1) for img in images]
    batch = torch.stack(tensors).to(device)
    batch = F.interpolate(batch, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (batch - mean) / std


def _features(images: list[np.ndarray], batch_size: int = 16):
    model, device = _get_model()
    feats = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            out = model(_preprocess(images[start:start + batch_size], device))
            if isinstance(out, tuple):
                out = out[0]
            feats.append(out.detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


def fid_internal(gt_frames: list[np.ndarray], pred_frames: list[np.ndarray], batch_size: int = 16) -> float:
    if len(gt_frames) != len(pred_frames) or len(gt_frames) < 2:
        return float("nan")
    from scipy import linalg
    f1 = _features(gt_frames, batch_size=batch_size)
    f2 = _features(pred_frames, batch_size=batch_size)
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(s1 + s2 - 2 * covmean))
