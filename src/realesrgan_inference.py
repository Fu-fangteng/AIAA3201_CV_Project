"""Real-ESRGAN ×4 single-frame super-resolution (no training required)."""
import numpy as np
import torch
from pathlib import Path


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_realesrgan(model_path: str = None, device: torch.device = None):
    """
    Build RealESRGANer. Downloads weights automatically if model_path is None.
    Returns the upsampler object.
    """
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    if device is None:
        device = get_device()

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64,
        num_block=23, num_grow_ch=32, scale=4
    )

    if model_path is None:
        raise FileNotFoundError(
            "Real-ESRGAN checkpoint path is required. Download RealESRGAN_x4plus.pth "
            "to checkpoints/external/realesrgan/ and pass that local path explicitly."
        )
    if str(model_path).startswith(("http://", "https://")):
        raise ValueError("Use an explicit local Real-ESRGAN checkpoint path, not a URL.")

    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=(device.type == "cuda"),
        device=device,
    )
    return upsampler


def upscale_realesrgan(lr_frame_rgb: np.ndarray, upsampler) -> np.ndarray:
    """
    Upscale one LR frame (uint8 RGB, H×W×3) → HR frame (uint8 RGB, 4H×4W×3).
    """
    import cv2
    bgr = cv2.cvtColor(lr_frame_rgb, cv2.COLOR_RGB2BGR)
    output_bgr, _ = upsampler.enhance(bgr, outscale=4)
    return cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
