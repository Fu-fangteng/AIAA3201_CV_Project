from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from focusvsr.adapters.registry import register_candidate
from focusvsr.utils.paths import add_repo_paths

add_repo_paths()


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@register_candidate("realesrgan")
class RealESRGANCandidateAdapter:
    def __init__(
        self,
        checkpoint: str | None = "checkpoints/external/realesrgan/RealESRGAN_x4plus.pth",
        device: torch.device | None = None,
    ):
        self.checkpoint = checkpoint
        self.device = device or _device()
        self.upsampler = None

    def _load(self):
        if self.upsampler is None:
            from realesrgan_inference import build_realesrgan
            if self.checkpoint and not Path(self.checkpoint).exists():
                raise FileNotFoundError(self.checkpoint)
            self.upsampler = build_realesrgan(model_path=self.checkpoint, device=self.device)
        return self.upsampler

    def predict_frame(self, lr_frame_rgb_uint8: np.ndarray) -> np.ndarray:
        from realesrgan_inference import upscale_realesrgan
        return upscale_realesrgan(lr_frame_rgb_uint8, self._load())

    def predict_sequence(self, lr_frames_rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        return [self.predict_frame(frame) for frame in lr_frames_rgb_uint8_list]
