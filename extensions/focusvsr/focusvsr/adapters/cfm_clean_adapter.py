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


@register_candidate("cfm_clean")
@register_candidate("cfm")
class CFMCleanCandidateAdapter:
    def __init__(self, checkpoint: str = "extensions/focusvsr/runs/checkpoints/cfm_clean/cfm_best.pth", steps: int = 50, patch_size: int = 64, stride: int = 32, device: torch.device | None = None):
        self.checkpoint = Path(checkpoint)
        self.steps = steps
        self.patch_size = patch_size
        self.stride = stride
        self.device = device or _device()
        self.model = None

    def _load(self):
        if not self.checkpoint.exists():
            raise FileNotFoundError(self.checkpoint)
        if self.model is None:
            from flow_matching.model import CFMUNet
            self.model = CFMUNet().to(self.device)
            self.model.load_state_dict(torch.load(str(self.checkpoint), map_location=self.device))
            self.model.eval()
        return self.model

    def predict_frame(self, lr_frame_rgb_uint8: np.ndarray) -> np.ndarray:
        from flow_matching.inference import cfm_upscale
        return cfm_upscale(lr_frame_rgb_uint8, self._load(), self.device, steps=self.steps, patch_size=self.patch_size, stride=self.stride)

    def predict_sequence(self, lr_frames_rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        return [self.predict_frame(frame) for frame in lr_frames_rgb_uint8_list]
