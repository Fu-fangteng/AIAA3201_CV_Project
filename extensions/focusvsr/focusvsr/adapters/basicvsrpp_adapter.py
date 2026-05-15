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


@register_candidate("basicvsrpp")
class BasicVSRPPCandidateAdapter:
    def __init__(self, checkpoint: str | None = "checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth", device: torch.device | None = None):
        self.checkpoint = checkpoint
        self.device = device or _device()
        self.model = None

    def _load(self):
        if self.model is None:
            from basicvsrpp.arch import build_basicvsrpp
            if self.checkpoint and not Path(self.checkpoint).exists():
                raise FileNotFoundError(self.checkpoint)
            self.model = build_basicvsrpp(ckpt_path=self.checkpoint, device=self.device)
            self.model.eval()
        return self.model

    def predict_sequence(self, lr_frames_rgb_uint8_list: list[np.ndarray]) -> list[np.ndarray]:
        from basicvsrpp.inference import infer_clip
        return infer_clip(lr_frames_rgb_uint8_list, self._load(), self.device)

    def predict_frame(self, lr_frame_rgb_uint8: np.ndarray) -> np.ndarray:
        return self.predict_sequence([lr_frame_rgb_uint8] * 7)[3]
