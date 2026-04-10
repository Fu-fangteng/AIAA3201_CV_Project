"""
data_utils.py — Data loading for Vimeo-90K Super-Resolution Test Set.

Dataset structure (vimeo_super_resolution_test/):
  low_resolution/{clip}/im{1-7}.png  — LR frames (64×112)
  input/{clip}/im{1-7}.png           — Bicubic 4x upscaled (256×448), pre-computed
  target/{clip}/im4.png              — HR ground truth, center frame only (256×448)
  sep_testlist.txt                   — list of clip paths, e.g. "00001/0266"
"""

import cv2
import numpy as np
from pathlib import Path


DATA_ROOT = "data/vimeo_super_resolution_test"
SCALE = 4


def get_clips(data_root: str, max_clips: int = 100, offset: int = 0) -> list:
    """
    Return clip path strings from sep_testlist.txt.

    Args:
        data_root:  path to vimeo_super_resolution_test/
        max_clips:  number of clips to return
        offset:     skip the first N clips (use to separate train/eval sets)
    """
    testlist = Path(data_root) / "sep_testlist.txt"
    with open(testlist) as f:
        lines = f.read().strip().split("\n")
    selected = lines[offset: offset + max_clips]
    # Only return clips that actually exist in low_resolution/
    valid = []
    for line in selected:
        clip = line.strip()
        if (Path(data_root) / "low_resolution" / clip / "im4.png").exists():
            valid.append(clip)
    return valid


def load_lr_frames(data_root: str, clip: str) -> list:
    """Load all 7 LR frames (64×112, RGB) for a clip."""
    frames = []
    for i in range(1, 8):
        path = Path(data_root) / "low_resolution" / clip / f"im{i}.png"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing: {path}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def load_input_frames(data_root: str, clip: str) -> list:
    """Load all 7 bicubic-upscaled frames (256×448, RGB) from input/."""
    frames = []
    for i in range(1, 8):
        path = Path(data_root) / "input" / clip / f"im{i}.png"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing: {path}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def load_target(data_root: str, clip: str) -> np.ndarray:
    """Load the HR ground truth center frame (im4.png, 256×448, RGB)."""
    path = Path(data_root) / "target" / clip / "im4.png"
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Missing target: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def generate_lr_frame(hr_frame: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Downscale a frame using bicubic (kept for compatibility)."""
    h, w = hr_frame.shape[:2]
    return cv2.resize(hr_frame, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
