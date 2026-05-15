"""
data_utils.py — Data loading for Vimeo-90K Super-Resolution Test Set.

Dataset structure (vimeo_super_resolution_test/):
  low_resolution/{clip}/im{1-7}.png  — LR frames (64x112)
  input/{clip}/im{1-7}.png           — Bicubic 4x upscaled (256x448), pre-computed
  target/{clip}/im4.png              — HR ground truth, center frame only (256x448)
  sep_testlist.txt                   — list of clip paths, e.g. "00001/0266"

Repository split convention:
  train: sep_testlist.txt[0:900]
  val:   sep_testlist.txt[900:950]
  test:  sep_testlist.txt[950:1000]
  smoke: sep_testlist.txt[950:958]
"""

from pathlib import Path

import cv2
import numpy as np


DATA_ROOT = "data/vimeo_super_resolution_test"
SCALE = 4
TRAIN_OFFSET = 0
TRAIN_MAX_CLIPS = 900
VAL_OFFSET = 900
VAL_MAX_CLIPS = 50
TEST_OFFSET = 950
TEST_MAX_CLIPS = 50
SMOKE_OFFSET = 950
SMOKE_MAX_CLIPS = 8
LEGACY_TEST_OFFSET = 500
LEGACY_TEST_MAX_CLIPS = 100

SPLIT_SPECS = {
    "train": (TRAIN_OFFSET, TRAIN_MAX_CLIPS),
    "val": (VAL_OFFSET, VAL_MAX_CLIPS),
    "test": (TEST_OFFSET, TEST_MAX_CLIPS),
    "smoke": (SMOKE_OFFSET, SMOKE_MAX_CLIPS),
    "legacy500_test100": (LEGACY_TEST_OFFSET, LEGACY_TEST_MAX_CLIPS),
}


def read_clip_list(data_root: str) -> list[str]:
    testlist = Path(data_root) / "sep_testlist.txt"
    with open(testlist) as f:
        return [line.strip() for line in f if line.strip()]


def _select(lines: list[str], max_clips: int | None, offset: int) -> list[str]:
    if max_clips is None:
        return lines[offset:]
    return lines[offset: offset + max_clips]


def get_clips(data_root: str, max_clips: int | None = TEST_MAX_CLIPS, offset: int = TEST_OFFSET) -> list:
    """
    Return valid clip path strings from sep_testlist.txt.

    Args:
        data_root: path to vimeo_super_resolution_test/
        max_clips: number of clips to return. None means all clips after offset.
        offset: skip the first N clips.
    """
    selected = _select(read_clip_list(data_root), max_clips=max_clips, offset=offset)
    valid = []
    root = Path(data_root)
    for line in selected:
        clip = line.strip()
        if (root / "low_resolution" / clip / "im4.png").exists():
            valid.append(clip)
    return valid


def get_split_clips(data_root: str, split: str) -> list[str]:
    if split not in SPLIT_SPECS:
        raise KeyError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_SPECS)}")
    offset, max_clips = SPLIT_SPECS[split]
    return get_clips(data_root, max_clips=max_clips, offset=offset)


def load_lr_frames(data_root: str, clip: str) -> list:
    """Load all 7 LR frames (64x112, RGB) for a clip."""
    frames = []
    for i in range(1, 8):
        path = Path(data_root) / "low_resolution" / clip / f"im{i}.png"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing: {path}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def load_input_frames(data_root: str, clip: str) -> list:
    """Load all 7 bicubic-upscaled frames (256x448, RGB) from input/."""
    frames = []
    for i in range(1, 8):
        path = Path(data_root) / "input" / clip / f"im{i}.png"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing: {path}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return frames


def load_target(data_root: str, clip: str) -> np.ndarray:
    """Load the HR ground truth center frame (im4.png, 256x448, RGB)."""
    path = Path(data_root) / "target" / clip / "im4.png"
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Missing target: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def generate_lr_frame(hr_frame: np.ndarray, scale: int = SCALE) -> np.ndarray:
    """Downscale a frame using bicubic (kept for compatibility)."""
    h, w = hr_frame.shape[:2]
    return cv2.resize(hr_frame, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
