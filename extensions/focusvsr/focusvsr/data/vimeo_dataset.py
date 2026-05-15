from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from focusvsr.data.splits import read_split
from focusvsr.utils.paths import add_repo_paths

add_repo_paths()
from data_utils import load_input_frames, load_lr_frames, load_target  # noqa: E402


@dataclass(frozen=True)
class VimeoClip:
    clip_id: str
    lr_frames: list[np.ndarray]
    input_frames: list[np.ndarray]
    target: np.ndarray


def iter_vimeo_clips(data_root: str | Path, split: str | Path, max_clips: int | None = None, start_index: int = 0) -> Iterator[VimeoClip]:
    for clip in read_split(split, max_clips=max_clips, start_index=start_index):
        yield VimeoClip(
            clip_id=clip,
            lr_frames=load_lr_frames(str(data_root), clip),
            input_frames=load_input_frames(str(data_root), clip),
            target=load_target(str(data_root), clip),
        )
