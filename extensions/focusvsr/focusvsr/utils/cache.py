from __future__ import annotations

from pathlib import Path

from focusvsr.utils.image_io import read_rgb, write_rgb
from focusvsr.utils.paths import clip_to_key


def frame_name(index: int) -> str:
    return f"im{index}.png"


def frame_path(root: str | Path, clip_id: str, index: int = 4) -> Path:
    return Path(root) / clip_id / frame_name(index)


def existing_frame_path(root: str | Path, clip_id: str, index: int = 4) -> Path:
    candidates = [Path(root) / clip_id / frame_name(index), Path(root) / clip_to_key(clip_id) / frame_name(index)]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing cached frame root={root} clip={clip_id} index={index}")


def read_cached_frame(root: str | Path, clip_id: str, index: int = 4):
    return read_rgb(existing_frame_path(root, clip_id, index))


def write_cached_frame(root: str | Path, clip_id: str, index: int, image) -> None:
    write_rgb(frame_path(root, clip_id, index), image)


def cached_indices(root: str | Path, clip_id: str) -> list[int]:
    d = Path(root) / clip_id
    if not d.exists():
        d = Path(root) / clip_to_key(clip_id)
    out = []
    if d.exists():
        for path in d.glob("im*.png"):
            stem = path.stem.replace("im", "")
            if stem.isdigit():
                out.append(int(stem))
    return sorted(set(out))
