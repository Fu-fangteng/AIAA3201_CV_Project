from __future__ import annotations

from pathlib import Path

FRAME_EXTS = {".png", ".jpg", ".jpeg"}


def list_frames(path: str | Path) -> list[Path]:
    root = Path(path)
    return sorted(p for p in root.iterdir() if p.suffix.lower() in FRAME_EXTS)
