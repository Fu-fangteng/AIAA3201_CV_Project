from __future__ import annotations

from pathlib import Path

SPLIT_FILES = {
    "train": "extensions/focusvsr/splits/vimeo_train_900.txt",
    "val": "extensions/focusvsr/splits/vimeo_val_50.txt",
    "test": "extensions/focusvsr/splits/vimeo_test_50.txt",
    "smoke": "extensions/focusvsr/splits/vimeo_smoke_8.txt",
    "legacy": "extensions/focusvsr/splits/vimeo_legacy500_test100.txt",
}


def resolve_split(split: str | Path) -> Path:
    text = str(split)
    if text in SPLIT_FILES:
        return Path(SPLIT_FILES[text])
    return Path(text)


def read_split(split: str | Path, max_clips: int | None = None, start_index: int = 0) -> list[str]:
    path = resolve_split(split)
    clips = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    clips = clips[start_index:]
    return clips[:max_clips] if max_clips is not None else clips
