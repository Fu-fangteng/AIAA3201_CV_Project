from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def find_repo_root(start: str | Path | None = None) -> Path:
    current = Path(start or __file__).resolve()
    if current.is_file():
        current = current.parent
    for parent in [current, *current.parents]:
        if (parent / "evaluate.py").exists() and (parent / "src").exists():
            return parent
    return Path.cwd().resolve()


def add_repo_paths(repo_root: str | Path | None = None) -> Path:
    root = Path(repo_root).resolve() if repo_root else find_repo_root()
    for item in [root, root / "src", root / "extensions" / "focusvsr"]:
        text = str(item)
        if text not in sys.path:
            sys.path.insert(0, text)
    return root


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def clip_to_key(clip: str) -> str:
    return clip.strip().replace("/", "__")


def key_to_clip(key: str) -> str:
    return key.replace("__", "/")


def read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data
