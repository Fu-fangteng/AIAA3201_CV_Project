from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULTS = {
    "train": (0, 900, "vimeo_train_900.txt"),
    "val": (900, 50, "vimeo_val_50.txt"),
    "test": (950, 50, "vimeo_test_50.txt"),
    "smoke": (950, 8, "vimeo_smoke_8.txt"),
    "legacy500_test100": (500, 100, "vimeo_legacy500_test100.txt"),
}


def read_list(data_root: Path) -> list[str]:
    testlist = data_root / "sep_testlist.txt"
    if not testlist.exists():
        raise FileNotFoundError(
            f"Missing {testlist}. Finish/extract data/vimeo_super_resolution_test first."
        )
    return [line.strip() for line in testlist.read_text().splitlines() if line.strip()]


def valid_clip(data_root: Path, clip: str) -> bool:
    return (data_root / "low_resolution" / clip / "im4.png").exists() and (
        data_root / "target" / clip / "im4.png"
    ).exists()


def write_split(out_dir: Path, name: str, clips: list[str]) -> Path:
    out = out_dir / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(clips) + ("\n" if clips else ""), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--out-dir", default="extensions/focusvsr/splits")
    parser.add_argument("--keep-missing", action="store_true", help="Preserve raw slice entries even if frame files are absent.")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    lines = read_list(data_root)
    manifest = {"data_root": str(data_root), "source_count": len(lines), "splits": {}}

    for split_name, (offset, count, filename) in DEFAULTS.items():
        raw = lines[offset: offset + count]
        clips = raw if args.keep_missing else [c for c in raw if valid_clip(data_root, c)]
        path = write_split(out_dir, filename, clips)
        manifest["splits"][split_name] = {
            "offset": offset,
            "requested": count,
            "raw_count": len(raw),
            "valid_count": len(clips),
            "file": str(path),
        }
        print(f"{split_name:<18} offset={offset:<4} requested={count:<4} valid={len(clips):<4} -> {path}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
