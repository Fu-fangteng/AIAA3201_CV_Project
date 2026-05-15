from __future__ import annotations

import argparse
from pathlib import Path


def read_split(path: str | Path) -> set[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return {line.strip() for line in p.read_text().splitlines() if line.strip()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="extensions/focusvsr/splits/vimeo_train_900.txt")
    parser.add_argument("--val", default="extensions/focusvsr/splits/vimeo_val_50.txt")
    parser.add_argument("--test", default="extensions/focusvsr/splits/vimeo_test_50.txt")
    parser.add_argument("--audit", default="extensions/focusvsr/_audit/split_audit.md")
    args = parser.parse_args()

    splits = {"train": read_split(args.train), "val": read_split(args.val), "test": read_split(args.test)}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    lines = ["# Split Leakage Audit", ""]
    ok = True
    for name, values in splits.items():
        lines.append(f"- {name}: {len(values)} clips")
    lines.append("")
    for a, b in pairs:
        inter = splits[a] & splits[b]
        lines.append(f"- {a} ∩ {b} = {len(inter)}")
        if inter:
            ok = False
            lines.extend(f"  - {clip}" for clip in sorted(inter)[:20])
    out = Path(args.audit)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
