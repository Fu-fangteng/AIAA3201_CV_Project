from __future__ import annotations

from pathlib import Path
import sys
_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import argparse
from pathlib import Path
import shutil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-root", default="archive/legacy_results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(args.archive_root); root.mkdir(parents=True, exist_ok=True)
    patterns = ["extensions/focusvsr/runs/tables/table2_metric_safe_tmp.csv", "extensions/focusvsr/runs/tables/table3_*_tmp.csv"]
    for pattern in patterns:
        for path in Path('.').glob(pattern):
            dst = root / path.name
            print(f"archive {path} -> {dst}")
            if not args.dry_run:
                shutil.move(str(path), str(dst))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
