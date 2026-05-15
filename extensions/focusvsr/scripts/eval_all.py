from __future__ import annotations

from pathlib import Path
import argparse
import subprocess
import sys

_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="smoke")
    ap.add_argument("--methods", default="basicvsrpp,focusvsr_risk_lap_realesrgan")
    ap.add_argument("--max_clips", "--max-clips", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    suffix = f"{args.split}{args.max_clips}"
    run([
        sys.executable,
        "extensions/focusvsr/evaluation/eval_vimeo_multimetric.py",
        "--split", args.split,
        "--methods", args.methods,
        "--max_clips", str(args.max_clips),
        "--bootstrap", str(args.bootstrap),
        "--out-summary", f"extensions/focusvsr/runs/tables/vimeo_{suffix}_multimetric.csv",
        "--out-per-clip", f"extensions/focusvsr/runs/tables/vimeo_{suffix}_per_clip_metrics.csv",
    ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
