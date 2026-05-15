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
from tqdm import tqdm

from focusvsr.adapters.registry import build_candidate
from focusvsr.data.splits import resolve_split
from focusvsr.data.vimeo_dataset import iter_vimeo_clips
from focusvsr.utils.cache import write_cached_frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    ap.add_argument("--split", default="test")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max_clips", "--max-clips", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()
    split_path = resolve_split(args.split)
    split_name = args.split if args.split in {"train", "val", "test", "smoke"} else split_path.stem
    candidate = args.candidate.lower().strip()
    out_root = Path(args.out_root or f"extensions/focusvsr/runs/cache/{split_name}/{candidate}")
    kwargs = {}
    if candidate in {"cfm", "cfm_clean"}:
        kwargs["steps"] = args.steps
    if args.checkpoint:
        kwargs["checkpoint"] = args.checkpoint
    adapter = build_candidate(candidate, **kwargs)
    for item in tqdm(list(iter_vimeo_clips(args.data_root, split_path, args.max_clips, start_index=args.start_index)), desc=f"cache:{candidate}"):
        if args.skip_existing and (out_root / item.clip_id / "im4.png").exists():
            continue
        frames = adapter.predict_sequence(item.lr_frames)
        for i, frame in enumerate(frames, 1):
            write_cached_frame(out_root, item.clip_id, i, frame)
    print(f"Saved: {out_root}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
