from __future__ import annotations

from pathlib import Path
import sys
_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import argparse
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

from focusvsr.data.splits import read_split, resolve_split
from focusvsr.data.vimeo_dataset import iter_vimeo_clips
from focusvsr.fusion.oracle import oracle_detail_alpha, oracle_patch_choose, summarize_oracle
from focusvsr.utils.cache import read_cached_frame
from focusvsr.utils.image_io import write_rgb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    ap.add_argument("--split", default="test")
    ap.add_argument("--candidate", default="realesrgan")
    ap.add_argument("--base-root", default=None)
    ap.add_argument("--candidate-root", default=None)
    ap.add_argument("--max_clips", "--max-clips", type=int, default=50)
    ap.add_argument("--out-csv", default="extensions/focusvsr/runs/tables/oracle_upper_bound_test50.csv")
    args = ap.parse_args()
    split_path = resolve_split(args.split)
    split_name = args.split if args.split in {"train", "val", "test", "smoke"} else split_path.stem
    base_root = Path(args.base_root or f"extensions/focusvsr/runs/cache/{split_name}/basicvsrpp")
    cand_root = Path(args.candidate_root or f"extensions/focusvsr/runs/cache/{split_name}/{args.candidate}")
    gts, b_preds, choose16, choose32, alpha16, alpha32 = [], [], [], [], [], []
    fig_root = Path("extensions/focusvsr/runs/figures/oracle_alpha_maps") / args.candidate
    for item in tqdm(list(iter_vimeo_clips(args.data_root, split_path, args.max_clips)), desc=f"oracle:{args.candidate}"):
        b = read_cached_frame(base_root, item.clip_id, 4)
        g = read_cached_frame(cand_root, item.clip_id, 4)
        gt = item.target
        gts.append(gt); b_preds.append(b)
        o16, _ = oracle_patch_choose(b, g, gt, patch_size=16); choose16.append(o16)
        o32, _ = oracle_patch_choose(b, g, gt, patch_size=32); choose32.append(o32)
        a16, amap16 = oracle_detail_alpha(b, g, gt, patch_size=16); alpha16.append(a16)
        a32, amap32 = oracle_detail_alpha(b, g, gt, patch_size=32); alpha32.append(a32)
        heat = np.clip(amap16 / 0.5 * 255, 0, 255).astype(np.uint8)
        write_rgb(fig_root / item.clip_id / "alpha_p16.png", np.stack([heat, heat, heat], axis=2))
    rows = [
        summarize_oracle("basicvsrpp", b_preds, gts),
        summarize_oracle(f"oracle_patch_choose_{args.candidate}_p16", choose16, gts),
        summarize_oracle(f"oracle_patch_choose_{args.candidate}_p32", choose32, gts),
        summarize_oracle(f"oracle_detail_alpha_{args.candidate}_p16", alpha16, gts),
        summarize_oracle(f"oracle_detail_alpha_{args.candidate}_p32", alpha32, gts),
    ]
    out = Path(args.out_csv); out.parent.mkdir(parents=True, exist_ok=True)
    keys=[]
    for row in rows:
        for k in row:
            if k not in keys: keys.append(k)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"Saved: {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
