from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from focusvsr.data.splits import read_split, resolve_split
from focusvsr.data.vimeo_dataset import iter_vimeo_clips
from focusvsr.metrics.bootstrap import bootstrap_ci
from focusvsr.metrics.fid import fid_internal
from focusvsr.metrics.image_metrics import compute_image_metric_bundle
from focusvsr.metrics.sequence_metrics import tlpips_alex_rgb
from focusvsr.utils.cache import cached_indices, read_cached_frame
from focusvsr.utils.image_io import resize_like

CACHE_ALIASES = {
    "basicvsrpp": "extensions/focusvsr/runs/cache/{split}/basicvsrpp",
    "realesrgan": "extensions/focusvsr/runs/cache/{split}/realesrgan",
    "cfm": "extensions/focusvsr/runs/cache/{split}/cfm",
    "cfm_clean": "extensions/focusvsr/runs/cache/{split}/cfm",
}

METRICS = [
    "psnr_y_full", "ssim_y_full", "psnr_y_crop8", "ssim_y_crop8",
    "psnr_rgb_full", "ssim_rgb_full", "lpips_alex_rgb", "tlpips_alex_rgb",
]


def method_root(method: str, split_name: str, explicit_root: str | None = None) -> Path:
    if explicit_root:
        return Path(explicit_root)
    key = method.lower().strip()
    if key.startswith("focusvsr_risk_lap_"):
        return Path(f"extensions/focusvsr/runs/cache/{split_name}/{key}")
    if key in CACHE_ALIASES:
        return Path(CACHE_ALIASES[key].format(split=split_name))
    return Path(f"extensions/focusvsr/runs/cache/{split_name}/{key}")


def maybe_sequence_metric(root: Path, clip: str, gt_frames: list[np.ndarray]) -> float:
    idxs = cached_indices(root, clip)
    if len(idxs) < 2 or len(gt_frames) != len(idxs):
        return float("nan")
    preds = [read_cached_frame(root, clip, i) for i in idxs]
    preds = [resize_like(p, gt_frames[j]) for j, p in enumerate(preds)]
    return tlpips_alex_rgb(gt_frames, preds)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", default="basicvsrpp,realesrgan,cfm_clean,focusvsr_risk_lap_realesrgan,focusvsr_risk_lap_realesrgan_trained")
    parser.add_argument("--max_clips", "--max-clips", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--crop_border", "--crop-border", type=int, default=8)
    parser.add_argument("--out-summary", default="extensions/focusvsr/runs/tables/vimeo_test50_multimetric.csv")
    parser.add_argument("--out-per-clip", default="extensions/focusvsr/runs/tables/vimeo_test50_per_clip_metrics.csv")
    parser.add_argument("--fid-batch-size", type=int, default=16)
    args = parser.parse_args()

    split_path = resolve_split(args.split)
    split_name = args.split if args.split in {"train", "val", "test", "smoke"} else split_path.stem
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    clips = list(iter_vimeo_clips(args.data_root, split_path, args.max_clips))

    per_rows = []
    summary_rows = []
    for method in methods:
        root = method_root(method, split_name)
        metric_values = {m: [] for m in METRICS}
        gt_for_fid, pred_for_fid = [], []
        failures = 0
        for item in tqdm(clips, desc=f"eval:{method}"):
            try:
                pred = read_cached_frame(root, item.clip_id, 4)
                pred = resize_like(pred, item.target)
                vals = compute_image_metric_bundle(item.target, pred, args.crop_border)
                vals["tlpips_alex_rgb"] = float("nan")
                row = {"method": method, "clip_id": item.clip_id, **{k: vals.get(k, float("nan")) for k in METRICS}}
                per_rows.append(row)
                for key in METRICS:
                    metric_values[key].append(vals.get(key, float("nan")))
                gt_for_fid.append(item.target)
                pred_for_fid.append(pred)
            except Exception as exc:
                failures += 1
                per_rows.append({"method": method, "clip_id": item.clip_id, "error": str(exc), **{k: "nan" for k in METRICS}})
        summary = {"method": method, "clips": len(gt_for_fid), "failures": failures}
        for key in METRICS:
            mean, lo, hi = bootstrap_ci(metric_values[key], samples=args.bootstrap)
            summary[f"{key}_mean"] = f"{mean:.6f}" if math.isfinite(mean) else "nan"
            summary[f"{key}_ci95_low"] = f"{lo:.6f}" if math.isfinite(lo) else "nan"
            summary[f"{key}_ci95_high"] = f"{hi:.6f}" if math.isfinite(hi) else "nan"
        fid = fid_internal(gt_for_fid, pred_for_fid, batch_size=args.fid_batch_size) if len(gt_for_fid) >= 2 else float("nan")
        summary["fid_internal"] = f"{fid:.6f}" if math.isfinite(fid) else "nan"
        summary["fid_frames"] = len(gt_for_fid)
        summary_rows.append(summary)

    out_per = Path(args.out_per_clip); out_per.parent.mkdir(parents=True, exist_ok=True)
    with open(out_per, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["method", "clip_id", *METRICS, "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(per_rows)
    out_sum = Path(args.out_summary); out_sum.parent.mkdir(parents=True, exist_ok=True)
    with open(out_sum, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["method", "clips", "failures"]
        for key in METRICS:
            fieldnames += [f"{key}_mean", f"{key}_ci95_low", f"{key}_ci95_high"]
        fieldnames += ["fid_internal", "fid_frames"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(summary_rows)
    print(f"Saved: {out_sum}")
    print(f"Saved: {out_per}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
