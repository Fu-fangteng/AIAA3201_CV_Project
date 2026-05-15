from __future__ import annotations

from pathlib import Path
import argparse
import csv
import sys

_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2

from focusvsr.data.vimeo_dataset import iter_vimeo_clips
from focusvsr.utils.cache import read_cached_frame
from focusvsr.utils.image_io import write_rgb


def read_metric_rows(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["clip_id"], {})[row["method"]] = row
    return grouped


def choose_clips(metric_path: Path, limit: int) -> list[str]:
    grouped = read_metric_rows(metric_path)
    scored = []
    for clip, rows in grouped.items():
        basic = rows.get("basicvsrpp")
        ours = rows.get("focusvsr_risk_lap_realesrgan_trained")
        if not basic or not ours:
            continue
        lpips_gain = float(basic["lpips_alex_rgb"]) - float(ours["lpips_alex_rgb"])
        psnr_drop = float(ours["psnr_y_full"]) - float(basic["psnr_y_full"])
        # Prefer visible perceptual gains while avoiding very large PSNR regressions.
        score = lpips_gain + 0.0005 * psnr_drop
        scored.append((score, lpips_gain, psnr_drop, clip))
    scored.sort(reverse=True)
    return [clip for _, _, _, clip in scored[:limit]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric-path", default="extensions/focusvsr/runs/tables/vimeo_test50_per_clip_metrics.csv")
    ap.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    ap.add_argument("--split", default="test")
    ap.add_argument("--basic-root", default="extensions/focusvsr/runs/cache/test/basicvsrpp")
    ap.add_argument("--ours-root", default="extensions/focusvsr/runs/cache/test/focusvsr_risk_lap_realesrgan_trained")
    ap.add_argument("--out-root", default="extensions/focusvsr/project_page/static/media/cherrypicks")
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()

    selected = choose_clips(Path(args.metric_path), args.limit)
    items = {item.clip_id: item for item in iter_vimeo_clips(args.data_root, f"extensions/focusvsr/splits/vimeo_{args.split}_50.txt", None)}
    out_root = Path(args.out_root)
    rows = []
    for rank, clip in enumerate(selected, start=1):
        item = items[clip]
        safe = clip.replace("/", "_")
        gt = item.target
        lr_up = cv2.resize(item.lr_frames[3], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        basic = read_cached_frame(Path(args.basic_root), clip, 4)
        ours = read_cached_frame(Path(args.ours_root), clip, 4)
        prefix = out_root / f"pick{rank}_{safe}"
        write_rgb(f"{prefix}_lr.png", lr_up)
        write_rgb(f"{prefix}_basicvsrpp.png", basic)
        write_rgb(f"{prefix}_ours.png", ours)
        write_rgb(f"{prefix}_gt.png", gt)
        rows.append({
            "rank": rank,
            "clip_id": clip,
            "lr": f"static/media/cherrypicks/pick{rank}_{safe}_lr.png",
            "basic": f"static/media/cherrypicks/pick{rank}_{safe}_basicvsrpp.png",
            "ours": f"static/media/cherrypicks/pick{rank}_{safe}_ours.png",
            "gt": f"static/media/cherrypicks/pick{rank}_{safe}_gt.png",
        })
    out_csv = out_root / "cherrypicks.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "clip_id", "lr", "basic", "ours", "gt"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_csv}")
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
