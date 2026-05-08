"""
evaluate_part2.py -- Part 2 evaluation: Real-ESRGAN + BasicVSR++

Appends results to outputs/results_all.csv (reads Part 1 results.csv as base).

Usage:
    python evaluate_part2.py
    python evaluate_part2.py --max_clips 10 --no_basicvsrpp --no_lpips
    python evaluate_part2.py --basicvsrpp_ckpt checkpoints/basicvsrpp_finetuned.pth
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_utils import get_clips, load_lr_frames, load_target
from metrics import compute_psnr, compute_ssim, compute_lpips

TARGET_IDX = 3  # im4 is the center frame


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_all(data_root: str, max_clips: int, eval_offset: int,
                 basicvsrpp_ckpt: str, use_basicvsrpp: bool,
                 use_realesrgan: bool, use_lpips: bool):

    device = get_device()
    print(f"Device: {device}")

    clips = get_clips(data_root, max_clips=max_clips, offset=eval_offset)
    print(f"Evaluating {len(clips)} clips...")

    methods = {}
    if use_realesrgan:
        from realesrgan_inference import build_realesrgan
        methods["realesrgan"] = build_realesrgan(device=device)
    if use_basicvsrpp:
        from basicvsrpp.arch import build_basicvsrpp
        from basicvsrpp.inference import infer_clip
        bvsr_model = build_basicvsrpp(ckpt_path=basicvsrpp_ckpt or None, device=device)
        methods["basicvsrpp"] = (bvsr_model, infer_clip)

    acc = {m: {"psnr": [], "ssim": [], "lpips": []} for m in methods}

    for clip in tqdm(clips, desc="Clips"):
        try:
            lr_frames = load_lr_frames(data_root, clip)
            hr = load_target(data_root, clip)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        if "realesrgan" in methods:
            from realesrgan_inference import upscale_realesrgan
            pred = upscale_realesrgan(lr_frames[TARGET_IDX], methods["realesrgan"])
            _record(acc["realesrgan"], hr, pred, use_lpips)

        if "basicvsrpp" in methods:
            bvsr_model, infer_clip = methods["basicvsrpp"]
            hr_frames_pred = infer_clip(lr_frames, bvsr_model, device)
            pred = hr_frames_pred[TARGET_IDX]
            _record(acc["basicvsrpp"], hr, pred, use_lpips)

    _print_and_save(acc, use_lpips)


def _record(d: dict, hr: np.ndarray, pred: np.ndarray, use_lpips: bool):
    d["psnr"].append(compute_psnr(hr, pred))
    d["ssim"].append(compute_ssim(hr, pred))
    if use_lpips:
        d["lpips"].append(compute_lpips(hr, pred))


def _print_and_save(acc: dict, use_lpips: bool):
    sep = "=" * 64
    print(f"\n{sep}\n  Part 2 Results -- Vimeo-90K x4\n{sep}")

    rows = []
    for method, d in acc.items():
        psnr = np.mean(d["psnr"])
        ssim = np.mean(d["ssim"])
        row = {"method": method, "psnr": f"{psnr:.4f}", "ssim": f"{ssim:.4f}"}
        line = f"{method:<14} | PSNR {psnr:.2f} dB | SSIM {ssim:.4f}"
        if use_lpips and d["lpips"]:
            lp = np.mean(d["lpips"])
            row["lpips"] = f"{lp:.4f}"
            line += f" | LPIPS {lp:.4f}"
        print(line)
        rows.append(row)
    print(sep)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    existing_rows = []
    p1_csv = out_dir / "results.csv"
    if p1_csv.exists():
        with open(p1_csv) as f:
            existing_rows = list(csv.DictReader(f))

    all_rows = existing_rows + rows
    fieldnames = ["method", "psnr", "ssim", "lpips"]
    out_csv = out_dir / "results_all.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--max_clips", type=int, default=100)
    parser.add_argument("--eval_offset", type=int, default=500)
    parser.add_argument("--basicvsrpp_ckpt", default=None)
    parser.add_argument("--no_basicvsrpp", action="store_true")
    parser.add_argument("--no_realesrgan", action="store_true")
    parser.add_argument("--no_lpips", action="store_true")
    args = parser.parse_args()

    evaluate_all(
        data_root=args.data_root,
        max_clips=args.max_clips,
        eval_offset=args.eval_offset,
        basicvsrpp_ckpt=args.basicvsrpp_ckpt,
        use_basicvsrpp=not args.no_basicvsrpp,
        use_realesrgan=not args.no_realesrgan,
        use_lpips=not args.no_lpips,
    )
