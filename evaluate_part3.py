"""
evaluate_part3.py -- Part 3 evaluation: Conditional Flow Matching

Requires a trained CFM checkpoint at checkpoints/cfm_final.pth (or --cfm_ckpt).
Appends/overwrites the cfm row in outputs/results_all.csv.

Usage:
    python evaluate_part3.py
    python evaluate_part3.py --max_clips 10 --steps 20 --no_lpips
    python evaluate_part3.py --cfm_ckpt checkpoints/cfm_epoch050.pth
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
from flow_matching.model import CFMUNet
from flow_matching.inference import cfm_upscale

TARGET_IDX = 3


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_all(data_root: str, max_clips: int, eval_offset: int,
                 cfm_ckpt: str, steps: int, use_lpips: bool,
                 patch_size: int, stride: int):

    device = get_device()
    print(f"Device: {device}")

    ckpt = Path(cfm_ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"CFM checkpoint not found: {ckpt}\n"
            "Run: python src/flow_matching/train.py --config configs/flow_matching_hpc.yml"
        )

    model = CFMUNet().to(device)
    model.load_state_dict(torch.load(str(ckpt), map_location=device))
    model.eval()
    print(f"Loaded CFM from {ckpt}")

    clips = get_clips(data_root, max_clips=max_clips, offset=eval_offset)
    print(f"Evaluating {len(clips)} clips...")

    psnrs, ssims, lpipss = [], [], []

    for clip in tqdm(clips, desc="Clips"):
        try:
            lr_frames = load_lr_frames(data_root, clip)
            hr = load_target(data_root, clip)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        pred = cfm_upscale(
            lr_frames[TARGET_IDX], model, device,
            steps=steps, patch_size=patch_size, stride=stride,
        )
        psnrs.append(compute_psnr(hr, pred))
        ssims.append(compute_ssim(hr, pred))
        if use_lpips:
            lpipss.append(compute_lpips(hr, pred))

    psnr_mean = np.mean(psnrs)
    ssim_mean = np.mean(ssims)
    row = {"method": "cfm", "psnr": f"{psnr_mean:.4f}", "ssim": f"{ssim_mean:.4f}"}

    print(f"\n=== Part 3 Results -- CFM ===")
    line = f"cfm           | PSNR {psnr_mean:.2f} dB | SSIM {ssim_mean:.4f}"
    if lpipss:
        lp_mean = np.mean(lpipss)
        row["lpips"] = f"{lp_mean:.4f}"
        line += f" | LPIPS {lp_mean:.4f}"
    print(line)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    all_csv = out_dir / "results_all.csv"
    existing = []
    if all_csv.exists():
        with open(all_csv) as f:
            existing = list(csv.DictReader(f))

    all_rows = [r for r in existing if r.get("method") != "cfm"] + [row]
    fieldnames = ["method", "psnr", "ssim", "lpips"]
    with open(all_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved: {all_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--max_clips", type=int, default=100)
    parser.add_argument("--eval_offset", type=int, default=500)
    parser.add_argument("--cfm_ckpt", default="checkpoints/cfm_final.pth")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--no_lpips", action="store_true")
    args = parser.parse_args()

    evaluate_all(
        data_root=args.data_root,
        max_clips=args.max_clips,
        eval_offset=args.eval_offset,
        cfm_ckpt=args.cfm_ckpt,
        steps=args.steps,
        use_lpips=not args.no_lpips,
        patch_size=args.patch_size,
        stride=args.stride,
    )
