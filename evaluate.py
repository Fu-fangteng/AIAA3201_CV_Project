"""
evaluate.py — Part 1 evaluation on Vimeo-90K SR test set.

Train/eval split (non-overlapping):
  - Training:   clips 0–499 (used by train_srcnn.py)
  - Evaluation: clips 500–599 (100 clips, used here)

Methods evaluated:
  bicubic   — cv2.INTER_CUBIC upscale from LR
  lanczos   — cv2.INTER_LANCZOS4 upscale from LR
  temporal  — weighted average of 5-frame bicubic upscaled window
  srcnn     — SRCNN refinement of bicubic-upscaled center frame

All methods are compared against target/{clip}/im4.png.
Results are printed as a table and saved to outputs/results.csv.

Usage:
    python evaluate.py
    python evaluate.py --max_clips 100 --no_lpips
    python evaluate.py --data_root data/vimeo_super_resolution_test --eval_offset 500
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_utils import get_clips, load_lr_frames, load_input_frames, load_target
from interpolation import upscale_bicubic, upscale_lanczos
from metrics import compute_psnr, compute_ssim, compute_lpips, compute_fid_from_frames
from temporal_fusion import temporal_average
from srcnn import SRCNN

SCALE = 4
TARGET_IDX = 3  # im4 is index 3 in a 0-indexed list of 7 frames


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_srcnn_model(ckpt_path: str):
    path = Path(ckpt_path)
    if not path.exists():
        print(f"[WARN] No SRCNN checkpoint at {path}. Run train_srcnn.py first.")
        return None, None
    device = get_device()
    model = SRCNN().to(device)
    model.load_state_dict(torch.load(str(path), map_location=device))
    model.eval()
    print(f"Loaded SRCNN from {path}  (device: {device})")
    return model, device


def srcnn_infer(input_frame_rgb: np.ndarray, model, device) -> np.ndarray:
    """
    Run SRCNN on one bicubic-upscaled frame.
    Operates on Y channel; Cb/Cr are passed through unchanged.
    input_frame_rgb: uint8 RGB, already at HR resolution (256×448).
    """
    bgr = cv2.cvtColor(input_frame_rgb, cv2.COLOR_RGB2BGR)
    ycbcr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycbcr[:, :, 0] / 255.0

    inp = torch.FloatTensor(y).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    with torch.no_grad():
        pred_y = model(inp).squeeze().cpu().numpy()

    ycbcr[:, :, 0] = np.clip(pred_y * 255.0, 0, 255)
    bgr_out = cv2.cvtColor(ycbcr.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)


def evaluate_all(data_root: str, max_clips: int = 100, eval_offset: int = 500,
                 srcnn_ckpt: str = "checkpoints/srcnn_best.pth",
                 use_lpips: bool = True,
                 use_fid: bool = True):

    clips = get_clips(data_root, max_clips=max_clips, offset=eval_offset)
    if not clips:
        raise RuntimeError(
            f"No clips found in {data_root} at offset {eval_offset}.\n"
            "Did you run: python src/train_srcnn.py first?"
        )
    print(f"Evaluating {len(clips)} clips (offset={eval_offset})...")

    srcnn_model, srcnn_device = load_srcnn_model(srcnn_ckpt)
    methods = ["bicubic", "lanczos", "temporal"] + (["srcnn"] if srcnn_model else [])
    results = {m: {"psnr": [], "ssim": [], "lpips": []} for m in methods}
    fid_frames = {m: {"hr": [], "pred": []} for m in methods}

    for clip in tqdm(clips, desc="Clips"):
        try:
            lr_frames = load_lr_frames(data_root, clip)        # 7 LR frames
            inp_frames = load_input_frames(data_root, clip)    # 7 bicubic-upscaled
            hr = load_target(data_root, clip)                  # HR ground truth (im4)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
            continue

        preds = {
            "bicubic":  upscale_bicubic(lr_frames[TARGET_IDX], SCALE),
            "lanczos":  upscale_lanczos(lr_frames[TARGET_IDX], SCALE),
            "temporal": temporal_average(lr_frames, TARGET_IDX, window=2, scale=SCALE),
        }
        if srcnn_model:
            preds["srcnn"] = srcnn_infer(inp_frames[TARGET_IDX], srcnn_model, srcnn_device)

        for method, pred in preds.items():
            results[method]["psnr"].append(compute_psnr(hr, pred))
            results[method]["ssim"].append(compute_ssim(hr, pred))
            if use_lpips:
                results[method]["lpips"].append(compute_lpips(hr, pred))
            if use_fid:
                fid_frames[method]["hr"].append(hr)
                fid_frames[method]["pred"].append(pred)

    # ---- Print table ----
    sep = "=" * 64
    print(f"\n{sep}")
    print(f"  Part 1 Results — Vimeo-90K ×{SCALE}  ({len(clips)} clips)")
    print(sep)
    header = f"{'Method':<12} | {'PSNR (dB)':>10} | {'SSIM':>8}"
    if use_lpips:
        header += f" | {'LPIPS↓':>8}"
    if use_fid:
        header += f" | {'FID↓':>8}"
    print(header)
    print("-" * len(header))

    rows = []
    for method in methods:
        r = results[method]
        psnr = np.mean(r["psnr"])
        ssim = np.mean(r["ssim"])
        row = {"method": method, "psnr": f"{psnr:.4f}", "ssim": f"{ssim:.4f}"}
        line = f"{method:<12} | {psnr:>10.2f} | {ssim:>8.4f}"
        if use_lpips and r["lpips"]:
            lp = np.mean(r["lpips"])
            row["lpips"] = f"{lp:.4f}"
            line += f" | {lp:>8.4f}"
        if use_fid and fid_frames[method]["hr"]:
            fid = compute_fid_from_frames(
                fid_frames[method]["hr"],
                fid_frames[method]["pred"],
            )
            row["fid"] = f"{fid:.4f}"
            line += f" | {fid:>8.4f}"
        print(line)
        rows.append(row)

    print(sep)

    # ---- Save CSV ----
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "results.csv"
    fieldnames = ["method", "psnr", "ssim"]
    if use_lpips:
        fieldnames.append("lpips")
    if use_fid:
        fieldnames.append("fid")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--max_clips", type=int, default=100)
    parser.add_argument("--eval_offset", type=int, default=500,
                        help="Skip first N clips (reserved for training)")
    parser.add_argument("--srcnn_ckpt", default="checkpoints/srcnn_best.pth")
    parser.add_argument("--no_lpips", action="store_true")
    parser.add_argument("--no_fid", action="store_true")
    args = parser.parse_args()

    evaluate_all(
        data_root=args.data_root,
        max_clips=args.max_clips,
        eval_offset=args.eval_offset,
        srcnn_ckpt=args.srcnn_ckpt,
        use_lpips=not args.no_lpips,
        use_fid=not args.no_fid,
    )
