"""
Evaluate processed frame folders against a reference frame folder.

Example:
    python src/evaluate_frame_folder.py \
        --reference data/Wild/1high_frames \
        --pred bicubic=outputs/Wild/1low_bicubic_frames \
        --pred lanczos=outputs/Wild/1low_lanczos_frames \
        --output_csv outputs/Wild/1low_metrics.csv
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from metrics import (
    compute_fid_from_frames,
    compute_lpips_batch,
    compute_psnr,
    compute_ssim,
    compute_tlpips_sequence,
    get_torch_device,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def image_paths(folder: str) -> list:
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Frame folder not found: {root}")
    paths = [p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    paths = sorted(paths, key=natural_key)
    if not paths:
        raise RuntimeError(f"No image frames found in {root}")
    return paths


def parse_prediction(value: str) -> tuple:
    if "=" not in value:
        raise ValueError("--pred must use method=folder format")
    method, folder = value.split("=", 1)
    method = method.strip()
    folder = folder.strip()
    if not method or not folder:
        raise ValueError("--pred must use non-empty method=folder values")
    return method, folder


def pair_paths(reference_dir: str, pred_dir: str) -> list:
    ref_paths = image_paths(reference_dir)
    pred_paths = image_paths(pred_dir)
    if len(ref_paths) != len(pred_paths):
        raise RuntimeError(
            f"Frame count mismatch: reference={len(ref_paths)}, pred={len(pred_paths)}"
        )
    return list(zip(ref_paths, pred_paths))


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def match_size(reference: np.ndarray, pred: np.ndarray) -> tuple:
    if reference.shape[:2] == pred.shape[:2]:
        return reference, pred
    raise ValueError(
        "Frame size mismatch: "
        f"reference={reference.shape[1]}x{reference.shape[0]}, "
        f"pred={pred.shape[1]}x{pred.shape[0]}. "
        "Regenerate the predictions with the expected scale/reference data."
    )


def evaluate_method(reference_dir: str, pred_dir: str,
                    use_lpips: bool, use_fid: bool, use_tlpips: bool,
                    fid_batch_size: int, lpips_batch_size: int) -> dict:
    pairs = pair_paths(reference_dir, pred_dir)
    if not pairs:
        raise RuntimeError(f"No frame pairs found for {pred_dir}")

    psnr_values = []
    ssim_values = []
    ref_frames = []
    pred_frames = []

    for ref_path, pred_path in tqdm(pairs, desc=Path(pred_dir).name):
        reference = read_rgb(ref_path)
        pred = read_rgb(pred_path)
        reference, pred = match_size(reference, pred)

        psnr_values.append(compute_psnr(reference, pred))
        ssim_values.append(compute_ssim(reference, pred))
        if use_lpips or use_fid or use_tlpips:
            ref_frames.append(reference)
            pred_frames.append(pred)

    result = {
        "frames": len(pairs),
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
    }
    if use_lpips:
        result["lpips"] = compute_lpips_batch(
            ref_frames, pred_frames, batch_size=lpips_batch_size
        )
    if use_fid:
        result["fid"] = compute_fid_from_frames(ref_frames, pred_frames,
                                                batch_size=fid_batch_size)
    if use_tlpips:
        result["tlpips"] = compute_tlpips_sequence(
            ref_frames, pred_frames, batch_size=lpips_batch_size
        )
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate processed frame folders.")
    parser.add_argument("--reference", required=True, help="Reference/high-quality frame folder.")
    parser.add_argument("--pred", action="append", required=True,
                        help="Prediction in method=folder format. Can be repeated.")
    parser.add_argument("--output_csv", default="outputs/frame_metrics.csv")
    parser.add_argument("--no_lpips", action="store_true")
    parser.add_argument("--no_fid", action="store_true")
    parser.add_argument("--no_tlpips", action="store_true")
    parser.add_argument("--fid_batch_size", type=int, default=16)
    parser.add_argument("--lpips_batch_size", type=int, default=8)
    args = parser.parse_args()

    if not (args.no_lpips and args.no_fid and args.no_tlpips):
        print(f"Torch metric device: {get_torch_device()}")

    rows = []
    for pred_spec in args.pred:
        method, pred_dir = parse_prediction(pred_spec)
        scores = evaluate_method(
            reference_dir=args.reference,
            pred_dir=pred_dir,
            use_lpips=not args.no_lpips,
            use_fid=not args.no_fid,
            use_tlpips=not args.no_tlpips,
            fid_batch_size=args.fid_batch_size,
            lpips_batch_size=args.lpips_batch_size,
        )
        row = {"method": method, **scores}
        rows.append(row)

    fieldnames = ["method", "frames", "psnr", "ssim"]
    if not args.no_lpips:
        fieldnames.append("lpips")
    if not args.no_fid:
        fieldnames.append("fid")
    if not args.no_tlpips:
        fieldnames.append("tlpips")

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_csv}")
    for row in rows:
        values = " | ".join(
            f"{key}={row[key]:.4f}" if isinstance(row[key], float) else f"{key}={row[key]}"
            for key in fieldnames
        )
        print(values)


if __name__ == "__main__":
    main()
