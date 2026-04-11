"""
Run Part 1 baselines on an extracted frame folder.

Video I/O is intentionally separate:
  1. src.video_processing.video_io extract  -> video to frames
  2. this script                           -> frames to baseline frames
  3. src.video_processing.video_io assemble -> frames to video
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from interpolation import upscale_bicubic, upscale_lanczos
from srcnn import SRCNN
from temporal_fusion import temporal_average, unsharp_mask


METHODS = ("bicubic", "lanczos", "temporal", "temporal_unsharp", "srcnn")


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def list_frames(frames_dir: Path, pattern: str) -> list:
    frame_paths = sorted(frames_dir.glob(pattern), key=natural_key)
    if not frame_paths:
        raise RuntimeError(f"No frames matched {pattern!r} in {frames_dir}")
    return frame_paths


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image_bgr):
        raise RuntimeError(f"Could not write frame: {path}")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_srcnn_model(ckpt_path: str):
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"SRCNN checkpoint not found: {path}")

    device = get_device()
    model = SRCNN().to(device)
    model.load_state_dict(torch.load(str(path), map_location=device))
    model.eval()
    return model, device


def srcnn_infer(input_frame_rgb: np.ndarray, model, device) -> np.ndarray:
    bgr = cv2.cvtColor(input_frame_rgb, cv2.COLOR_RGB2BGR)
    ycbcr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycbcr[:, :, 0] / 255.0

    inp = torch.FloatTensor(y).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_y = model(inp).squeeze().cpu().numpy()

    ycbcr[:, :, 0] = np.clip(pred_y * 255.0, 0, 255)
    bgr_out = cv2.cvtColor(ycbcr.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    return cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)


def run_baseline(input_dir: str, output_dir: str, method: str,
                 scale: int = 4, pattern: str = "*.png",
                 window: int = 2,
                 srcnn_ckpt: str = "checkpoints/srcnn_best.pth") -> None:
    if method not in METHODS:
        raise ValueError(f"Unsupported method {method!r}; choose from {METHODS}")

    src_dir = Path(input_dir)
    out_dir = Path(output_dir)
    if not src_dir.is_dir():
        raise NotADirectoryError(f"Input must be a frame folder: {src_dir}")

    frame_paths = list_frames(src_dir, pattern)
    out_dir.mkdir(parents=True, exist_ok=True)

    if method in {"temporal", "temporal_unsharp"}:
        frames = [read_rgb(path) for path in tqdm(frame_paths, desc="Loading frames")]
        for idx, frame_path in enumerate(tqdm(frame_paths, desc=f"Running {method}")):
            result = temporal_average(frames, idx, window=window, scale=scale)
            if method == "temporal_unsharp":
                result = unsharp_mask(result)
            write_rgb(out_dir / frame_path.name, result)
        return

    srcnn_model, srcnn_device = None, None
    if method == "srcnn":
        srcnn_model, srcnn_device = load_srcnn_model(srcnn_ckpt)

    for frame_path in tqdm(frame_paths, desc=f"Running {method}"):
        frame = read_rgb(frame_path)
        if method == "bicubic":
            result = upscale_bicubic(frame, scale)
        elif method == "lanczos":
            result = upscale_lanczos(frame, scale)
        else:
            bicubic = upscale_bicubic(frame, scale)
            result = srcnn_infer(bicubic, srcnn_model, srcnn_device)
        write_rgb(out_dir / frame_path.name, result)


def main():
    parser = argparse.ArgumentParser(description="Run Part 1 baselines on an extracted frame folder.")
    parser.add_argument("--input", required=True, help="Input frame folder.")
    parser.add_argument("--output", required=True, help="Output frame folder.")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--pattern", default="*.png")
    parser.add_argument("--window", type=int, default=2,
                        help="Temporal neighbor window; 2 means a 5-frame window.")
    parser.add_argument("--srcnn_ckpt", default="checkpoints/srcnn_best.pth")
    args = parser.parse_args()

    run_baseline(
        input_dir=args.input,
        output_dir=args.output,
        method=args.method,
        scale=args.scale,
        pattern=args.pattern,
        window=args.window,
        srcnn_ckpt=args.srcnn_ckpt,
    )


if __name__ == "__main__":
    main()
