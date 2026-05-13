"""
Create paired low-resolution and ground-truth frame folders from one HR video.

Example:
    python src/make_sr_test_data.py \
        --video data/Wild/4high.MOV \
        --output_root data/Wild/4_from_high \
        --scale 4

This writes:
    data/Wild/4_from_high/high_frames  # GT frames
    data/Wild/4_from_high/low_frames   # LR frames
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm


SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def _require_cv2():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "OpenCV is required for video/frame conversion. "
            "Install dependencies with `pip install -r requirements.txt` "
            "or activate the project environment that has opencv-python."
        ) from exc
    return cv2


def center_crop_to_multiple(frame, scale: int):
    height, width = frame.shape[:2]
    cropped_width = width - (width % scale)
    cropped_height = height - (height % scale)
    if cropped_width <= 0 or cropped_height <= 0:
        raise ValueError(
            f"Frame size {width}x{height} is too small for scale={scale}"
        )

    left = (width - cropped_width) // 2
    top = (height - cropped_height) // 2
    return frame[top:top + cropped_height, left:left + cropped_width]


def imwrite_checked(cv2, path: Path, image, image_ext: str, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = image_ext.lower().lstrip(".")
    params = []
    if ext in {"jpg", "jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    if not cv2.imwrite(str(path), image, params):
        raise RuntimeError(f"Could not write frame: {path}")


def make_sr_test_data(
    video_path: str,
    output_root: str,
    scale: int = 4,
    image_ext: str = "png",
    prefix: str = "frame",
    start_index: int = 1,
    max_frames: int | None = None,
    keep_original_size: bool = False,
    jpeg_quality: int = 95,
) -> dict:
    video = Path(video_path)
    if video.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(
            f"Expected a video with one of {sorted(SUPPORTED_VIDEO_EXTS)}, got: {video}"
        )
    if not video.exists():
        raise FileNotFoundError(f"Video file not found: {video}")
    if scale < 1:
        raise ValueError("--scale must be >= 1")

    cv2 = _require_cv2()
    output_dir = Path(output_root)
    high_dir = output_dir / "high_frames"
    low_dir = output_dir / "low_frames"
    ext = image_ext.lower().lstrip(".")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if max_frames is not None:
        total_frames = min(total_frames, max_frames) if total_frames else max_frames

    count = 0
    gt_width = gt_height = lr_width = lr_height = None
    progress = tqdm(total=total_frames, desc="Creating SR test data")

    try:
        while True:
            if max_frames is not None and count >= max_frames:
                break

            ok, frame = cap.read()
            if not ok:
                break

            gt_frame = frame if keep_original_size else center_crop_to_multiple(frame, scale)
            gt_height, gt_width = gt_frame.shape[:2]
            lr_width = max(1, gt_width // scale)
            lr_height = max(1, gt_height // scale)
            lr_frame = cv2.resize(gt_frame, (lr_width, lr_height), interpolation=cv2.INTER_AREA)

            frame_id = start_index + count
            filename = f"{prefix}_{frame_id:06d}.{ext}"
            imwrite_checked(cv2, high_dir / filename, gt_frame, ext, jpeg_quality)
            imwrite_checked(cv2, low_dir / filename, lr_frame, ext, jpeg_quality)

            count += 1
            progress.update(1)
    finally:
        progress.close()
        cap.release()

    if count == 0:
        raise RuntimeError(f"No frames were read from video: {video}")

    common = {
        "source_video": str(video),
        "fps": float(fps),
        "frame_count": count,
        "frame_pattern": f"{prefix}_%06d.{ext}",
        "start_index": start_index,
        "scale": scale,
        "source_width": source_width,
        "source_height": source_height,
        "keep_original_size": keep_original_size,
    }
    high_metadata = {
        **common,
        "role": "gt",
        "width": gt_width,
        "height": gt_height,
    }
    low_metadata = {
        **common,
        "role": "lr",
        "width": lr_width,
        "height": lr_height,
    }
    dataset_metadata = {
        **common,
        "high_frames": str(high_dir),
        "low_frames": str(low_dir),
        "gt_width": gt_width,
        "gt_height": gt_height,
        "lr_width": lr_width,
        "lr_height": lr_height,
    }

    for folder, metadata in (
        (high_dir, high_metadata),
        (low_dir, low_metadata),
        (output_dir, dataset_metadata),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return dataset_metadata


def main():
    parser = argparse.ArgumentParser(
        description="Convert one HR video into paired GT/LR frame folders for super-resolution tests."
    )
    parser.add_argument("--video", required=True, help="Input high-resolution video path.")
    parser.add_argument("--output_root", required=True,
                        help="Output folder. Creates high_frames/ and low_frames/ inside it.")
    parser.add_argument("--scale", type=int, default=4,
                        help="Downsampling factor for LR frames, default: 4.")
    parser.add_argument("--image_ext", default="png",
                        help="Frame image extension, default: png.")
    parser.add_argument("--prefix", default="frame",
                        help="Frame filename prefix, default: frame.")
    parser.add_argument("--start_index", type=int, default=1,
                        help="First frame index, default: 1.")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Optional limit for quick test clips.")
    parser.add_argument("--keep_original_size", action="store_true",
                        help="Do not crop GT to a multiple of scale before downsampling.")
    parser.add_argument("--jpeg_quality", type=int, default=95,
                        help="JPEG quality when --image_ext is jpg/jpeg, default: 95.")
    args = parser.parse_args()

    metadata = make_sr_test_data(
        video_path=args.video,
        output_root=args.output_root,
        scale=args.scale,
        image_ext=args.image_ext,
        prefix=args.prefix,
        start_index=args.start_index,
        max_frames=args.max_frames,
        keep_original_size=args.keep_original_size,
        jpeg_quality=args.jpeg_quality,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
