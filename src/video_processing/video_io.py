"""
Utility for assembling frame folders back into videos.

Example:
    python -m src.video_processing.video_io assemble \
        --frames_dir outputs/upscaled_frames \
        --out_video outputs/upscaled.mp4 \
        --metadata data/input_frames/metadata.json
"""

import argparse
import json
import re
from pathlib import Path
from typing import Optional


SUPPORTED_VIDEO_EXTS = {".mp4", ".mov"}


def _require_cv2():
    import cv2
    return cv2


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def _read_metadata(metadata_path: Optional[str]) -> dict:
    if metadata_path is None:
        return {}
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def frames_to_video(frames_dir: str, output_video: str, fps: Optional[float] = None,
                    pattern: str = "*.png", codec: str = "mp4v",
                    metadata_path: Optional[str] = None) -> dict:
    """
    Assemble a sorted frame directory into an mp4 or mov video.

    Args:
        frames_dir: directory containing processed frames.
        output_video: output .mp4 or .mov path.
        fps: output FPS. If omitted, reads metadata_path if provided, else 30.
        pattern: glob pattern for frame files.
        codec: OpenCV fourcc codec, default "mp4v" for mp4 output.
        metadata_path: optional metadata.json with an "fps" field.

    Returns:
        Metadata dict with fps, frame_count, width, height, and output path.
    """
    in_dir = Path(frames_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {in_dir}")

    out_path = Path(output_video)
    if out_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(f"Expected an .mp4 or .mov output video, got: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cv2 = _require_cv2()
    metadata = _read_metadata(metadata_path)
    output_fps = float(fps if fps is not None else metadata.get("fps", 30.0))

    frame_paths = sorted(in_dir.glob(pattern), key=_natural_key)
    if not frame_paths:
        raise RuntimeError(f"No frames matched {pattern!r} in {in_dir}")

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Could not read frame: {frame_paths[0]}")
    height, width = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(out_path), fourcc, output_fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {out_path}")

    count = 0
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            writer.release()
            raise RuntimeError(f"Could not read frame: {frame_path}")
        if frame.shape[:2] != (height, width):
            writer.release()
            raise ValueError(
                f"Frame size mismatch at {frame_path}: "
                f"expected {width}x{height}, got {frame.shape[1]}x{frame.shape[0]}"
            )
        writer.write(frame)
        count += 1

    writer.release()
    return {
        "output_video": str(out_path),
        "fps": output_fps,
        "frame_count": count,
        "width": width,
        "height": height,
        "codec": codec,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assemble frame folders into mp4/mov videos.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    assemble = subparsers.add_parser("assemble", help="Assemble frames into an mp4 or mov video.")
    assemble.add_argument("--frames_dir", required=True, help="Input frame directory.")
    assemble.add_argument("--out_video", required=True, help="Output .mp4 or .mov video path.")
    assemble.add_argument("--fps", type=float, default=None, help="Output FPS. Defaults to metadata FPS or 30.")
    assemble.add_argument("--pattern", default="*.png", help="Frame glob pattern, default: *.png.")
    assemble.add_argument("--codec", default="mp4v", help="OpenCV fourcc codec, default: mp4v.")
    assemble.add_argument("--metadata", default=None, help="Optional metadata.json with an fps field.")

    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    metadata = frames_to_video(
        frames_dir=args.frames_dir,
        output_video=args.out_video,
        fps=args.fps,
        pattern=args.pattern,
        codec=args.codec,
        metadata_path=args.metadata,
    )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
