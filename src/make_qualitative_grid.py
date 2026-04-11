"""
Create visual comparison grids for restored frames.

Example:
    python src/make_qualitative_grid.py \
        --reference data/Wild/1high_frames \
        --pred bicubic=outputs/Wild/1low_bicubic_frames \
        --pred lanczos=outputs/Wild/1low_lanczos_frames \
        --pred temporal=outputs/Wild/1low_temporal_frames \
        --output_dir outputs/Wild/qualitative_1low \
        --frames frame_000050.png frame_000200.png
"""

import argparse
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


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
    return method.strip(), Path(folder.strip())


def read_rgb(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def maybe_resize(image, target_shape):
    if image.shape[:2] == target_shape[:2]:
        return image
    return cv2.resize(image, (target_shape[1], target_shape[0]),
                      interpolation=cv2.INTER_CUBIC)


def choose_frame_names(reference_dir: str, requested: list | None,
                       max_frames: int) -> list:
    if requested:
        return requested
    paths = image_paths(reference_dir)
    if len(paths) <= max_frames:
        return [p.name for p in paths]
    if max_frames == 1:
        return [paths[len(paths) // 2].name]
    step = (len(paths) - 1) / (max_frames - 1)
    indices = [round(i * step) for i in range(max_frames)]
    return [paths[i].name for i in indices]


def make_grid(reference_dir: str, predictions: list, output_dir: str,
              frame_names: list | None = None, max_frames: int = 6,
              dpi: int = 140) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    pred_items = [parse_prediction(value) for value in predictions]
    chosen_names = choose_frame_names(reference_dir, frame_names, max_frames)
    ref_root = Path(reference_dir)

    for frame_name in chosen_names:
        ref_path = ref_root / frame_name
        reference = read_rgb(ref_path)

        columns = [("reference", reference)]
        for method, folder in pred_items:
            pred_path = folder / frame_name
            pred = maybe_resize(read_rgb(pred_path), reference.shape)
            columns.append((method, pred))

        fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4), dpi=dpi)
        if len(columns) == 1:
            axes = [axes]
        for ax, (title, image) in zip(axes, columns):
            ax.imshow(image)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(output / f"{Path(frame_name).stem}_comparison.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Create visual comparison grids for frame folders.")
    parser.add_argument("--reference", required=True, help="Reference/high-quality frame folder.")
    parser.add_argument("--pred", action="append", required=True,
                        help="Prediction in method=folder format. Can be repeated.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--frames", nargs="*", default=None,
                        help="Specific frame filenames to compare.")
    parser.add_argument("--max_frames", type=int, default=6,
                        help="Number of evenly spaced frames if --frames is omitted.")
    parser.add_argument("--dpi", type=int, default=140)
    args = parser.parse_args()

    make_grid(
        reference_dir=args.reference,
        predictions=args.pred,
        output_dir=args.output_dir,
        frame_names=args.frames,
        max_frames=args.max_frames,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
