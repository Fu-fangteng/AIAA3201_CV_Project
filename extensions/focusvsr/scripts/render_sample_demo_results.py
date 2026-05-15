from __future__ import annotations

from pathlib import Path
import argparse
import csv
import shutil
import subprocess
import sys
import gc
import zipfile

_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import torch
from tqdm import tqdm

from focusvsr.adapters.basicvsrpp_adapter import BasicVSRPPCandidateAdapter
from focusvsr.adapters.realesrgan_adapter import RealESRGANCandidateAdapter
from focusvsr.fusion.laplacian_residual import laplacian_y_residual_fusion, residual_heatmap
from focusvsr.fusion.risk_features import build_risk_features_numpy, to_tensor_chw
from focusvsr.fusion.risk_head import RiskHead
from focusvsr.utils.image_io import read_rgb


FRAME_EXTS = {".png", ".jpg", ".jpeg"}


def find_ffmpeg() -> str | None:
    for candidate in ("/usr/bin/ffmpeg", "/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class VideoWriter:
    def __init__(self, path: Path, fps: float, frame_shape: tuple[int, int, int], crf: int = 21):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = None
        self.cv_writer = None
        h, w = frame_shape[:2]
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            self.proc = subprocess.Popen(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{w}x{h}",
                    "-r",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
            )
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.cv_writer = cv2.VideoWriter(str(self.path), fourcc, fps, (w, h))

    def write(self, frame_rgb: np.ndarray) -> None:
        frame = np.ascontiguousarray(np.clip(frame_rgb, 0, 255).astype(np.uint8))
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.write(frame.tobytes())
        else:
            assert self.cv_writer is not None
            self.cv_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            code = self.proc.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg failed for {self.path} with code {code}")
        if self.cv_writer is not None:
            self.cv_writer.release()


def list_frame_dirs(root: Path, depth: int) -> list[Path]:
    out = []
    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        rel_parts = d.relative_to(root).parts
        if len(rel_parts) != depth:
            continue
        if any(p.suffix.lower() in FRAME_EXTS for p in d.iterdir()):
            out.append(d)
    return out


def list_frames(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.suffix.lower() in FRAME_EXTS)


def read_sequence(path: Path) -> list[np.ndarray]:
    return [read_rgb(p) for p in list_frames(path)]


def resize_like(image: np.ndarray, ref: np.ndarray, interpolation: int = cv2.INTER_CUBIC) -> np.ndarray:
    if image.shape[:2] == ref.shape[:2]:
        return image
    return cv2.resize(image, (ref.shape[1], ref.shape[0]), interpolation=interpolation)


def run_basic_sequence(adapter: BasicVSRPPCandidateAdapter, frames: list[np.ndarray], chunk: int) -> list[np.ndarray]:
    if len(frames) <= chunk:
        return adapter.predict_sequence(frames)
    out: list[np.ndarray | None] = [None] * len(frames)
    overlap = 3
    for start in range(0, len(frames), chunk):
        end = min(len(frames), start + chunk)
        win_start = max(0, start - overlap)
        win_end = min(len(frames), end + overlap)
        preds = adapter.predict_sequence(frames[win_start:win_end])
        for idx in range(start, end):
            out[idx] = preds[idx - win_start]
    return [x for x in out if x is not None]


def load_risk_head(path: Path, max_alpha: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(path, map_location=device)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    max_alpha = float(payload.get("max_alpha", max_alpha)) if isinstance(payload, dict) else max_alpha
    model = RiskHead(in_channels=15, max_alpha=max_alpha)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


def predict_alpha(model, device, base: np.ndarray, cand: np.ndarray, max_alpha: float) -> np.ndarray:
    feats = to_tensor_chw(build_risk_features_numpy(base, cand, max_alpha=max_alpha)).unsqueeze(0).to(device)
    with torch.no_grad():
        alpha, _, _ = model(feats)
    return alpha.squeeze(0).squeeze(0).detach().cpu().numpy().astype("float32")


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (8, 8), (8 + 14 * len(text), 34), (17, 24, 31), -1)
    cv2.putText(out, text, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def make_panel(lr: np.ndarray, basic: np.ndarray, ours: np.ndarray) -> np.ndarray:
    h, w = basic.shape[:2]
    tile_w = min(w, 640)
    tile_h = max(1, int(round(tile_w * h / w)))
    size = (tile_w, tile_h)
    lr_up = resize_like(lr, basic, interpolation=cv2.INTER_NEAREST)
    heat = residual_heatmap(basic, ours)
    tiles = [
        put_label(cv2.resize(lr_up, size, interpolation=cv2.INTER_NEAREST), "LR x4 input"),
        put_label(cv2.resize(basic, size, interpolation=cv2.INTER_AREA), "BasicVSR++"),
        put_label(cv2.resize(ours, size, interpolation=cv2.INTER_AREA), "Ours"),
        put_label(cv2.resize(heat, size, interpolation=cv2.INTER_AREA), "Focus detail"),
    ]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def safe_id(dataset: str, rel: Path) -> str:
    return f"{dataset}_{'_'.join(rel.parts)}"


def process_clip(
    dataset: str,
    clip_dir: Path,
    rel: Path,
    basic_adapter: BasicVSRPPCandidateAdapter,
    real_adapter: RealESRGANCandidateAdapter,
    risk_head,
    risk_device,
    args,
    rows: list[dict[str, str]],
    page_rows: list[dict[str, str]],
) -> None:
    clip_name = safe_id(dataset, rel)
    out_dir = Path(args.out_root) / dataset / "_".join(rel.parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    ego_path = out_dir / "egocentric_view.mp4"
    top_path = out_dir / "top_down_view.mp4"
    frames = read_sequence(clip_dir)
    if not frames:
        return
    fps = args.vimeo_fps if dataset == "vimeo-RL" else args.reds_fps
    if args.skip_existing and ego_path.exists() and top_path.exists() and ego_path.stat().st_size and top_path.stat().st_size:
        rows.append(
            {
                "dataset": dataset,
                "clip_id": "/".join(rel.parts),
                "frames": str(len(frames)),
                "fps": str(fps),
                "top_down_view": str(top_path),
                "egocentric_view": str(ego_path),
            }
        )
        maybe_copy_page_demo(dataset, rel, clip_name, len(frames), fps, top_path, ego_path, args, page_rows)
        return
    print(f"[sample-demo] {dataset}/{rel} frames={len(frames)} fps={fps}", flush=True)
    basic = run_basic_sequence(basic_adapter, frames, args.chunk)

    first_cand = real_adapter.predict_frame(frames[0])
    first_cand = resize_like(first_cand, basic[0])
    first_alpha = predict_alpha(risk_head, risk_device, basic[0], first_cand, args.max_alpha)
    first_ours = laplacian_y_residual_fusion(basic[0], first_cand, alpha=first_alpha, max_alpha=args.max_alpha)
    ego_writer = VideoWriter(ego_path, fps, first_ours.shape, args.crf)
    top_writer = VideoWriter(top_path, fps, make_panel(frames[0], basic[0], first_ours).shape, args.crf)

    try:
        for idx, lr in enumerate(frames):
            if idx == 0:
                ours = first_ours
            else:
                cand = real_adapter.predict_frame(lr)
                cand = resize_like(cand, basic[idx])
                alpha = predict_alpha(risk_head, risk_device, basic[idx], cand, args.max_alpha)
                ours = laplacian_y_residual_fusion(basic[idx], cand, alpha=alpha, max_alpha=args.max_alpha)
            ego_writer.write(ours)
            top_writer.write(make_panel(lr, basic[idx], ours))
            if torch.cuda.is_available() and idx % 10 == 0:
                torch.cuda.empty_cache()
    finally:
        ego_writer.close()
        top_writer.close()

    rows.append(
        {
            "dataset": dataset,
            "clip_id": "/".join(rel.parts),
            "frames": str(len(frames)),
            "fps": str(fps),
            "top_down_view": str(top_path),
            "egocentric_view": str(ego_path),
        }
    )

    maybe_copy_page_demo(dataset, rel, clip_name, len(frames), fps, top_path, ego_path, args, page_rows)
    del frames, basic, first_cand, first_alpha, first_ours
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def maybe_copy_page_demo(
    dataset: str,
    rel: Path,
    clip_name: str,
    frame_count: int,
    fps: float,
    top_path: Path,
    ego_path: Path,
    args,
    page_rows: list[dict[str, str]],
) -> None:
    if len(page_rows) < args.page_limit and (
        (dataset == "REDS-sample" and len([r for r in page_rows if r["dataset"] == dataset]) < 2)
        or (dataset == "vimeo-RL" and len([r for r in page_rows if r["dataset"] == dataset]) < 4)
    ):
        page_dir = Path(args.page_media)
        page_dir.mkdir(parents=True, exist_ok=True)
        page_top = page_dir / f"{clip_name}_top_down.mp4"
        page_ego = page_dir / f"{clip_name}_egocentric.mp4"
        shutil.copy2(top_path, page_top)
        shutil.copy2(ego_path, page_ego)
        page_rows.append(
            {
                "dataset": dataset,
                "clip_id": "/".join(rel.parts),
                "frames": str(frame_count),
                "fps": str(fps),
                "top_down": f"static/media/sample_demo/{page_top.name}",
                "egocentric": f"static/media/sample_demo/{page_ego.name}",
            }
        )


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["dataset", "clip_id"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_zip(zip_path: Path, rows: list[dict[str, str]], manifest_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest_path, "navigation_results/manifest.csv")
        for row in rows:
            dataset = row["dataset"]
            clip = row["clip_id"].replace("/", "_")
            zf.write(row["top_down_view"], f"navigation_results/{dataset}/{clip}/top_down_view.mp4")
            zf.write(row["egocentric_view"], f"navigation_results/{dataset}/{clip}/egocentric_view.mp4")


def pack_existing(args, tasks: list[tuple[str, Path, Path]]) -> int:
    rows: list[dict[str, str]] = []
    page_rows: list[dict[str, str]] = []
    missing: list[str] = []
    for dataset, root, clip_dir in tasks:
        rel = clip_dir.relative_to(root)
        clip_name = safe_id(dataset, rel)
        frames = list_frames(clip_dir)
        fps = args.vimeo_fps if dataset == "vimeo-RL" else args.reds_fps
        out_dir = Path(args.out_root) / dataset / "_".join(rel.parts)
        top_path = out_dir / "top_down_view.mp4"
        ego_path = out_dir / "egocentric_view.mp4"
        if not top_path.exists() or not ego_path.exists():
            missing.append(f"{dataset}/{rel}")
            continue
        rows.append(
            {
                "dataset": dataset,
                "clip_id": "/".join(rel.parts),
                "frames": str(len(frames)),
                "fps": str(fps),
                "top_down_view": str(top_path),
                "egocentric_view": str(ego_path),
            }
        )
        maybe_copy_page_demo(dataset, rel, clip_name, len(frames), fps, top_path, ego_path, args, page_rows)
    if missing:
        print("Missing rendered clips:")
        for item in missing[:50]:
            print(item)
        if len(missing) > 50:
            print(f"... {len(missing) - 50} more")
        return 2
    manifest = Path(args.manifest)
    page_manifest = Path(args.page_manifest)
    write_csv(manifest, rows)
    write_csv(page_manifest, page_rows)
    make_zip(Path(args.zip_path), rows, manifest)
    print(f"Saved manifest: {manifest}")
    print(f"Saved page manifest: {page_manifest}")
    print(f"Saved zip: {args.zip_path}")
    print(f"clips={len(rows)} page_clips={len(page_rows)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reds-root", default="data/REDS-sample")
    ap.add_argument("--vimeo-root", default="data/vimeo-RL")
    ap.add_argument("--out-root", default="extensions/focusvsr/runs/sample_demo/navigation_results")
    ap.add_argument("--page-media", default="extensions/focusvsr/project_page/static/media/sample_demo")
    ap.add_argument("--manifest", default="extensions/focusvsr/runs/sample_demo/manifest.csv")
    ap.add_argument("--page-manifest", default="extensions/focusvsr/project_page/static/media/sample_demo/page_sample_demos.csv")
    ap.add_argument("--zip-path", default="extensions/focusvsr/runs/sample_demo/navigation results.zip")
    ap.add_argument("--basic-checkpoint", default="checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth")
    ap.add_argument("--risk-checkpoint", default="checkpoints/focusvsr_risk_lap_realesrgan_best.pth")
    ap.add_argument("--max-reds", type=int, default=None)
    ap.add_argument("--max-vimeo", type=int, default=None)
    ap.add_argument("--reds-start", type=int, default=0)
    ap.add_argument("--vimeo-start", type=int, default=0)
    ap.add_argument("--page-limit", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=70)
    ap.add_argument("--reds-fps", type=float, default=24.0)
    ap.add_argument("--vimeo-fps", type=float, default=7.0)
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--max-alpha", type=float, default=0.5)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pack-only", action="store_true")
    args = ap.parse_args()

    reds_dirs = list_frame_dirs(Path(args.reds_root), depth=1)
    vimeo_dirs = list_frame_dirs(Path(args.vimeo_root), depth=2)
    reds_dirs = reds_dirs[args.reds_start :]
    vimeo_dirs = vimeo_dirs[args.vimeo_start :]
    if args.max_reds is not None:
        reds_dirs = reds_dirs[: args.max_reds]
    if args.max_vimeo is not None:
        vimeo_dirs = vimeo_dirs[: args.max_vimeo]

    tasks = [("REDS-sample", Path(args.reds_root), d) for d in reds_dirs]
    tasks += [("vimeo-RL", Path(args.vimeo_root), d) for d in vimeo_dirs]

    if args.pack_only:
        return pack_existing(args, tasks)

    basic_adapter = BasicVSRPPCandidateAdapter(checkpoint=args.basic_checkpoint)
    real_adapter = RealESRGANCandidateAdapter()
    risk_head, risk_device = load_risk_head(Path(args.risk_checkpoint), args.max_alpha)

    rows: list[dict[str, str]] = []
    page_rows: list[dict[str, str]] = []

    for dataset, root, clip_dir in tqdm(tasks, desc="sample-demo-clips"):
        process_clip(dataset, clip_dir, clip_dir.relative_to(root), basic_adapter, real_adapter, risk_head, risk_device, args, rows, page_rows)

    manifest = Path(args.manifest)
    page_manifest = Path(args.page_manifest)
    write_csv(manifest, rows)
    write_csv(page_manifest, page_rows)
    make_zip(Path(args.zip_path), rows, manifest)
    print(f"Saved manifest: {manifest}")
    print(f"Saved page manifest: {page_manifest}")
    print(f"Saved zip: {args.zip_path}")
    print(f"clips={len(rows)} page_clips={len(page_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
