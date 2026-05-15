from __future__ import annotations

from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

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
from focusvsr.fusion.laplacian_residual import laplacian_y_residual_fusion
from focusvsr.fusion.risk_features import build_risk_features_numpy, to_tensor_chw
from focusvsr.fusion.risk_head import RiskHead
from focusvsr.utils.image_io import read_rgb, write_rgb


DEFAULT_SPECS = {
    "show1": ("data/Wild/_videos/show1.mov", 24.0, 12.0),
    "show2": ("data/Wild/_videos/show2.mov", 4.0, 12.0),
    "img0115": ("data/Wild/_videos/IMG_0115.mov", 8.0, 12.0),
    "img0117": ("data/Wild/_videos/IMG_0117.mov", 4.0, 12.0),
}

def find_ffmpeg() -> str:
    env_path = os.environ.get("FFMPEG")
    if env_path:
        return env_path
    for candidate in ("/usr/bin/ffmpeg", "/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = find_ffmpeg()


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def frame_paths(root: Path) -> list[Path]:
    return sorted(root.glob("frame_*.png"))


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def extract_gt(video: Path, out_dir: Path, fps: int, start: float, duration: float, width: int) -> None:
    clear_dir(out_dir)
    vf = f"fps={fps},scale={width}:-2:flags=lanczos"
    run([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
        "-i", str(video),
        "-vf", vf,
        str(out_dir / "frame_%06d.png"),
    ])


def build_lr_frames(gt_dir: Path, model_lr_dir: Path, display_lr_dir: Path, scale: int = 4) -> None:
    clear_dir(model_lr_dir)
    clear_dir(display_lr_dir)
    for path in tqdm(frame_paths(gt_dir), desc=f"lr:{gt_dir.parent.name}"):
        gt = read_rgb(path)
        h, w = gt.shape[:2]
        crop_h = (h // scale) * scale
        crop_w = (w // scale) * scale
        if crop_h != h or crop_w != w:
            gt = gt[:crop_h, :crop_w]
            write_rgb(path, gt)
            h, w = gt.shape[:2]
        lr = cv2.resize(gt, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
        up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_NEAREST)
        write_rgb(model_lr_dir / path.name, lr)
        write_rgb(display_lr_dir / path.name, up)


def load_risk_head(path: Path, max_alpha: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(path, map_location=device)
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    model = RiskHead(in_channels=15, max_alpha=float(payload.get("max_alpha", max_alpha)) if isinstance(payload, dict) else max_alpha)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


def predict_alpha(model, device, base: np.ndarray, cand: np.ndarray, max_alpha: float) -> np.ndarray:
    feats = to_tensor_chw(build_risk_features_numpy(base, cand, max_alpha=max_alpha)).unsqueeze(0).to(device)
    with torch.no_grad():
        alpha, _, _ = model(feats)
    return alpha.squeeze(0).squeeze(0).detach().cpu().numpy().astype("float32")


def run_basicvsrpp(model_lr_dir: Path, out_dir: Path, checkpoint: str, chunk: int) -> None:
    clear_dir(out_dir)
    paths = frame_paths(model_lr_dir)
    frames = [read_rgb(p) for p in paths]
    adapter = BasicVSRPPCandidateAdapter(checkpoint=checkpoint)
    n = len(frames)
    overlap = 3
    for start in tqdm(range(0, n, chunk), desc=f"basicvsrpp:{model_lr_dir.parent.name}"):
        end = min(n, start + chunk)
        win_start = max(0, start - overlap)
        win_end = min(n, end + overlap)
        preds = adapter.predict_sequence(frames[win_start:win_end])
        for idx in range(start, end):
            write_rgb(out_dir / paths[idx].name, preds[idx - win_start])


def run_ours(model_lr_dir: Path, basic_dir: Path, out_dir: Path, risk_checkpoint: Path, chunk: int, max_alpha: float) -> None:
    clear_dir(out_dir)
    cand_dir = out_dir.parent / "_tmp_realesrgan_candidate"
    clear_dir(cand_dir)
    lr_paths = frame_paths(model_lr_dir)
    real = RealESRGANCandidateAdapter()
    risk, risk_device = load_risk_head(risk_checkpoint, max_alpha)
    for path in tqdm(lr_paths, desc=f"ours:{model_lr_dir.parent.name}"):
        base = read_rgb(basic_dir / path.name)
        cand = real.predict_frame(read_rgb(path))
        if cand.shape[:2] != base.shape[:2]:
            cand = cv2.resize(cand, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
        alpha = predict_alpha(risk, risk_device, base, cand, max_alpha)
        pred = laplacian_y_residual_fusion(base, cand, alpha=alpha, max_alpha=max_alpha)
        write_rgb(out_dir / path.name, pred)
        write_rgb(cand_dir / path.name, cand)
    shutil.rmtree(cand_dir, ignore_errors=True)


def encode_video(frames_dir: Path, out_mp4: Path, fps: int, crf: int) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    run([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%06d.png"),
        "-vf", "format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-movflags", "+faststart",
        str(out_mp4),
    ])


def make_poster(frames_dir: Path, out_jpg: Path) -> None:
    first = frame_paths(frames_dir)[0]
    img = cv2.imread(str(first), cv2.IMREAD_COLOR)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def parse_spec(text: str) -> tuple[str, Path, float, float]:
    # name=path,start,duration
    name, rest = text.split("=", 1)
    path_s, start_s, dur_s = rest.split(",", 2)
    return name.strip(), Path(path_s), float(start_s), float(dur_s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", help="name=video_path,start_sec,duration_sec")
    ap.add_argument("--work-root", default="extensions/focusvsr/runs/page_assets/wild35")
    ap.add_argument("--page-media", default="extensions/focusvsr/project_page/static/media/videos")
    ap.add_argument("--fps", type=int, default=35)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--basic-checkpoint", default="checkpoints/basicvsrpp_vimeo90k_bi_fixed.pth")
    ap.add_argument("--risk-checkpoint", default="checkpoints/focusvsr_risk_lap_realesrgan_best.pth")
    ap.add_argument("--chunk", type=int, default=70)
    ap.add_argument("--crf", type=int, default=21)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    if args.spec:
        specs = [parse_spec(s) for s in args.spec]
    else:
        specs = [(name, Path(path), start, args.duration or dur) for name, (path, start, dur) in DEFAULT_SPECS.items()]
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only:
        specs = [s for s in specs if s[0] in only]

    work_root = Path(args.work_root)
    page_media = Path(args.page_media)
    for name, video, start, duration in specs:
        if not video.exists():
            raise FileNotFoundError(video)
        seq = work_root / name
        gt = seq / "gt_frames"
        model_lr = seq / "model_lr_frames"
        lr_display = seq / "lr_display_frames"
        basic = seq / "basicvsrpp_frames"
        ours = seq / "ours_frames"
        print(f"[wild35] {name}: {video} start={start} duration={duration} fps={args.fps}")
        extract_gt(video, gt, args.fps, start, duration, args.width)
        build_lr_frames(gt, model_lr, lr_display)
        run_basicvsrpp(model_lr, basic, args.basic_checkpoint, args.chunk)
        run_ours(model_lr, basic, ours, Path(args.risk_checkpoint), args.chunk, max_alpha=0.5)
        encode_video(gt, page_media / f"{name}_gt.mp4", args.fps, args.crf)
        encode_video(lr_display, page_media / f"{name}_lr.mp4", args.fps, args.crf)
        encode_video(basic, page_media / f"{name}_basicvsrpp.mp4", args.fps, args.crf)
        encode_video(ours, page_media / f"{name}_ours.mp4", args.fps, args.crf)
        make_poster(gt, page_media / f"{name}_poster.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
