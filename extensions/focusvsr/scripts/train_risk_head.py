from __future__ import annotations

from pathlib import Path
import sys
_FOCUSVSR_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _FOCUSVSR_ROOT.parents[1]
for _p in (str(_FOCUSVSR_ROOT), str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import math
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from focusvsr.data.splits import read_split, resolve_split
from focusvsr.data.vimeo_dataset import iter_vimeo_clips
from focusvsr.fusion.laplacian_residual import laplacian_y_residual_fusion
from focusvsr.fusion.losses import charbonnier, tv_loss
from focusvsr.fusion.risk_features import build_risk_features_numpy, to_tensor_chw
from focusvsr.fusion.risk_head import RiskHead
from focusvsr.metrics.image_metrics import psnr_y
from focusvsr.utils.cache import read_cached_frame
from focusvsr.utils.color import rgb_to_y
from focusvsr.utils.image_io import resize_like


def label_path(root: Path, clip: str) -> Path:
    return root / clip / "risk_labels.npz"


def _iter_patches(h: int, w: int, patch: int):
    for y in range(0, h, patch):
        for x in range(0, w, patch):
            yield y, x, min(y + patch, h), min(x + patch, w)


def build_oracle_labels(
    split: str,
    data_root: str,
    base_root: Path,
    cand_root: Path,
    label_root: Path,
    max_clips: int | None,
    patch_size: int,
    margin: float,
    detail_sigma: float,
    max_alpha: float,
    skip_existing: bool,
) -> None:
    split_path = resolve_split(split)
    alphas = [i / 100.0 for i in range(0, int(max_alpha * 100) + 1, 5)]
    for item in tqdm(list(iter_vimeo_clips(data_root, split_path, max_clips)), desc=f"labels:{split}"):
        out_path = label_path(label_root, item.clip_id)
        if skip_existing and out_path.exists():
            continue
        base = read_cached_frame(base_root, item.clip_id, 4)
        cand = resize_like(read_cached_frame(cand_root, item.clip_id, 4), base)
        gt = resize_like(item.target, base)
        h, w = base.shape[:2]
        base_y = rgb_to_y(base, normalize=True)
        gt_y = rgb_to_y(gt, normalize=True)
        pred_bank = []
        for a in alphas:
            amap = np.full((h, w), a, dtype=np.float32)
            pred = laplacian_y_residual_fusion(base, cand, alpha=amap, detail_sigma=detail_sigma, max_alpha=max_alpha)
            pred_bank.append((a, rgb_to_y(pred, normalize=True)))
        alpha_star = np.zeros((h, w), dtype=np.float32)
        gain = np.zeros((h, w), dtype=np.float32)
        improve = np.zeros((h, w), dtype=np.float32)
        for y0, x0, y1, x1 in _iter_patches(h, w, patch_size):
            err_b = float(np.mean((base_y[y0:y1, x0:x1] - gt_y[y0:y1, x0:x1]) ** 2))
            best_a, best_err = 0.0, err_b
            for a, py in pred_bank:
                err = float(np.mean((py[y0:y1, x0:x1] - gt_y[y0:y1, x0:x1]) ** 2))
                if err < best_err:
                    best_a, best_err = a, err
            g = max(err_b - best_err, 0.0)
            alpha_star[y0:y1, x0:x1] = best_a
            gain[y0:y1, x0:x1] = min(g / max(err_b, 1e-8), 1.0)
            improve[y0:y1, x0:x1] = 1.0 if g > margin else 0.0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, alpha_star=alpha_star, gain=gain, improve=improve)


class RiskPatchDataset(Dataset):
    def __init__(self, clips: list[str], data_root: str, base_root: Path, cand_root: Path, label_root: Path, patch_size: int, max_alpha: float):
        self.clips = clips
        self.data_root = data_root
        self.base_root = base_root
        self.cand_root = cand_root
        self.label_root = label_root
        self.patch_size = patch_size
        self.max_alpha = max_alpha

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        from data_utils import load_target
        clip = self.clips[idx]
        base = read_cached_frame(self.base_root, clip, 4)
        cand = resize_like(read_cached_frame(self.cand_root, clip, 4), base)
        gt = resize_like(load_target(self.data_root, clip), base)
        labels = np.load(label_path(self.label_root, clip))
        h, w = base.shape[:2]
        ps = min(self.patch_size, h, w)
        y0 = random.randint(0, max(0, h - ps))
        x0 = random.randint(0, max(0, w - ps))
        sl = np.s_[y0:y0 + ps, x0:x0 + ps]
        feat = build_risk_features_numpy(base[sl], cand[sl], self.max_alpha)
        gt_patch = gt[sl].astype(np.float32) / 255.0
        return {
            "features": to_tensor_chw(feat),
            "gt": to_tensor_chw(gt_patch),
            "alpha_star": torch.from_numpy(labels["alpha_star"][sl][None]).float(),
            "improve": torch.from_numpy(labels["improve"][sl][None]).float(),
            "gain": torch.from_numpy(labels["gain"][sl][None]).float(),
        }


def torch_y(rgb: torch.Tensor) -> torch.Tensor:
    return rgb[:, 0:1] * 0.299 + rgb[:, 1:2] * 0.587 + rgb[:, 2:3] * 0.114


def torch_detail_fusion(features: torch.Tensor, alpha: torch.Tensor, tau_y: float, beta: float) -> torch.Tensor:
    base = features[:, 0:3]
    cand = features[:, 3:6]
    by, gy = torch_y(base), torch_y(cand)
    low_b = F.avg_pool2d(by, 5, stride=1, padding=2)
    low_g = F.avg_pool2d(gy, 5, stride=1, padding=2)
    delta = torch.clamp((gy - low_g) - (by - low_b), -tau_y, tau_y)
    out_y = torch.clamp(by + alpha * beta * delta, 0.0, 1.0)
    rgb_delta = out_y - by
    return torch.clamp(base + rgb_delta.repeat(1, 3, 1, 1), 0.0, 1.0)


def validate(model: RiskHead, clips: list[str], data_root: str, base_root: Path, cand_root: Path, device: torch.device, max_alpha: float, crop_border: int) -> float:
    from data_utils import load_target
    vals = []
    model.eval()
    with torch.no_grad():
        for clip in tqdm(clips, desc="val", leave=False):
            base = read_cached_frame(base_root, clip, 4)
            cand = resize_like(read_cached_frame(cand_root, clip, 4), base)
            gt = resize_like(load_target(data_root, clip), base)
            feat = to_tensor_chw(build_risk_features_numpy(base, cand, max_alpha)).unsqueeze(0).to(device)
            alpha, _, _ = model(feat)
            pred = laplacian_y_residual_fusion(base, cand, alpha=alpha[0, 0].cpu().numpy(), max_alpha=max_alpha)
            vals.append(psnr_y(gt, pred, crop=crop_border))
    model.train()
    return float(np.mean(vals)) if vals else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/vimeo_super_resolution_test")
    ap.add_argument("--candidate", default="realesrgan")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--base-root-train", default="extensions/focusvsr/runs/cache/train/basicvsrpp")
    ap.add_argument("--base-root-val", default="extensions/focusvsr/runs/cache/val/basicvsrpp")
    ap.add_argument("--candidate-root-train", default=None)
    ap.add_argument("--candidate-root-val", default=None)
    ap.add_argument("--label-root", default="extensions/focusvsr/runs/cache/risk_labels/realesrgan")
    ap.add_argument("--checkpoint-out", default="checkpoints/focusvsr_risk_lap_realesrgan_best.pth")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--patch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-alpha", type=float, default=0.5)
    ap.add_argument("--tau-y", type=float, default=10 / 255)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1e-5)
    ap.add_argument("--build-labels", action="store_true")
    ap.add_argument("--skip-existing-labels", action="store_true")
    ap.add_argument("--max-train-clips", type=int, default=None)
    ap.add_argument("--max-val-clips", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    cand_train = Path(args.candidate_root_train or f"extensions/focusvsr/runs/cache/train/{args.candidate}")
    cand_val = Path(args.candidate_root_val or f"extensions/focusvsr/runs/cache/val/{args.candidate}")
    base_train, base_val = Path(args.base_root_train), Path(args.base_root_val)
    label_root = Path(args.label_root)
    train_clips = read_split(resolve_split(args.train_split), args.max_train_clips)
    val_clips = read_split(resolve_split(args.val_split), args.max_val_clips)
    if args.build_labels:
        build_oracle_labels(args.train_split, args.data_root, base_train, cand_train, label_root, args.max_train_clips, args.patch_size, args.margin, 1.1, args.max_alpha, args.skip_existing_labels)
        build_oracle_labels(args.val_split, args.data_root, base_val, cand_val, label_root, args.max_val_clips, args.patch_size, args.margin, 1.1, args.max_alpha, args.skip_existing_labels)

    missing = [c for c in train_clips + val_clips if not label_path(label_root, c).exists()]
    if missing:
        raise FileNotFoundError(f"Missing risk labels for {len(missing)} clips; rerun with --build-labels. Example: {missing[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RiskHead(in_channels=15, max_alpha=args.max_alpha).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loader = DataLoader(RiskPatchDataset(train_clips, args.data_root, base_train, cand_train, label_root, args.patch_size, args.max_alpha), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
    best = -math.inf
    out_path = Path(args.checkpoint_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        losses = []
        for batch in tqdm(loader, desc=f"risk epoch {epoch}/{args.epochs}"):
            feat = batch["features"].to(device)
            gt = batch["gt"].to(device)
            alpha_star = batch["alpha_star"].to(device)
            improve = batch["improve"].to(device)
            gain = batch["gain"].to(device)
            alpha, p_improve, gain_pred = model(feat)
            out = torch_detail_fusion(feat, alpha, args.tau_y, args.beta)
            loss = (
                charbonnier(torch_y(out), torch_y(gt))
                + 0.05 * charbonnier(out, gt)
                + 0.01 * tv_loss(alpha)
                + 0.10 * F.binary_cross_entropy(torch.clamp(p_improve, 1e-4, 1 - 1e-4), improve)
                + 0.05 * F.smooth_l1_loss(gain_pred, gain)
                + 0.05 * F.l1_loss(alpha, alpha_star)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_psnr = validate(model, val_clips, args.data_root, base_val, cand_val, device, args.max_alpha, crop_border=8)
        print(f"epoch={epoch} loss={np.mean(losses):.6f} val_psnr_y_crop8={val_psnr:.6f}", flush=True)
        if val_psnr > best:
            best = val_psnr
            torch.save({"model": model.state_dict(), "max_alpha": args.max_alpha, "val_psnr_y_crop8": best, "epoch": epoch}, out_path)
            print(f"Saved best: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
