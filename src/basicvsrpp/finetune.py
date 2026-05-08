"""
Fine-tune BasicVSR++ on Vimeo-90K septuplet training set.
Intended to run on HPC (CUDA GPU).

Usage:
    python src/basicvsrpp/finetune.py --config configs/basicvsrpp_hpc.yml
"""
import argparse
import sys
import yaml
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))


class VimeoSeptupletDataset(Dataset):
    """Loads (LR_clip, HR_clip) pairs from Vimeo-90K septuplet dataset."""

    def __init__(self, vimeo_root: str, split_file: str,
                 max_clips: int = None, scale: int = 4, patch_size: int = 256):
        import cv2
        self.root = Path(vimeo_root)
        self.scale = scale
        self.patch_size = patch_size
        self.cv2 = cv2

        with open(split_file) as f:
            lines = [l.strip() for l in f if l.strip()]
        if max_clips:
            lines = lines[:max_clips]
        self.clips = [l for l in lines
                      if (self.root / "sequences" / l / "im1.png").exists()]

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip_dir = self.root / "sequences" / self.clips[idx]
        hr_frames, lr_frames = [], []
        for i in range(1, 8):
            img = self.cv2.imread(str(clip_dir / f"im{i}.png"))
            img = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = img.shape[:2]
            lr = self.cv2.resize(img, (w // self.scale, h // self.scale),
                                  interpolation=self.cv2.INTER_CUBIC)
            hr_frames.append(img)
            lr_frames.append(lr)

        lh, lw = lr_frames[0].shape[:2]
        ps = self.patch_size // self.scale
        top = np.random.randint(0, lh - ps)
        left = np.random.randint(0, lw - ps)
        lr_patches = [f[top:top+ps, left:left+ps] for f in lr_frames]
        hr_patches = [f[top*self.scale:(top+ps)*self.scale,
                        left*self.scale:(left+ps)*self.scale] for f in hr_frames]

        lr_t = torch.from_numpy(np.stack(lr_patches)).permute(0, 3, 1, 2)
        hr_t = torch.from_numpy(np.stack(hr_patches)).permute(0, 3, 1, 2)
        return lr_t, hr_t  # both float32, (T, C, H, W)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor,
                     eps: float = 1e-3) -> torch.Tensor:
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))


def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    from arch import build_basicvsrpp
    model = build_basicvsrpp(ckpt_path=cfg.get("pretrained_ckpt"), device=device)
    model.train()

    dataset = VimeoSeptupletDataset(
        vimeo_root=cfg["vimeo_root"],
        split_file=cfg["split_file"],
        max_clips=cfg.get("max_clips"),
        scale=4,
        patch_size=cfg.get("patch_size", 256),
    )
    loader = DataLoader(dataset, batch_size=cfg["batch_size"],
                        shuffle=True, num_workers=4, pin_memory=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    lpips_model = None
    if cfg.get("use_lpips", False):
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net="alex").to(device)

    ckpt_dir = Path(cfg.get("ckpt_dir", "checkpoints"))
    ckpt_dir.mkdir(exist_ok=True)

    for epoch in range(1, cfg["epochs"] + 1):
        total_loss = 0.0
        for lr_t, hr_t in tqdm(loader, desc=f"Epoch {epoch}/{cfg['epochs']}"):
            lr_t = lr_t.to(device)
            hr_t = hr_t.to(device)

            pred = model(lr_t)  # (B, T, C, 4H, 4W)
            loss = charbonnier_loss(pred, hr_t)

            if lpips_model is not None:
                B, T, C, H, W = pred.shape
                p_flat = pred.view(B * T, C, H, W) * 2 - 1
                h_flat = hr_t.view(B * T, C, H, W) * 2 - 1
                loss = loss + 0.1 * lpips_model(p_flat, h_flat).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"Epoch {epoch}: loss={avg:.6f}")

        if epoch % cfg.get("save_every", 5) == 0:
            ckpt = ckpt_dir / f"basicvsrpp_epoch{epoch:03d}.pth"
            torch.save(model.state_dict(), ckpt)
            print(f"Saved {ckpt}")

    final = ckpt_dir / "basicvsrpp_finetuned.pth"
    torch.save(model.state_dict(), final)
    print(f"Final checkpoint: {final}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
