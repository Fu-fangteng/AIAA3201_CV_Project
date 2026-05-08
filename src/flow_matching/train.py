"""
Conditional Flow Matching training.

Local quick-test:  python src/flow_matching/train.py --config configs/flow_matching_local.yml
HPC full training: python src/flow_matching/train.py --config configs/flow_matching_hpc.yml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from flow_matching.model import CFMUNet


class VimeoSRPatchDataset(Dataset):
    """
    Loads HR patches from Vimeo-90K SR test set target/ directory.
    Condition c = bicubic-upscaled LR patch (same spatial size as HR patch).
    """
    def __init__(self, data_root: str, max_clips: int = None,
                 patch_size: int = 64, patches_per_frame: int = 8,
                 scale: int = 4):
        import cv2
        self.patch_size = patch_size
        self.patches = []

        root = Path(data_root)
        testlist = root / "sep_testlist.txt"
        with open(testlist) as f:
            clips = [l.strip() for l in f if l.strip()]
        if max_clips:
            clips = clips[:max_clips]

        for clip in clips:
            hr_path = root / "target" / clip / "im4.png"
            if not hr_path.exists():
                continue
            hr_bgr = cv2.imread(str(hr_path))
            hr = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = hr.shape[:2]
            lh, lw = h // scale, w // scale
            lr = cv2.resize(hr, (lw, lh), interpolation=cv2.INTER_CUBIC)
            lr_up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)

            for _ in range(patches_per_frame):
                if h <= patch_size or w <= patch_size:
                    continue
                top = np.random.randint(0, h - patch_size)
                left = np.random.randint(0, w - patch_size)
                hr_p = hr[top:top+patch_size, left:left+patch_size]
                lr_p = lr_up[top:top+patch_size, left:left+patch_size]
                self.patches.append((hr_p, lr_p))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        hr, cond = self.patches[idx]
        x1 = torch.from_numpy(hr).permute(2, 0, 1)    # (3, H, W)
        c  = torch.from_numpy(cond).permute(2, 0, 1)  # (3, H, W)
        return x1, c


def train(cfg: dict):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    dataset = VimeoSRPatchDataset(
        data_root=cfg["data_root"],
        max_clips=cfg.get("max_clips"),
        patch_size=cfg["patch_size"],
        patches_per_frame=cfg.get("patches_per_frame", 8),
    )
    print(f"Dataset: {len(dataset)} patches")

    loader = DataLoader(dataset, batch_size=cfg["batch_size"],
                        shuffle=True, num_workers=2)

    model = CFMUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    scheduler = None
    if cfg.get("lr_cosine_decay"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg.get("lr_min", 1e-5)
        )

    lpips_model = None
    if cfg.get("use_lpips"):
        import lpips as lpips_lib
        lpips_model = lpips_lib.LPIPS(net="alex").to(device)

    use_amp = cfg.get("use_amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    grad_clip = cfg.get("grad_clip", 1.0)

    ckpt_dir = Path(cfg.get("ckpt_dir", "checkpoints"))
    ckpt_dir.mkdir(exist_ok=True)

    # Early stopping state
    es_patience  = cfg.get("early_stopping_patience", 0)   # 0 = disabled
    es_min_delta = cfg.get("early_stopping_min_delta", 1e-4)
    best_loss    = float("inf")
    no_improve   = 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0

        for step, (x1, c) in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
            if step >= cfg.get("max_steps_per_epoch", 10**9):
                break

            x1, c = x1.to(device), c.to(device)
            B = x1.shape[0]

            t = torch.rand(B, device=device)
            x0 = torch.randn_like(x1)
            xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
            v_target = x1 - x0

            if use_amp:
                with torch.amp.autocast("cuda"):
                    v_pred = model(xt, t, c)
                    loss = nn.functional.mse_loss(v_pred, v_target)
            else:
                v_pred = model(xt, t, c)
                loss = nn.functional.mse_loss(v_pred, v_target)

            if lpips_model is not None and step % 5 == 0:
                x1_hat = torch.clamp(x0 + v_pred.detach(), 0, 1)
                lp = lpips_model(x1_hat * 2 - 1, x1 * 2 - 1).mean()
                loss = loss + 0.1 * lp

            # Guard: skip step if loss is non-finite
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                if scaler:
                    scaler.update()
                continue

            optimizer.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()

        n_steps = min(len(loader), cfg.get("max_steps_per_epoch", len(loader)))
        avg = total_loss / n_steps

        # Early stopping check
        improved = avg < best_loss - es_min_delta
        if improved:
            best_loss  = avg
            no_improve = 0
            # Always save the best model
            torch.save(model.state_dict(), ckpt_dir / "cfm_best.pth")
            print(f"Epoch {epoch}: FM_loss={avg:.6f}  ← best")
        else:
            no_improve += 1
            print(f"Epoch {epoch}: FM_loss={avg:.6f}  (no improve {no_improve}/{es_patience})")

        if scheduler:
            scheduler.step()

        if epoch % cfg.get("save_every", 10) == 0:
            ckpt = ckpt_dir / f"cfm_epoch{epoch:03d}.pth"
            torch.save(model.state_dict(), ckpt)
            print(f"Saved {ckpt}")

        if es_patience > 0 and no_improve >= es_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {es_patience} epochs)")
            break

    final = ckpt_dir / "cfm_final.pth"
    torch.save(model.state_dict(), final)
    print(f"Final checkpoint: {final}")
    print(f"Best checkpoint:  {ckpt_dir}/cfm_best.pth  (loss={best_loss:.6f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
