"""
Conditional Flow Matching training.

Repository split convention for Vimeo SR test set:
  train clips: sep_testlist.txt[0:900]
  val clips:   sep_testlist.txt[900:950]
  test clips:  sep_testlist.txt[950:1000]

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
    Loads HR patches from Vimeo-90K SR test-set target/ directory.
    Condition c = bicubic-upscaled LR patch generated from the HR target.
    """
    def __init__(self, data_root: str, max_clips: int = None,
                 offset: int = 0, patch_size: int = 64,
                 patches_per_frame: int = 8, scale: int = 4):
        import cv2
        self.patch_size = patch_size
        self.patches = []

        root = Path(data_root)
        testlist = root / "sep_testlist.txt"
        with open(testlist) as f:
            clips = [l.strip() for l in f if l.strip()]
        clips = clips[offset:] if max_clips is None else clips[offset: offset + max_clips]

        for clip in clips:
            hr_path = root / "target" / clip / "im4.png"
            if not hr_path.exists():
                continue
            hr_bgr = cv2.imread(str(hr_path))
            if hr_bgr is None:
                continue
            hr = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = hr.shape[:2]
            lh, lw = h // scale, w // scale
            lr = cv2.resize(hr, (lw, lh), interpolation=cv2.INTER_CUBIC)
            lr_up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)

            for _ in range(patches_per_frame):
                if h < patch_size or w < patch_size:
                    continue
                top = np.random.randint(0, h - patch_size + 1)
                left = np.random.randint(0, w - patch_size + 1)
                hr_p = hr[top:top+patch_size, left:left+patch_size]
                lr_p = lr_up[top:top+patch_size, left:left+patch_size]
                self.patches.append((hr_p, lr_p))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        hr, cond = self.patches[idx]
        x1 = torch.from_numpy(hr).permute(2, 0, 1)
        c = torch.from_numpy(cond).permute(2, 0, 1)
        return x1, c


def _device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_loader(cfg: dict, split: str):
    if split == "train":
        offset = cfg.get("train_offset", 0)
        max_clips = cfg.get("train_max_clips", cfg.get("max_clips"))
        shuffle = True
    else:
        offset = cfg.get("val_offset", 900)
        max_clips = cfg.get("val_max_clips", 50)
        shuffle = False
        if not max_clips:
            return None, None
    dataset = VimeoSRPatchDataset(
        data_root=cfg["data_root"],
        max_clips=max_clips,
        offset=offset,
        patch_size=cfg["patch_size"],
        patches_per_frame=cfg.get("patches_per_frame", 8),
    )
    if len(dataset) == 0:
        return dataset, None
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=cfg.get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader


def _run_loader(model, loader, device, optimizer=None, scaler=None, cfg=None, lpips_model=None):
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    steps_seen = 0
    max_steps = (cfg or {}).get("max_steps_per_epoch", 10**9)
    grad_clip = (cfg or {}).get("grad_clip", 1.0)
    use_amp = scaler is not None
    desc = "train" if train_mode else "val"
    with torch.set_grad_enabled(train_mode):
        for step, (x1, c) in enumerate(tqdm(loader, desc=desc, leave=False)):
            if step >= max_steps:
                break
            x1, c = x1.to(device), c.to(device)
            batch = x1.shape[0]
            t = torch.rand(batch, device=device)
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
                x1_hat = torch.clamp(x0 + v_pred, 0, 1)
                loss = loss + 0.1 * lpips_model(x1_hat * 2 - 1, x1 * 2 - 1).mean()

            if not torch.isfinite(loss):
                if train_mode:
                    optimizer.zero_grad()
                    if scaler:
                        scaler.update()
                continue

            if train_mode:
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

            total_loss += float(loss.detach().cpu())
            steps_seen += 1
    return total_loss / max(1, steps_seen)


def train(cfg: dict):
    device = _device()
    print(f"Device: {device}")

    train_dataset, train_loader = _build_loader(cfg, "train")
    if train_loader is None:
        raise RuntimeError("CFM train dataset is empty. Check data_root/train split.")
    print(f"Train dataset: {len(train_dataset)} patches")
    val_dataset, val_loader = _build_loader(cfg, "val")
    if val_loader is not None:
        print(f"Val dataset: {len(val_dataset)} patches")
    else:
        print("Val dataset: disabled or empty")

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
        lpips_model.eval()

    use_amp = cfg.get("use_amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    ckpt_dir = Path(cfg.get("ckpt_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    es_patience = cfg.get("early_stopping_patience", 0)
    es_min_delta = cfg.get("early_stopping_min_delta", 1e-4)
    best_loss = float("inf")
    no_improve = 0

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = _run_loader(model, train_loader, device, optimizer, scaler, cfg, lpips_model)
        val_loss = _run_loader(model, val_loader, device, None, None, cfg, lpips_model) if val_loader else train_loss
        score = val_loss

        improved = score < best_loss - es_min_delta
        if improved:
            best_loss = score
            no_improve = 0
            torch.save(model.state_dict(), ckpt_dir / "cfm_best.pth")
            print(f"Epoch {epoch}: train={train_loss:.6f} val={val_loss:.6f} <- best")
        else:
            no_improve += 1
            print(f"Epoch {epoch}: train={train_loss:.6f} val={val_loss:.6f} (no improve {no_improve}/{es_patience})")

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
    print(f"Best checkpoint:  {ckpt_dir}/cfm_best.pth  (score={best_loss:.6f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
