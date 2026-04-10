"""
train_srcnn.py — Train SRCNN on Vimeo-90K SR test set.

Uses the first `max_clips` clips from sep_testlist.txt for training.
Evaluation uses a separate offset range to avoid data leakage.

Usage:
    python src/train_srcnn.py
    python src/train_srcnn.py --data_root data/vimeo_super_resolution_test --epochs 50 --max_clips 500
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from srcnn import SRCNN, SRCNNDataset
from data_utils import get_clips


def get_device():
    if torch.backends.mps.is_available():
        print("Device: Apple MPS (M-series GPU)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Device: CUDA GPU")
        return torch.device("cuda")
    else:
        print("Device: CPU")
        return torch.device("cpu")


def train(data_root: str, epochs: int = 50, batch_size: int = 64,
          lr: float = 1e-4, max_clips: int = 500,
          patch_size: int = 32, patches_per_frame: int = 64):

    device = get_device()

    print(f"Loading {max_clips} training clips from {data_root}...")
    clips = get_clips(data_root, max_clips=max_clips, offset=0)
    if not clips:
        raise RuntimeError(f"No clips found in {data_root}. Check the data path.")
    print(f"Found {len(clips)} valid clips.")

    print("Building patch dataset (this may take a minute)...")
    dataset = SRCNNDataset(clips, data_root=data_root,
                           patch_size=patch_size, patches_per_frame=patches_per_frame)
    print(f"Total patches: {len(dataset)}")

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    model = SRCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    ckpt_dir = Path(__file__).parent.parent / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    best_ckpt = ckpt_dir / "srcnn_best.pth"

    best_val_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        with tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train", leave=False) as pbar:
            for inp, tgt in pbar:
                inp, tgt = inp.to(device), tgt.to(device)
                pred = model(inp)
                loss = criterion(pred, tgt)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.6f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inp, tgt in val_loader:
                inp, tgt = inp.to(device), tgt.to(device)
                val_loss += criterion(model(inp), tgt).item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt)
            marker = "  ← best"
        print(f"Epoch [{epoch+1:>3}/{epochs}]  train={train_loss:.6f}  val={val_loss:.6f}{marker}")

    print(f"\nDone. Best val loss: {best_val_loss:.6f}")
    print(f"Checkpoint: {best_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/vimeo_super_resolution_test")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_clips", type=int, default=500)
    parser.add_argument("--patches_per_frame", type=int, default=64)
    args = parser.parse_args()

    train(
        data_root=args.data_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_clips=args.max_clips,
        patches_per_frame=args.patches_per_frame,
    )
