import torch
import torch.nn as nn
from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path


class SRCNN(nn.Module):
    """
    Original SRCNN architecture (Dong et al., TPAMI 2015).
    Input:  bicubic-upscaled LR image (already at HR size), Y channel, [0, 1]
    Output: refined HR Y channel
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)   # Patch extraction
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1, padding=0)  # Non-linear mapping
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)   # Reconstruction
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x


class SRCNNDataset(Dataset):
    """
    Patch-based dataset using the Vimeo-90K SR test set structure.

    For each clip, we load:
      - input/{clip}/im4.png  : bicubic 4x upscaled LR (256×448), used as SRCNN input
      - target/{clip}/im4.png : HR ground truth (256×448), used as supervision

    Both are converted to Y channel (YCbCr) and normalized to [0, 1].
    """
    def __init__(self, clips: list, data_root: str,
                 patch_size: int = 32, patches_per_frame: int = 64):
        self.patches = []
        root = Path(data_root)

        for clip in clips:
            input_path = root / "input" / clip / "im4.png"
            target_path = root / "target" / clip / "im4.png"
            if not input_path.exists() or not target_path.exists():
                continue

            inp_bgr = cv2.imread(str(input_path))
            tgt_bgr = cv2.imread(str(target_path))
            if inp_bgr is None or tgt_bgr is None:
                continue

            # Extract Y channel, normalize to [0, 1]
            inp_y = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32) / 255.0
            tgt_y = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32) / 255.0

            h, w = tgt_y.shape
            if h < patch_size or w < patch_size:
                continue

            for _ in range(patches_per_frame):
                top = np.random.randint(0, h - patch_size)
                left = np.random.randint(0, w - patch_size)
                inp_patch = inp_y[top:top + patch_size, left:left + patch_size]
                tgt_patch = tgt_y[top:top + patch_size, left:left + patch_size]
                self.patches.append((inp_patch, tgt_patch))

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        inp, tgt = self.patches[idx]
        return torch.FloatTensor(inp).unsqueeze(0), torch.FloatTensor(tgt).unsqueeze(0)
