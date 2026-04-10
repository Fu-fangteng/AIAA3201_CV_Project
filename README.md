# Video Super-Resolution — AIAA 3201

Course project for AIAA 3201 Introduction to Computer Vision, Spring 2026.

## Structure

```
vsr_project/
├── src/
│   ├── data_utils.py       # Data loading for Vimeo-90K SR test set
│   ├── interpolation.py    # Bicubic & Lanczos upsampling
│   ├── srcnn.py            # SRCNN model + patch dataset
│   ├── train_srcnn.py      # Training script (MPS / CUDA / CPU)
│   ├── temporal_fusion.py  # Multi-frame weighted averaging
│   └── metrics.py          # PSNR, SSIM, LPIPS
├── evaluate.py             # Unified evaluation script
├── requirements.txt
└── README.md
```

## Setup

```bash
conda create -n vsr python=3.10
conda activate vsr
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

## Data

Download the Vimeo-90K Super-Resolution test set and place it under `data/`:

```bash
# Place the dataset at:
data/vimeo_super_resolution_test/
  ├── low_resolution/   # LR frames (64×112)
  ├── input/            # Bicubic 4x upscaled (256×448)
  ├── target/           # HR ground truth, center frame only (256×448)
  └── sep_testlist.txt
```

## Part 1 — Hand-crafted Baseline

### Train SRCNN

```bash
python src/train_srcnn.py \
    --data_root data/vimeo_super_resolution_test \
    --epochs 50 \
    --max_clips 500
```

### Evaluate all methods

```bash
python evaluate.py \
    --data_root data/vimeo_super_resolution_test \
    --max_clips 100 \
    --eval_offset 500
```

### Results (Vimeo-90K ×4, 100 clips)

| Method | PSNR (dB) | SSIM | LPIPS↓ |
|--------|-----------|------|--------|
| Bicubic | 30.24 | 0.8603 | 0.2958 |
| Lanczos | 30.52 | 0.8649 | 0.2945 |
| Temporal Avg | 26.39 | 0.7902 | 0.3689 |
| SRCNN | **31.04** | **0.8761** | **0.2301** |
