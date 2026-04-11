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
│   ├── metrics.py          # PSNR, SSIM, LPIPS
│   └── video_processing/   # mp4/mov ↔ frame conversion helpers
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

## Video I/O

The baseline methods operate on extracted image frames. Use these helpers when starting from
an `.mp4` or `.mov` video, or when turning processed frames back into a video file.

```bash
python -m src.video_processing.video_io extract \
    --video data/input.mp4 \
    --out_dir data/input_frames

python -m src.video_processing.video_io assemble \
    --frames_dir outputs/upscaled_frames \
    --out_video outputs/upscaled.mp4 \
    --metadata data/input_frames/metadata.json
```

## Frame-folder Evaluation

Evaluate restored frames against reference frames with PSNR, SSIM, LPIPS, FID, and tLPIPS:

```bash
python src/evaluate_frame_folder.py \
    --reference data/Wild/1high_frames \
    --pred bicubic=outputs/Wild/1low_bicubic_frames \
    --pred lanczos=outputs/Wild/1low_lanczos_frames \
    --pred temporal=outputs/Wild/1low_temporal_frames \
    --pred temporal_unsharp=outputs/Wild/1low_temporal_unsharp_frames \
    --output_csv outputs/Wild/1low_metrics.csv
```

Generate qualitative comparison grids:

```bash
python src/make_qualitative_grid.py \
    --reference data/Wild/1high_frames \
    --pred bicubic=outputs/Wild/1low_bicubic_frames \
    --pred lanczos=outputs/Wild/1low_lanczos_frames \
    --pred temporal=outputs/Wild/1low_temporal_frames \
    --output_dir outputs/Wild/qualitative_1low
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
